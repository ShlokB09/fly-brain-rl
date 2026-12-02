"""
overlap_sweep.py - Does sparse wiring help because it reduces interference
between similar odors?

Background (REPORT.md Section 6.1 and 4.8): sparse (connectome) KC->MBON wiring
reaches criterion faster than dense wiring, and not merely because it has fewer
weights. Two explanations remain:
  interference - in dense wiring, learning about one odor moves the MBON
                 responses to every similar odor, which later learning must undo
  step size    - one update moves a dense MBON's output ~4x as much as a sparse one

They make different predictions about odor similarity (OVERLAP):
  interference -> the sparse advantage GROWS as odors overlap more,
                  and shrinks toward nothing when odors don't overlap
  step size    -> the advantage does not depend on overlap

This script runs connectome and dense at OVERLAP = 0, 0.25, 0.5, 0.75,
acquisition phase only (reversal and generalization aren't needed for this
question, and skipping them halves the run time).

Decision rule (stated before the real run):
  For each seed and overlap: gap = log(dense acq_speed / connectome acq_speed).
  (A ratio, not a difference, because every condition gets slower as odors
  overlap more; a ratio asks whether dense falls behind by a growing FRACTION.)
  For each seed: slope = least-squares slope of gap against overlap.
  ONE primary test: are the 20 slopes different from 0?
  Two-sided sign-flip test, p < 0.05. Seeds 80-99, never used before. lr 0.03.
  "Never reached 0.9" counts as 3,050 episodes. Caution: that cap squeezes the
  ratio toward 1 when odors are hard, which biases the slope DOWN (against
  interference). 0.9 overlap was left out for that reason: in a pilot on
  throwaway seeds 900-903 some runs needed up to 2,800 episodes there.
    slope > 0, p < 0.05 -> supports interference
    p >= 0.05           -> no evidence the advantage depends on overlap; that
                           leans toward step size but does not prove it
                           (the test may simply be too small)
    slope < 0, p < 0.05 -> against interference
  Everything else (gap at each overlap level, final scores) is exploratory.

Run:  python3.13 overlap_sweep.py --check   (quick smoke test, about a minute)
      python3.13 overlap_sweep.py           (the real run)
Needs Fly_Brain4.py, dense_control.py and both .npz files in the same folder.
"""
import os
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import torch

import Fly_Brain4 as fb
import dense_control as dc

CONDITIONS = ["connectome", "dense"]
OVERLAPS = [0.0, 0.25, 0.5, 0.75]


def run_one(job):
    """One seed, one condition, one overlap. Acquisition exactly as in Fly_Brain4."""
    seed, name, overlap, lr, episodes, eval_every = job
    fb.OVERLAP = overlap                      # OdorTask reads this when it builds the odors
    M, pn_kc = dc._DATA["M"], dc._DATA["pn_kc"]
    torch.manual_seed(seed)
    task = fb.OdorTask(np.random.default_rng(seed))
    agent = dc.build_agent(name, seed, M, pn_kc)
    opt = torch.optim.Adam(agent.parameters(), lr=lr)
    explore = np.random.default_rng(seed + 10_000)
    acq = fb.run_phase(agent, opt, task, episodes, eval_every, explore,
                       lambda ep: max(0.1, 1.0 - ep / (0.3 * episodes)))
    return {"seed": seed, "condition": name, "overlap": overlap, "lr": lr,
            "acq_final": acq[-1], "acq_speed": fb.episodes_to_criterion(acq, eval_every)}


def sign_flip_p(x, rng, n=10_000):
    """Two-sided: how often does flipping the sign of each value at random give
    a mean at least as far from 0 as the real one?"""
    flips = rng.choice([-1, 1], size=(n, len(x)))
    return float((np.abs((flips * x).mean(1)) >= abs(x.mean())).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="2 seeds, 600 episodes, smoke test only")
    parser.add_argument("--seed_start", type=int, default=80)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--eval_every", type=int, default=50)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.check:
        args.seeds, args.episodes = 2, 600
        print("CHECK MODE: 2 seeds, 600 episodes. Only tests that it runs; ignore the numbers.")

    seeds = range(args.seed_start, args.seed_start + args.seeds)
    print(f"Seeds {seeds.start}-{seeds.stop - 1}, overlaps {OVERLAPS}, lr {args.lr}, "
          f"{args.episodes} episodes, {args.workers} workers")
    jobs = [(s, c, o, args.lr, args.episodes, args.eval_every)
            for s in seeds for c in CONDITIONS for o in OVERLAPS]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=dc.init_worker) as ex:
        futures = [ex.submit(run_one, j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            rows.append(f.result())
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} runs done", flush=True)
    df = pd.DataFrame(rows).sort_values(["condition", "overlap", "seed"])
    never = args.episodes + args.eval_every
    df["acq_speed_or_never"] = df.acq_speed.fillna(never)

    speed = df.pivot_table(index="seed", columns=["condition", "overlap"], values="acq_speed_or_never")
    gap = np.log(speed["dense"] / speed["connectome"])          # [seed, overlap]

    print(f"\nEpisodes to 0.9, mean ± SD over {args.seeds} seeds ('never' counted as {never}):")
    print(f"{'overlap':>8}{'connectome':>16}{'dense':>16}{'dense/conn':>12}{'never c/d':>11}")
    for o in OVERLAPS:
        c, d = speed["connectome"][o], speed["dense"][o]
        nc = df[(df.condition == "connectome") & (df.overlap == o)].acq_speed.isna().sum()
        nd = df[(df.condition == "dense") & (df.overlap == o)].acq_speed.isna().sum()
        print(f"{o:>8}{c.mean():>9.0f} ± {c.std(ddof=0):<4.0f}{d.mean():>9.0f} ± {d.std(ddof=0):<4.0f}"
              f"{np.exp(gap[o].mean()):>12.2f}{f'{nc}/{nd}':>11}")

    if args.seeds >= 5:
        x = np.array(OVERLAPS)
        slopes = np.array([np.polyfit(x, gap.loc[s, OVERLAPS].to_numpy(), 1)[0] for s in gap.index])
        rng = np.random.default_rng(0)
        print("\nPRIMARY TEST (stated before the run): slope of log(dense/connectome) vs overlap")
        print(f"  mean slope {slopes.mean():+.3f} per unit overlap "
              f"(dense/connectome ratio x{np.exp(slopes.mean() * 0.75):.2f} from overlap 0 to 0.75), "
              f"p = {sign_flip_p(slopes, rng):.3f}, positive on {(slopes > 0).sum()} of {len(slopes)} seeds")
        boot = [rng.choice(slopes, len(slopes)).mean() for _ in range(10_000)]
        print(f"  95% bootstrap CI for the mean slope: {np.percentile(boot, 2.5):+.3f} to "
              f"{np.percentile(boot, 97.5):+.3f}")
        print("\nExploratory: is dense slower than connectome at each overlap? (log-ratio, sign-flip p)")
        for o in OVERLAPS:
            print(f"  overlap {o:<5} p = {sign_flip_p(gap[o].to_numpy(), rng):.3f}")

    name = "overlap_sweep_check.csv" if args.check else f"overlap_sweep_seeds{seeds.start}-{seeds.stop - 1}.csv"
    out = os.path.join(fb.HERE, name)
    df.to_csv(out, index=False)
    print(f"\nAll runs saved to {out}")


if __name__ == "__main__":
    main()
