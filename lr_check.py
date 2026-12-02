"""
lr_check.py - Is "sparse learns faster than dense" real, or just a learning-rate artifact?

All three conditions in Fly_Brain4.py used lr = 0.01. Dense has ~4x more
trainable weights, so 0.01 might simply suit it worse. This script gives every
condition its OWN best learning rate, then compares them again.

To avoid fooling ourselves, choosing and testing use different seeds:
  1. Tuning: seeds 100-109, each condition at lr 0.003 / 0.01 / 0.03.
     Each condition's best lr = the one with the fewest episodes to reach 0.9.
  2. Test: seeds 0-19 (fresh for this choice), each condition at its best lr,
     same 5 metrics and paired tests as Fly_Brain4.py.
Picking the best lr on the same seeds you report would flatter every condition
by luck, which is why the two sets are kept apart.

Runs seeds in parallel on your CPU cores.
Run:  python3.13 lr_check.py        (about 5-15 minutes)
Needs Fly_Brain4.py and both .npz files in the same folder.
"""
import io
import os
import argparse
import contextlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import torch

import Fly_Brain4 as fb

LRS = [0.003, 0.01, 0.03]
METRICS = ["acq_final", "acq_speed", "generalize", "rev_final", "rev_speed"]
_DATA = {}


def init_worker():
    torch.set_num_threads(1)  # one core per worker; parallelism comes from the pool
    with contextlib.redirect_stdout(io.StringIO()):
        M, _, pn_kc = fb.load_data()
    _DATA["M"], _DATA["pn_kc"] = M, pn_kc


def run_one(job):
    """One seed, one condition, one learning rate. Matches Fly_Brain4.run_seed exactly."""
    seed, name, lr, episodes, eval_every = job
    M, pn_kc = _DATA["M"], _DATA["pn_kc"]
    if name == "connectome":
        mask = M
    elif name == "degree_shuffle":
        mask = fb.degree_preserving_shuffle(M, np.random.default_rng(seed))
    else:
        mask = np.ones_like(M)

    torch.manual_seed(seed)
    task = fb.OdorTask(np.random.default_rng(seed))
    agent = fb.MushroomBody(mask, pn_kc)
    opt = torch.optim.Adam(agent.parameters(), lr=lr)
    explore = np.random.default_rng(seed + 10_000)
    acq = fb.run_phase(agent, opt, task, episodes, eval_every, explore,
                       lambda ep: max(0.1, 1.0 - ep / (0.3 * episodes)))
    gen = fb.generalization_score(agent, task)
    task.reverse()
    rev = fb.run_phase(agent, opt, task, episodes, eval_every, explore, lambda ep: 0.1)
    return {"seed": seed, "condition": name, "lr": lr,
            "acq_final": acq[-1], "acq_speed": fb.episodes_to_criterion(acq, eval_every),
            "generalize": gen,
            "rev_final": rev[-1], "rev_speed": fb.episodes_to_criterion(rev, eval_every)}


def run_jobs(jobs, workers, label):
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as ex:
        futures = [ex.submit(run_one, j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            rows.append(f.result())
            if i % 10 == 0 or i == len(jobs):
                print(f"  {label}: {i}/{len(jobs)} runs done", flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3000, help="per phase")
    parser.add_argument("--eval_every", type=int, default=50)
    parser.add_argument("--tune_seeds", type=int, default=10)
    parser.add_argument("--lrs", type=float, nargs="+", default=LRS)
    parser.add_argument("--test_start", type=int, default=0, help="first test seed")
    parser.add_argument("--test_seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    never = args.episodes + args.eval_every  # "never reached 0.9" counts as slower than any hit

    # ---------------------------------------------------------- 1. tuning
    print(f"Tuning on seeds 100-{99 + args.tune_seeds}, lr in {args.lrs}, {args.workers} workers")
    jobs = [(100 + s, c, lr, args.episodes, args.eval_every)
            for s in range(args.tune_seeds) for c in fb.CONDITIONS for lr in args.lrs]
    tune = run_jobs(jobs, args.workers, "tuning")
    tune["acq_speed_or_never"] = tune.acq_speed.fillna(never)
    summary = tune.groupby(["condition", "lr"]).agg(
        acq_speed=("acq_speed_or_never", "mean"), acq_final=("acq_final", "mean"),
        never_hit=("acq_speed", lambda v: v.isna().sum()))
    print("\nTuning results (mean over tuning seeds):")
    print(summary.round(3).to_string())
    # fewest episodes to 0.9 wins; ties broken by higher final score
    ranked = summary.assign(neg_final=-summary.acq_final).sort_values(["acq_speed", "neg_final"])
    best = {c: float(ranked.loc[c].index[0]) for c in fb.CONDITIONS}
    print("\nBest lr per condition:", best)

    # ---------------------------------------------------------- 2. test
    print(f"\nTesting on seeds {args.test_start}-{args.test_start + args.test_seeds - 1}, each condition at its best lr")
    jobs = [(s, c, best[c], args.episodes, args.eval_every)
            for s in range(args.test_start, args.test_start + args.test_seeds) for c in fb.CONDITIONS]
    test = run_jobs(jobs, args.workers, "test").sort_values(["condition", "seed"])

    print(f"\n{args.test_seeds} test seeds, each condition at its best lr. mean ± SD")
    print(f"{'':<16}" + "".join(f"{m:>17}" for m in METRICS))
    table = {c: {m: test[test.condition == c][m].to_numpy(dtype=float) for m in METRICS}
             for c in fb.CONDITIONS}
    for c in fb.CONDITIONS:
        cells = [f"{np.nanmean(v):>8.3g} ± {np.nanstd(v):<6.2g}" if np.isfinite(v).any()
                 else f"{'never':>17}" for v in table[c].values()]
        print(f"{c:<16}" + "".join(cells))

    rng = np.random.default_rng(0)
    print("\nPaired p-values, connectome vs each control (10 tests -> threshold 0.005):")
    for ctrl in ["degree_shuffle", "dense"]:
        ps = [fb.paired_permutation_p(table["connectome"][m], table[ctrl][m], rng) for m in METRICS]
        print(f"  vs {ctrl:<14}" + "".join(f"{p:>12.3f}" for p in ps))

    out = os.path.join(fb.HERE, f"lr_check_results_test{args.test_start}.csv")
    pd.concat([tune.assign(phase="tune"), test.assign(phase="test")]).to_csv(out, index=False)
    print(f"\nAll runs saved to {out}")


if __name__ == "__main__":
    main()
