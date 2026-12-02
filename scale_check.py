"""
scale_check.py - Is sparse wiring faster only because its MBONs are less active?

Each MBON's activity is the sum of its connected, active KCs. A dense MBON hears
every active KC, so it is about 3.9x more active than a connectome MBON
(0.74 vs 0.19 at the start). The MBON->arm readout learns on top of that, at the
same learning rate in every condition, so the two conditions hand the readout
inputs of very different size.

This script removes that difference without changing the wiring:
  connectome         - as before
  dense              - as before
  dense_scaled       - dense, MBON activity multiplied by 0.256 (the connectome's
                       density), so it is as active as a connectome MBON
  connectome_scaled  - connectome, MBON activity divided by 0.256, so it is as
                       active as a dense MBON
Everything else (seeds, odors, start weights, lr 0.03) is identical. Acquisition only.

A pilot on throwaway seeds 900-919 suggested scale explains most of the gap.
This run tests that on seeds never used before.

Decision rule (stated before the real run, seeds 110-129):
  PRIMARY: dense_scaled vs dense on acq_speed, two-sided paired sign-flip, p < 0.05.
    dense_scaled faster -> MBON activity scale is a cause of dense being slow.
  Pre-stated descriptive number: share of the connectome-dense gap that scaling
  closes = (dense - dense_scaled) / (dense - connectome), with a bootstrap CI.
  Near 100% -> scale explains the sparse advantage; near 0% -> it doesn't.
  "Never reached 0.9" counts as 3,050 episodes. Everything else is exploratory.

Run:  python3.13 scale_check.py --check   (smoke test)
      python3.13 scale_check.py           (seeds 110-129)
Needs Fly_Brain4.py, dense_control.py and both .npz files in the same folder.
"""
import os
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import Fly_Brain4 as fb
import dense_control as dc

CONDITIONS = ["connectome", "dense", "dense_scaled", "connectome_scaled"]


class Scaled(fb.MushroomBody):
    """Same as MushroomBody, but MBON activity is multiplied by a fixed number."""

    def __init__(self, mask, pn_kc, scale):
        super().__init__(mask, pn_kc)
        self.scale = scale

    def forward(self, odor):
        kc = self.kc_activity(odor)
        w = F.softplus(self.kc_mbon_raw) * self.mask
        return self.readout(self.scale * (kc @ w.T))


def build(name, seed, M, pn_kc):
    density = float(M.mean())
    if name == "dense_scaled":
        return Scaled(np.ones_like(M), pn_kc, density)
    if name == "connectome_scaled":
        return Scaled(M, pn_kc, 1.0 / density)
    return dc.build_agent(name, seed, M, pn_kc)


def run_one(job):
    seed, name, lr, episodes, eval_every = job
    M, pn_kc = dc._DATA["M"], dc._DATA["pn_kc"]
    torch.manual_seed(seed)
    task = fb.OdorTask(np.random.default_rng(seed))
    agent = build(name, seed, M, pn_kc)
    opt = torch.optim.Adam(agent.parameters(), lr=lr)
    explore = np.random.default_rng(seed + 10_000)
    acq = fb.run_phase(agent, opt, task, episodes, eval_every, explore,
                       lambda ep: max(0.1, 1.0 - ep / (0.3 * episodes)))
    return {"seed": seed, "condition": name, "lr": lr,
            "acq_final": acq[-1], "acq_speed": fb.episodes_to_criterion(acq, eval_every)}


def sign_flip_p(x, rng, n=10_000):
    flips = rng.choice([-1, 1], size=(n, len(x)))
    return float((np.abs((flips * x).mean(1)) >= abs(x.mean())).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--seed_start", type=int, default=110)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--eval_every", type=int, default=50)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.check:
        args.seeds, args.episodes = 1, 600
        print("CHECK MODE: 1 seed, 600 episodes. Only tests that it runs; ignore the numbers.")

    seeds = range(args.seed_start, args.seed_start + args.seeds)
    print(f"Seeds {seeds.start}-{seeds.stop - 1}, lr {args.lr}, {args.episodes} episodes, {args.workers} workers")
    jobs = [(s, c, args.lr, args.episodes, args.eval_every) for s in seeds for c in CONDITIONS]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=dc.init_worker) as ex:
        futures = [ex.submit(run_one, j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            rows.append(f.result())
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} runs done", flush=True)
    df = pd.DataFrame(rows).sort_values(["condition", "seed"])
    never = args.episodes + args.eval_every
    df["acq_speed_or_never"] = df.acq_speed.fillna(never)
    sp = df.pivot(index="seed", columns="condition", values="acq_speed_or_never")

    print(f"\nEpisodes to 0.9, mean ± SD ('never' counted as {never}); final score")
    for c in CONDITIONS:
        n_never = df[df.condition == c].acq_speed.isna().sum()
        fin = df[df.condition == c].acq_final
        print(f"  {c:<18}{sp[c].mean():>7.0f} ± {sp[c].std(ddof=0):<5.0f} final {fin.mean():.3f}"
              f"   ({n_never} never reached 0.9)")

    if args.seeds >= 5:
        rng = np.random.default_rng(0)
        x = (sp["dense_scaled"] - sp["dense"]).to_numpy()
        print("\nPRIMARY TEST (stated before the run): dense_scaled vs dense, acq_speed, p < 0.05")
        print(f"  dense_scaled {sp['dense_scaled'].mean():.0f} vs dense {sp['dense'].mean():.0f} episodes, "
              f"p = {sign_flip_p(x, rng):.3f}, dense_scaled faster on {(x < 0).sum()} of {len(x)} seeds")
        idx = np.arange(len(sp))
        def share(i):
            s = sp.iloc[i]
            return (s.dense.mean() - s.dense_scaled.mean()) / (s.dense.mean() - s.connectome.mean())
        boot = [share(rng.choice(idx, len(idx))) for _ in range(10_000)]
        print(f"  Share of the connectome-dense gap closed by scaling: {share(idx):.0%} "
              f"(95% bootstrap CI {np.percentile(boot, 2.5):.0%} to {np.percentile(boot, 97.5):.0%})")
        print(f"  (connectome-dense gap in this run: {(sp.dense - sp.connectome).mean():.0f} episodes)")
        print("\nExploratory paired p-values on acq_speed:")
        for a, b in [("connectome", "dense"), ("dense_scaled", "connectome"),
                     ("connectome_scaled", "connectome"), ("connectome_scaled", "dense")]:
            d = (sp[a] - sp[b]).to_numpy()
            print(f"  {a + ' vs ' + b:<38} mean diff {d.mean():>+6.0f}   p = {sign_flip_p(d, rng):.3f}")

    name = "scale_check_check.csv" if args.check else f"scale_check_seeds{seeds.start}-{seeds.stop - 1}.csv"
    out = os.path.join(fb.HERE, name)
    df.to_csv(out, index=False)
    print(f"\nAll runs saved to {out}")


if __name__ == "__main__":
    main()
