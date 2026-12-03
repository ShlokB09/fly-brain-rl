"""
tune6.py - Does the real wiring still win when EACH wiring gets its own best
learning rates? (REPORT 4.17)

Why: every Fly_Brain6 run so far used one shared setting (eta 0.1, rho 0.01) for
both wirings. Liu 2026 (arXiv:2611.14508) showed, in a similar FlyWire model,
that a real-wiring advantage measured under one shared setting can shrink or
reverse when each wiring is tuned separately. The shared setting here was chosen
on throwaway seeds pooled over both wirings, which is fair, but it could still
happen to suit the real wiring better.

Terms:
  eta - how much one dopamine pairing weakens an active KC->MBON synapse
  rho - how fast an active synapse without dopamine recovers toward full strength

Step 1, tuning (seeds 1600-1629): run every (eta, rho) pair in the grid below for
  each wiring and pick, separately for each wiring, the pair with the highest mean
  auc_nonodor. Nothing is tested here.
Step 2, test (fresh seeds 1700-1899): run each wiring at its OWN best pair.

Stated 2026-12-03, before any run of this script:
  PRIMARY: connectome (its best setting) vs degree_shuffle (its best setting),
  auc_nonodor, two-sided paired sign-flip, p < 0.05.
  SECONDARY: same comparison on auc_nonodor_bad (connectome higher, p < 0.025).
  Pass: the advantage is not an artifact of a shared setting.
  Primary fails: the earlier advantage depended on the shared setting; REPORT
  4.12-4.16 must say so. Committed either way.
  If either wiring's best pair is on the edge of the grid, that is reported (a
  better setting might lie outside it). Grid: eta 0.03/0.1/0.3/0.6 x rho 0/0.01/0.03.
Clean input labels, overlap 0, norm indegree, 2,000 trials, as in 4.15-4.16.

Run:  python3.13 tune6.py --check     (smoke test: 1 tuning seed, 2 test seeds, 200 trials)
      python3.13 tune6.py             (about 5-10 minutes)
Needs Fly_Brain4.py, Fly_Brain5.py, Fly_Brain6.py and their data files.
"""
import os
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

import Fly_Brain4 as fb
import Fly_Brain6 as f6

HERE = os.path.dirname(os.path.abspath(__file__))
ETAS = [0.03, 0.1, 0.3, 0.6]
RHOS = [0.0, 0.01, 0.03]


def run_all(jobs, workers):
    with ProcessPoolExecutor(max_workers=workers, initializer=f6.init_worker, initargs=(True,)) as ex:
        return list(ex.map(f6.run_one, jobs, chunksize=4))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    tune_seeds, test_seeds, trials = range(1600, 1630), range(1700, 1900), 2000
    if args.check:
        tune_seeds, test_seeds, trials = range(1600, 1601), range(1700, 1702), 200
        print("CHECK MODE: only tests that it runs; ignore the numbers.")
    grid = [(e, r) for e in ETAS for r in RHOS]

    # ---------------------------------------------------------------- step 1: tuning
    print(f"Tuning: {len(grid)} settings x 2 wirings x {len(tune_seeds)} seeds (seeds {tune_seeds.start}-{tune_seeds.stop - 1})")
    jobs = [(s, c, trials, 20, (0.0, e, r, "indegree"))
            for e, r in grid for c in f6.CONDITIONS for s in tune_seeds]
    rows = run_all(jobs, args.workers)
    for row, j in zip(rows, jobs):
        row["eta"], row["rho"] = j[4][1], j[4][2]
    tune = pd.DataFrame(rows)
    table = tune.groupby(["eta", "rho", "condition"]).auc_nonodor.mean().unstack()
    print("\nMean auc_nonodor on tuning seeds (rows: eta, rho):")
    print(table.round(3).to_string())
    best = {c: table[c].idxmax() for c in f6.CONDITIONS}
    for c, (e, r) in best.items():
        edge = e in (ETAS[0], ETAS[-1]) or r == RHOS[-1]     # rho = 0 is a natural floor, not an edge
        print(f"  best for {c:<15} eta {e}, rho {r}" + ("   (on the edge of the grid)" if edge else ""))

    # ---------------------------------------------------------------- step 2: test
    print(f"\nTest: each wiring at its own best setting, seeds {test_seeds.start}-{test_seeds.stop - 1}")
    jobs = [(s, c, trials, 20, (0.0, best[c][0], best[c][1], "indegree"))
            for c in f6.CONDITIONS for s in test_seeds]
    test = pd.DataFrame(run_all(jobs, args.workers)).sort_values(["condition", "seed"])
    tab = {c: test[test.condition == c] for c in f6.CONDITIONS}
    for m in ["auc_nonodor", "auc_nonodor_bad", "auc_nonodor_good", "auc_odor"]:
        a, b = tab["connectome"][m].to_numpy(), tab["degree_shuffle"][m].to_numpy()
        print(f"  {m:<17} connectome {a.mean():.3f} ± {a.std():.2f}   shuffle {b.mean():.3f} ± {b.std():.2f}")

    if len(test_seeds) >= 5:
        rng = np.random.default_rng(0)
        a, b = tab["connectome"].auc_nonodor.to_numpy(), tab["degree_shuffle"].auc_nonodor.to_numpy()
        d = a - b
        boot = [rng.choice(d, len(d)).mean() for _ in range(10_000)]
        print("\nPRIMARY TEST (stated before the run): each wiring at its own best, auc_nonodor, p < 0.05")
        print(f"  difference {d.mean():+.3f} (95% CI {np.percentile(boot, 2.5):+.3f} to {np.percentile(boot, 97.5):+.3f}), "
              f"p = {fb.paired_permutation_p(a, b, rng):.3f}, connectome better on {(d > 0).sum()}, worse on {(d < 0).sum()}")
        a, b = tab["connectome"].auc_nonodor_bad.to_numpy(), tab["degree_shuffle"].auc_nonodor_bad.to_numpy()
        print(f"SECONDARY: auc_nonodor_bad difference {(a - b).mean():+.3f}, p = {fb.paired_permutation_p(a, b, rng):.3f} "
              f"(pass: connectome higher, p < 0.025)")
        for m in ["auc_nonodor_good", "auc_odor"]:
            print(f"  exploratory {m}: p = {fb.paired_permutation_p(tab['connectome'][m].to_numpy(), tab['degree_shuffle'][m].to_numpy(), rng):.3f}")

    suffix = "_check" if args.check else ""
    tune.to_csv(os.path.join(HERE, f"tune6_tuning_seeds1600-1629{suffix}.csv"), index=False)
    test.to_csv(os.path.join(HERE, f"tune6_test_seeds1700-1899{suffix}.csv"), index=False)
    print(f"\nSaved tune6_tuning_seeds1600-1629{suffix}.csv and tune6_test_seeds1700-1899{suffix}.csv")


if __name__ == "__main__":
    main()
