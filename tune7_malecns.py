"""
tune7_malecns.py - Does the male CNS valence tilt (REPORT 4.22) survive when EACH
wiring gets its own best learning rates?

Why: the male CNS replication (seeds 4000-4399) used the hemibrain's settings
(eta 0.003, rho 0.1) for both wirings. In the hemibrain, tuning each wiring
separately shrank the overall advantage from +0.041 to +0.007 (REPORT 4.17-4.18;
Liu 2026 warns of exactly this). This repeats that check on the male CNS.

Same as tune6.py, but on one male CNS hemisphere, with graded labels from that
hemisphere's mushroom-body-only PAM shares (as in 4.22). Fly_Brain6 is not edited.

Step 1, tuning (30 seeds): every (eta, rho) in the grid, for each wiring; pick,
  separately for each wiring, the pair with the highest mean auc_nonodor (the same
  criterion as tune6.py). Nothing is tested here.
Step 2, test (200 fresh seeds): each wiring at its OWN best pair.
Grid (tune6's extended grid): eta 0.003 0.01 0.03 0.1 x rho 0.01 0.03 0.1 0.3.

Stated 2026-12-03, before any run of this script:
  python3.13 tune7_malecns.py --side left  --tune_start 5000 --test_start 5200
  python3.13 tune7_malecns.py --side right --tune_start 5100 --test_start 5400
  PRIMARY, for EACH hemisphere: connectome (its best) vs degree_shuffle (its best)
    on auc_nonodor_bad, two-sided paired sign-flip, p < 0.025 (0.05 split over
    two hemispheres).
    Survives tuning: connectome LOWER, p < 0.025, in BOTH hemispheres.
    Reversed: connectome HIGHER, p < 0.025, in either.
    Anything else: the tilt does not survive tuning (4.22 depended on the shared setting).
  SECONDARY: auc_nonodor_good, connectome higher (same rule).
  Reported with no test: auc_nonodor, auc_odor, the size of each effect against
    4.22, and whether either best setting is on the edge of the grid (then it is
    "the best setting found", not "the best setting").
  Clean inputs, overlap 0, norm indegree, 2,000 trials. Committed either way.

Smoke test: python3.13 tune7_malecns.py --side left --check
Needs malecns/<side>/ from fetch_malecns.py and fetch_malecns2.py.
"""
import os
import sys
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ETAS = [0.003, 0.01, 0.03, 0.1]
RHOS = [0.01, 0.03, 0.1, 0.3]


def make_data_dir(side):
    """Copy of the male CNS files with pam_share = mushroom-body-only share (as Fly_Brain7 --pam mb)."""
    import shutil
    src = os.path.join(HERE, "malecns", side)
    dst = os.path.join(HERE, "malecns", f"{side}_pammb")
    os.makedirs(dst, exist_ok=True)
    for f in ["kc_mbon_adjacency.npz", "pn_kc_adjacency.npz", "kc_other_input.csv"]:
        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    v = dict(np.load(os.path.join(src, "dan_mbon.npz"), allow_pickle=True))
    share = v["pam_share_mb"].astype(float).copy()
    gap = np.isnan(share)
    share[gap] = v["pam_share"][gap]
    v["pam_share"] = share
    assert not np.isnan(share).any()
    np.savez(os.path.join(dst, "dan_mbon.npz"), **v)
    return dst


if __name__ == "__main__":
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--side", choices=["left", "right"], required=True)
    SIDE = pre.parse_known_args()[0].side
    os.environ["FLY7_DATA_DIR"] = make_data_dir(SIDE)   # inherited by worker processes

import Fly_Brain5 as fb5   # noqa: E402
fb5.HERE = os.environ["FLY7_DATA_DIR"]                  # main process and every worker
import Fly_Brain4 as fb    # noqa: E402
import Fly_Brain6 as f6    # noqa: E402

INIT = (True, "punish", True, ())                       # clean inputs, MBON33 as measured, graded labels


def run_all(jobs, workers):
    with ProcessPoolExecutor(max_workers=workers, initializer=f6.init_worker, initargs=INIT) as ex:
        return list(ex.map(f6.run_one, jobs, chunksize=4))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", choices=["left", "right"], required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--etas", type=float, nargs="+", default=ETAS)
    parser.add_argument("--rhos", type=float, nargs="+", default=RHOS)
    parser.add_argument("--tune_start", type=int, required=True)
    parser.add_argument("--test_start", type=int, required=True)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    tune_seeds, test_seeds, trials = (range(args.tune_start, args.tune_start + 30),
                                      range(args.test_start, args.test_start + 200), 2000)
    if args.check:
        tune_seeds, test_seeds, trials = (range(args.tune_start, args.tune_start + 1),
                                          range(args.test_start, args.test_start + 2), 200)
        print("CHECK MODE: only tests that it runs; ignore the numbers.")
    print(f"MALE CNS, {args.side} hemisphere, graded labels (mushroom-body-only PAM shares), clean inputs")
    etas, rhos = sorted(args.etas), sorted(args.rhos)
    grid = [(e, r) for e in etas for r in rhos]

    # ---------------------------------------------------------------- step 1: tuning
    print(f"Tuning: {len(grid)} settings x 2 wirings x {len(tune_seeds)} seeds "
          f"(seeds {tune_seeds.start}-{tune_seeds.stop - 1})")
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
        edge = e in (etas[0], etas[-1]) or r in (rhos[0], rhos[-1])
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

        def compare(m):
            a, b = tab["connectome"][m].to_numpy(), tab["degree_shuffle"][m].to_numpy()
            d = a - b
            boot = [rng.choice(d, len(d)).mean() for _ in range(10_000)]
            return (f"difference {d.mean():+.3f} (95% CI {np.percentile(boot, 2.5):+.3f} to "
                    f"{np.percentile(boot, 97.5):+.3f}), p = {fb.paired_permutation_p(a, b, rng):.3f}, "
                    f"connectome higher on {(d > 0).sum()}, lower on {(d < 0).sum()}")

        print("\nPRIMARY TEST (stated before the run): auc_nonodor_bad, each wiring at its own best")
        print(f"  {compare('auc_nonodor_bad')}")
        print("  (survives tuning in this hemisphere: connectome LOWER and p < 0.025)")
        print(f"SECONDARY: auc_nonodor_good  {compare('auc_nonodor_good')}  (pass: connectome higher, p < 0.025)")
        for m in ["auc_nonodor", "auc_odor"]:
            print(f"  reported, no test: {m:<12} {compare(m)}")
        print("  For comparison, 4.22 at the shared setting: punished -0.080 (left) / -0.203 (right), "
              "rewarded +0.039 / +0.080")

    suffix = "_check" if args.check else ""
    f1 = f"tune7_malecns_{args.side}_tuning_seeds{tune_seeds.start}-{tune_seeds.stop - 1}{suffix}.csv"
    f2 = f"tune7_malecns_{args.side}_test_seeds{test_seeds.start}-{test_seeds.stop - 1}{suffix}.csv"
    tune.to_csv(os.path.join(HERE, f1), index=False)
    test.to_csv(os.path.join(HERE, f2), index=False)
    print(f"\nSaved {f1} and {f2}")


if __name__ == "__main__":
    main()
