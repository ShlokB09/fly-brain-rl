"""
placebo7_malecns.py - Is the real male CNS wiring special, or would ANY fixed wiring
with the same degrees look just as "different" from fresh shuffles?

The problem this checks: every test so far compared ONE fixed wiring (the
connectome) against a NEW degree-matched shuffle on each seed. The seeds make the
p-value small, but they only vary the task and the shuffle, never the "real"
wiring. Any single fixed wiring has its own quirks, so a fixed random wiring might
also differ from fresh shuffles with p < 0.001. If so, the earlier p-values say
"this wiring is not an average shuffle", not "this wiring is special".

The placebo: draw 100 fixed degree-preserving shuffles of the male CNS wiring
("placebo wirings"). Treat each exactly as the connectome is treated: run it and
a fresh shuffle on the same 20 seeds, and take the mean difference. That gives the
spread of differences a wiring shows just by being one fixed random draw. Then run
the real connectome on the same 20 seeds and see where it falls in that spread.

Settings as in REPORT 4.22: eta 0.003, rho 0.1, graded labels from mushroom-body-only
PAM shares, clean inputs, overlap 0, indegree norm, 2,000 trials.

Stated 2026-12-03, before any run of this script:
  python3.13 placebo7_malecns.py --side left  --seed_start 6000
  python3.13 placebo7_malecns.py --side right --seed_start 6100
  (placebo wirings drawn with seeds 900000-900099; the same 20 task seeds for all)
  Statistic: mean over the 20 seeds of (wiring - fresh shuffle) on auc_nonodor_bad.
  PRIMARY, for EACH hemisphere: empirical two-sided p = (1 + number of placebo
    wirings with |difference| >= |connectome difference|) / 101, p < 0.05.
    Special in both hemispheres: p < 0.05 on both sides, connectome lower.
    Otherwise: the real wiring's tilt is within what a random fixed wiring shows,
    and the earlier "p < 0.001" overstated how special it is.
  SECONDARY: the same on auc_nonodor_good (connectome higher).
  Reported, no test: the placebo spread (SD, 2.5th-97.5th percentile), and how many
    placebo wirings would have "passed" a paired test at p < 0.025 on these 20 seeds.
  Committed either way.

Hemibrain placebo (stated 2026-12-03, after the male CNS placebo and before any
hemibrain placebo run):
  Sections 4.12-4.21 all rest on the hemibrain connectome-vs-shuffle paired test,
  which 4.24 showed is too lenient. Same placebo on the hemibrain, with the most
  careful hemibrain labels (REPORT 4.21 B: graded, MBON11 = 0.06, MBON33 = 0.285,
  eta 0.003, rho 0.1, clean inputs), same 100 placebo seeds (900000-900099):
    python3.13 placebo7_malecns.py --dataset hemibrain --seed_start 6200
  PRIMARY: empirical two-sided p on auc_nonodor_bad < 0.05, connectome lower.
    Pass: the hemibrain tilt is beyond random wiring.
    Fail: the hemibrain results of 4.20-4.21 are within what a random fixed
    wiring shows, and the report must say the hemibrain alone does not support
    a wiring-specific claim.
  SECONDARY: auc_nonodor_good, connectome higher. Committed either way.

Smoke test: python3.13 placebo7_malecns.py --side left --seed_start 6000 --check
Needs malecns/<side>/ from fetch_malecns.py and fetch_malecns2.py.
"""
import os
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
N_PLACEBO, N_SEEDS, PLACEBO_SEED = 100, 20, 900000
SETTINGS = (0.0, 0.003, 0.1, "indegree")      # overlap, eta, rho, norm (REPORT 4.22)

def make_data_dir(side):
    """Copy of the male CNS files with pam_share = mushroom-body-only share (as in tune7_malecns.py)."""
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
    np.savez(os.path.join(dst, "dan_mbon.npz"), **v)
    return dst


if __name__ == "__main__":
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--dataset", choices=["malecns", "hemibrain"], default="malecns")
    pre.add_argument("--side", choices=["left", "right"])
    a0 = pre.parse_known_args()[0]
    if a0.dataset == "hemibrain":
        os.environ["FLY7_DATA_DIR"] = HERE                       # the hemibrain files in this folder
        os.environ["FLY7_PAM_OVERRIDE"] = "MBON11=0.06 MBON33=0.285"   # REPORT 4.21 B
    else:
        assert a0.side, "--side is required for the male CNS"
        os.environ["FLY7_DATA_DIR"] = make_data_dir(a0.side)
        os.environ["FLY7_PAM_OVERRIDE"] = ""

import Fly_Brain5 as fb5   # noqa: E402
fb5.HERE = os.environ["FLY7_DATA_DIR"]
import Fly_Brain4 as fb    # noqa: E402
import Fly_Brain6 as f6    # noqa: E402

INIT = (True, "punish", True, tuple(os.environ["FLY7_PAM_OVERRIDE"].split()))  # clean, MBON33 as measured, graded


def one(job):
    """wiring = -1 for the real connectome, k >= 0 for placebo wiring k.
    Returns this wiring's run and a fresh-shuffle run on the same seed."""
    wiring, seed, trials = job
    D = f6._DATA
    real = D["M"]
    if wiring >= 0:
        D["M"] = fb.degree_preserving_shuffle(real, np.random.default_rng(PLACEBO_SEED + wiring))
    try:
        a = f6.run_one((seed, "connectome", trials, 20, SETTINGS))      # uses D["M"] as is
        b = f6.run_one((seed, "degree_shuffle", trials, 20, SETTINGS))  # fresh shuffle of D["M"]
    finally:
        D["M"] = real
    return {"wiring": wiring, "seed": seed,
            **{f"{m}_w": a[m] for m in ["auc_nonodor_bad", "auc_nonodor_good", "auc_nonodor"]},
            **{f"{m}_s": b[m] for m in ["auc_nonodor_bad", "auc_nonodor_good", "auc_nonodor"]}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["malecns", "hemibrain"], default="malecns")
    parser.add_argument("--side", choices=["left", "right"])
    parser.add_argument("--seed_start", type=int, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    n_plac, n_seeds, trials = (3, 2, 200) if args.check else (N_PLACEBO, N_SEEDS, 2000)
    if args.check:
        print("CHECK MODE: only tests that it runs; ignore the numbers.")
    seeds = range(args.seed_start, args.seed_start + n_seeds)
    where = "HEMIBRAIN (4.21 B labels)" if args.dataset == "hemibrain" else f"MALE CNS {args.side}"
    print(f"{where}: real wiring + {n_plac} placebo wirings, seeds {seeds.start}-{seeds.stop - 1}, "
          f"eta {SETTINGS[1]}, rho {SETTINGS[2]}, graded labels, clean inputs")
    jobs = [(w, s, trials) for w in range(-1, n_plac) for s in seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=f6.init_worker, initargs=INIT) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)} done")
    df = pd.DataFrame(rows).sort_values(["wiring", "seed"])
    rng = np.random.default_rng(0)

    for m, label in [("auc_nonodor_bad", "PRIMARY"), ("auc_nonodor_good", "SECONDARY"), ("auc_nonodor", "reported")]:
        d = (df[f"{m}_w"] - df[f"{m}_s"]).groupby(df.wiring).mean()
        real, plac = d.loc[-1], d.drop(-1).to_numpy()
        p = (1 + (np.abs(plac) >= abs(real)).sum()) / (len(plac) + 1)
        passed = 0
        for k in range(len(plac)):
            sub = df[df.wiring == k]
            if fb.paired_permutation_p(sub[f"{m}_w"].to_numpy(), sub[f"{m}_s"].to_numpy(), rng) < 0.025:
                passed += 1
        print(f"\n{label}: {m}, mean (wiring - fresh shuffle) over {n_seeds} seeds")
        print(f"  real connectome     {real:+.3f}")
        print(f"  placebo wirings     mean {plac.mean():+.3f}, SD {plac.std():.3f}, "
              f"2.5-97.5%: {np.percentile(plac, 2.5):+.3f} to {np.percentile(plac, 97.5):+.3f}, "
              f"min {plac.min():+.3f}, max {plac.max():+.3f}")
        print(f"  empirical p = {p:.3f}  ({(np.abs(plac) >= abs(real)).sum()} of {len(plac)} placebos as extreme)")
        print(f"  placebo wirings that 'pass' a paired test at p < 0.025 on these seeds: {passed} of {len(plac)}")

    suffix = "_check" if args.check else ""
    tag = "hemibrain" if args.dataset == "hemibrain" else f"malecns_{args.side}"
    out = f"placebo7_{tag}_seeds{seeds.start}-{seeds.stop - 1}{suffix}.csv"
    df.to_csv(os.path.join(HERE, out), index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
