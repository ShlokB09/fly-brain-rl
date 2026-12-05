"""
lesion7_malecns.py - EXPLORATORY: which output neuron carries the male CNS right
hemisphere's punished-cue deficit?

Why: the right hemisphere's real wiring is worse on punished visual cues than all
100 random wirings (REPORT 4.24, 4.30). Neither the MBON33 label (4.30) nor the
missing MBON02 (4.31) explains most of it. A first-order estimate (leverage_malecns.py)
of how strongly each wiring routes visual KCs onto punishment-side MBONs does not
explain it either: by that estimate the real wiring should do about as well as the
random ones (REPORT 4.32).

Search: remove one MBON type at a time (all its neurons, both the real wiring and
the random wirings are rebuilt without it) and rerun the placebo comparison with
10 random wirings on 20 seeds. The gap = (random median - real) on auc_nonodor_bad.
A type whose removal closes most of the gap is a candidate carrier.
This is a SEARCH over 36 conditions, so nothing here is a test. Any candidate must
then pass its own stated test on fresh seeds with 100 random wirings.

    python3.13 lesion7_malecns.py --side right --seed_start 7400
Writes one CSV per condition (placebo7_malecns_right_no<TYPE>_10x20_own_...) and
lesion7_malecns_right_summary.csv. About 36 x 220 = 7,900 simulations.
"""
import os, sys, subprocess, argparse, glob
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def mbon_types(side):
    d = np.load(os.path.join(HERE, "malecns", side, "kc_mbon_adjacency.npz"), allow_pickle=True)
    g = np.load(os.path.join(HERE, "malecns", side, "pn_kc_adjacency.npz"), allow_pickle=True)
    v = np.load(os.path.join(HERE, "malecns", side, "dan_mbon.npz"), allow_pickle=True)
    M = d["W"] >= 3
    keep = M[(g["G"] >= 3).sum(0) > 0].sum(0) >= 10                 # the MBONs the model keeps
    return sorted({str(n).rsplit("_", 1)[0] for n, k in zip(v["mbon_instances"], keep) if k})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=["left", "right"], default="right")
    ap.add_argument("--seed_start", type=int, required=True)
    ap.add_argument("--n_placebo", type=int, default=10)
    ap.add_argument("--n_seeds", type=int, default=20)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    types = mbon_types(a.side)
    conds = [None] + (types[:2] if a.check else types)
    rows = []
    for t in conds:
        cmd = [sys.executable, os.path.join(HERE, "placebo7_malecns.py"), "--side", a.side, "--stat", "own",
               "--n_placebo", str(a.n_placebo), "--n_seeds", str(a.n_seeds), "--seed_start", str(a.seed_start)]
        cmd += [] if t is None else ["--drop_mbon", t]
        cmd += ["--check"] if a.check else []
        print(f"--- {'intact' if t is None else 'without ' + t}", flush=True)
        out = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
        if out.returncode:
            print(out.stdout[-2000:], out.stderr[-2000:]); sys.exit(1)
        f = out.stdout.strip().splitlines()[-1].replace("Saved ", "")
        df = pd.read_csv(os.path.join(HERE, f))
        row = {"removed": t or "(none)"}
        for m in ["auc_nonodor_bad", "auc_nonodor_good", "auc_nonodor"]:
            v = df.groupby("wiring")[f"{m}_w"].mean()
            real, plac = v.loc[-1], v.drop(-1)
            row[f"{m}_real"], row[f"{m}_gap"] = real, plac.median() - real
        rows.append(row)
        print(f"    punished: real {row['auc_nonodor_bad_real']:.3f}, gap to random median {row['auc_nonodor_bad_gap']:+.3f}", flush=True)
    s = pd.DataFrame(rows)
    base = s.loc[0, "auc_nonodor_bad_gap"]
    s["share_of_gap_closed"] = 1 - s["auc_nonodor_bad_gap"] / base
    s = pd.concat([s.iloc[:1], s.iloc[1:].sort_values("auc_nonodor_bad_gap")])
    print("\nRanked by punished-cue gap after removal (smaller = removal closes more of the gap):")
    print(s[["removed", "auc_nonodor_bad_real", "auc_nonodor_bad_gap", "share_of_gap_closed"]].round(3).to_string(index=False))
    out = f"lesion7_malecns_{a.side}_summary{'_check' if a.check else ''}.csv"
    s.to_csv(os.path.join(HERE, out), index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
