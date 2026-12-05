"""
leverage_malecns.py - EXPLORATORY, descriptive (no simulation). Does a first-order
estimate of how strongly a wiring routes visual KCs onto the MBONs that learn from
punishment explain each wiring's punished-cue score?

From Fly_Brain6 (graded labels): punishing a cue depresses an active KC's synapse
onto MBON i in proportion to (1 - p_i), MBON i's activity is normalised by its
in-degree, and approach drive weighs MBON i by (1 - p_i)/sum(1 - p) - p_i/sum(p).
So the first-order drop in approach drive per punished visual trial is
    sum_i (1 - p_i) * (visual KCs on i / in-degree of i) * ((1 - p_i)/A - p_i/B).
Computed for the real male CNS wiring and the same 100 random wirings as
placebo7_malecns.py (seeds 900000-900099), then compared with each wiring's
punished-cue score from the committed placebo CSVs.
    python3.13 leverage_malecns.py left
    python3.13 leverage_malecns.py right
"""
import os, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
def shuffle(M, rng, swaps_per_edge=10):        # identical to Fly_Brain4.degree_preserving_shuffle
    M = M.astype(bool).copy(); kc, mb = np.nonzero(M); n = len(kc)
    for _ in range(swaps_per_edge * n):
        i, j = rng.integers(n, size=2)
        a, b, c, d = kc[i], mb[i], kc[j], mb[j]
        if b == d or a == c or M[a, d] or M[c, b]: continue
        M[a, b] = M[c, d] = False; M[a, d] = M[c, b] = True; mb[i], mb[j] = d, b
    return M
def leverage(M, vis, p):
    """How much punishing an active visual KC set lowers approach drive (first-order, from Fly_Brain6.learn/approach_drive)."""
    indeg = M.sum(0); c = M[vis].sum(0) / indeg
    A, B = (1 - p).sum(), p.sum()
    return float(((1 - p) * c * ((1 - p) / A - p / B)).sum()), float((p * c * ((1 - p) / A - p / B)).sum())
side = sys.argv[1]
base = os.path.join(HERE, "malecns", side)
d = np.load(base + "/kc_mbon_adjacency.npz", allow_pickle=True); g = np.load(base + "/pn_kc_adjacency.npz", allow_pickle=True)
v = np.load(base + "/dan_mbon.npz", allow_pickle=True)
M = d["W"] >= 3; anypn = (g["G"] >= 3).sum(0) > 0; keep = M[anypn].sum(0) >= 10; M = M[:, keep]; vis = ~anypn
p = v["pam_share_mb"].astype(float); gap = np.isnan(p); p[gap] = v["pam_share"][gap]; p = p[keep]
out = [("-1",) + leverage(M, vis, p)]
for k in range(100):
    out.append((str(k),) + leverage(shuffle(M, np.random.default_rng(900000 + k)), vis, p))
lev = pd.DataFrame(out, columns=["wiring", "pun", "rew"]).astype({"wiring": int}).set_index("wiring")
files = {"left": ["placebo7_malecns_left_100x60_own_seeds6400-6459.csv"],
         "right": ["placebo7_malecns_right_seeds6100-6119.csv",
                   "placebo7_malecns_right_mbon33-0.27_100x60_own_seeds7200-7259.csv"]}[side]
for f in files:
    sc = pd.read_csv(os.path.join(HERE, f)).groupby("wiring").auc_nonodor_bad_w.mean()
    j = lev.join(sc); pl = j.drop(-1); real = j.loc[-1]
    b = np.polyfit(pl.pun, pl.auc_nonodor_bad_w, 1); pred = np.polyval(b, real.pun)
    res = pl.auc_nonodor_bad_w - np.polyval(b, pl.pun)
    print(f"{side}, {f}:")
    print(f"  correlation of leverage with punished score over the 100 random wirings: r = {np.corrcoef(pl.pun, pl.auc_nonodor_bad_w)[0, 1]:.2f}")
    print(f"  real leverage {real.pun:.4f} (random median {pl.pun.median():.4f}; {(pl.pun < real.pun).sum()} of 100 lower)")
    print(f"  real punished score {real.auc_nonodor_bad_w:.3f}; predicted from leverage {pred:.3f}; "
          f"residual {real.auc_nonodor_bad_w - pred:+.3f} (random wirings' residual SD {res.std():.3f})")
