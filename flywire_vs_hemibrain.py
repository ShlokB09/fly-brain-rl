"""
flywire_vs_hemibrain.py - Is FlyWire's KC->MBON wiring comparable to the hemibrain's?

Compares, per MBON type, the KC->MBON synapse counts in the hemibrain files
(kc_mbon_adjacency.npz) with FlyWire v783 left and right (flywire/<side>/), and
the share of each MBON's KC synapses that come from the visual KCs (KCg-d, KCab-p).
Also prints MBON33 and MBON11 dopamine (PAM) shares in FlyWire.

Descriptive only, no test. Needs only numpy.
Run:  python3.13 flywire_vs_hemibrain.py | tee flywire_vs_hemibrain.txt
"""
import numpy as np

VIS = ["KCg-d", "KCab-p"]


def per_type(path):
    d = np.load(path, allow_pickle=True)
    W, mt, vis = d["W"], d["mbon_types"].astype(str), np.isin(d["kc_types"].astype(str), VIS)
    out = {t: (W[:, mt == t].sum(), W[vis][:, mt == t].sum()) for t in sorted(set(mt))}
    return out, W.sum(1).mean(), W[vis].sum(1).mean()


hb, hb_kc, hb_vis = per_type("kc_mbon_adjacency.npz")
fl, fl_kc, fl_vis = per_type("flywire/left/kc_mbon_adjacency.npz")
fr, fr_kc, fr_vis = per_type("flywire/right/kc_mbon_adjacency.npz")

print("Mean KC->MBON synapses per KC (all KCs / visual KCs):")
print(f"  hemibrain {hb_kc:6.1f} / {hb_vis:6.1f}")
print(f"  FlyWire L {fl_kc:6.1f} / {fl_vis:6.1f}")
print(f"  FlyWire R {fr_kc:6.1f} / {fr_vis:6.1f}")

print("\nKC->MBON synapses per MBON type; vis% = share from visual KCs")
print(f"{'type':14}{'HB':>8}{'vis%':>6}{'FW-L':>8}{'vis%':>6}{'FW-R':>8}{'vis%':>6}{'FW/HB':>7}")
for t in sorted(set(hb) | set(fl) | set(fr)):
    row = f"{t:14}"
    for d in (hb, fl, fr):
        tot, v = d.get(t, (0, 0))
        row += f"{tot:8.0f}{(100 * v / tot if tot else 0):6.0f}"
    h = hb.get(t, (0, 0))[0]
    f = (fl.get(t, (0, 0))[0] + fr.get(t, (0, 0))[0]) / 2
    row += f"{(f / h if h else float('nan')):7.2f}"
    print(row)

print("\nPAM share (share_all = anywhere on MBON, hemibrain method; share_MB = inside mushroom body)")
for side in ["left", "right"]:
    d = np.load(f"flywire/{side}/dan_mbon.npz", allow_pickle=True)
    for t in ["MBON33", "MBON11"]:
        i = [k for k, n in enumerate(d["mbon_instances"].astype(str)) if n.startswith(t + "_")]
        print(f"  {side:5} {t}: share_all {np.round(d['pam_share'][i], 2).tolist()}  "
              f"share_MB {np.round(d['pam_share_mb'][i], 2).tolist()}")
print("  hemibrain: MBON33 0.42, MBON11 0.75")
