"""
fetch_malecns.py - Step 1 on the male CNS connectome: is its KC->MBON wiring
complete enough (and named the same way) to rerun Fly_Brain6 on?

WHY THIS CONNECTOME
  FlyWire turned out to be missing most KC->MBON synapses (about 1/5 of the
  hemibrain's per KC, and almost none onto MBON01/04/05/06; flywire_vs_hemibrain.txt).
  The male CNS (male-cns v1.0, Janelia, CC BY, on neuPrint like the hemibrain) is a
  whole male fly brain + nerve cord, imaged and reconstructed at Janelia like the
  hemibrain. It is a different fly AND a different sex, so some MBON numbers may
  differ for real biological reasons.

WHAT THIS STEP DOES (descriptive only, no test):
  1. lists the neuron properties the dataset offers and the KC / MBON type names
  2. splits KCs by soma side, and MBONs by the mushroom body their dendrites are in
  3. per side: KC->MBON synapses per KC (hemibrain: 165), density at several cutoffs
     (hemibrain: 17.8% at >= 3), and synapses per MBON type next to the hemibrain's
  4. saves malecns/<side>/kc_mbon_adjacency.npz in the same format as the hemibrain file

The PN, dopamine and visual-input files come in the next step, only if this one
looks complete.

Run (same token as the hemibrain scripts):
    python3.13 fetch_malecns.py | tee malecns_fetch_log.txt
"""
import os
import numpy as np
import pandas as pd
import neuprint as npx

HERE = os.path.dirname(os.path.abspath(__file__))
VIS = ["KCg-d", "KCab-p"]

client = npx.Client(
    "neuprint.janelia.org",
    dataset="male-cns:v1.0",
    token=os.environ["NEUPRINT_APPLICATION_CREDENTIALS"],
)

kc_crit = npx.NeuronCriteria(type="KC.*", regex=True)
mbon_crit = npx.NeuronCriteria(type="MBON.*", regex=True)
kcs, _ = npx.fetch_neurons(kc_crit, client=client)
mbons, _ = npx.fetch_neurons(mbon_crit, client=client)

print("Neuron properties offered:", sorted(kcs.columns.tolist()))
print(f"\nKCs: {len(kcs)}   KC types: {kcs.type.value_counts().to_dict()}")
print(f"MBONs: {len(mbons)} neurons, {mbons.type.nunique()} types: {sorted(mbons.type.unique())}")


def side_of(df):
    """Soma side from a side column if the dataset has one, else from the instance suffix (_L/_R)."""
    for col in ["somaSide", "side", "rootSide"]:
        if col in df.columns and df[col].notna().any():
            return df[col].astype(str).str.upper().str[0], col
    return df.instance.astype(str).str.extract(r"_([LR])$")[0], "instance suffix"


kcs["side"], how = side_of(kcs)
mbons["side"], _ = side_of(mbons)
print(f"\nSide taken from: {how}")
print("KCs per side:", kcs.side.value_counts(dropna=False).to_dict(),
      "  MBONs per side:", mbons.side.value_counts(dropna=False).to_dict())

_, conns = npx.fetch_adjacencies(kc_crit, mbon_crit, client=client)
conns = conns.groupby(["bodyId_pre", "bodyId_post"], as_index=False)["weight"].sum()
print(f"\nKC->MBON: {len(conns):,} connected pairs, {conns.weight.sum():,} synapses in total")

hb = np.load(os.path.join(HERE, "kc_mbon_adjacency.npz"), allow_pickle=True)
hb_t = hb["mbon_types"].astype(str)
hb_per_type = {t: hb["W"][:, hb_t == t].sum() for t in sorted(set(hb_t))}

# Which mushroom body is each MBON's dendrite in? Some MBONs (MBON03, 04, 05, 06, 25, 34)
# have their soma on the OPPOSITE side from their dendrites (the hemibrain shows the same:
# MBON05(y4>y1y2)_L gets all its KC input from the right mushroom body). Assign each MBON
# to the side whose KCs give it the most synapses.
kc_side = dict(zip(kcs.bodyId, kcs.side))
cs = conns.assign(s=conns.bodyId_pre.map(kc_side))
dom = cs.groupby(["bodyId_post", "s"]).weight.sum().unstack(fill_value=0).idxmax(axis=1)
mbons["soma_side"] = mbons.side
mbons["side"] = mbons.bodyId.map(dom).fillna(mbons.soma_side)
print("MBONs whose dendrites are in the opposite mushroom body from their soma:",
      sorted(mbons.type[mbons.side != mbons.soma_side].tolist()))

for side in ["L", "R"]:
    k = kcs[kcs.side == side].sort_values(["type", "bodyId"])
    m = mbons[mbons.side == side].sort_values(["type", "bodyId"])
    if len(k) == 0 or len(m) == 0:
        print(f"\n(no KCs or MBONs on side {side})")
        continue
    ki = {b: i for i, b in enumerate(k.bodyId)}
    mi = {b: i for i, b in enumerate(m.bodyId)}
    c = conns[conns.bodyId_pre.isin(ki) & conns.bodyId_post.isin(mi)]
    W = np.zeros((len(k), len(m)))
    W[c.bodyId_pre.map(ki).values, c.bodyId_post.map(mi).values] = c.weight.values
    kt, mt = k.type.values.astype(str), m.type.values.astype(str)
    vis = np.isin(kt, VIS)

    print(f"\n================ side {side}: {len(k)} KCs, {len(m)} MBONs ================")
    print(f"KC->MBON synapses per KC: all {W.sum(1).mean():.1f}, visual {W[vis].sum(1).mean():.1f}"
          f"   (hemibrain 165 / 156; FlyWire ~35 / ~26)")
    print("Density (hemibrain 17.8% at >= 3):",
          "  ".join(f">={t}: {(W >= t).mean():.1%}" for t in [1, 3, 5, 10]))
    print(f"{'MBON type':14}{'hemibrain':>10}{'male-cns':>10}{'ratio':>7}{'vis%':>6}")
    for t in sorted(set(hb_per_type) | set(mt)):
        h = hb_per_type.get(t, 0)
        cols = mt == t
        f = W[:, cols].sum()
        v = W[vis][:, cols].sum()
        print(f"{t:14}{h:10.0f}{f:10.0f}{(f / h if h else float('nan')):7.2f}"
              f"{(100 * v / f if f else 0):6.0f}")

    out = os.path.join(HERE, "malecns", "left" if side == "L" else "right")
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "kc_mbon_adjacency.npz"), W=W,
             kc_ids=k.bodyId.values, kc_types=kt, mbon_ids=m.bodyId.values, mbon_types=mt)
    print(f"Saved {out}/kc_mbon_adjacency.npz")
