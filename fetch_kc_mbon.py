"""
fetch_kc_mbon.py - Step 1 check: how dense is the Kenyon cell -> MBON wiring?

Pulls every KC -> MBON connection from the hemibrain, prints how dense the
wiring is, and saves it to kc_mbon_adjacency.npz for the next steps.

Run:  python3 fetch_kc_mbon.py
"""
import os
import numpy as np
import pandas as pd
import neuprint as npx

client = npx.Client(
    "neuprint.janelia.org",
    dataset="hemibrain:v1.2.1",
    token=os.environ["NEUPRINT_APPLICATION_CREDENTIALS"],
)

kc_crit = npx.NeuronCriteria(type="KC.*", regex=True)
mbon_crit = npx.NeuronCriteria(type="MBON.*", regex=True)

kcs, _ = npx.fetch_neurons(kc_crit, client=client)
mbons, _ = npx.fetch_neurons(mbon_crit, client=client)
kcs = kcs.sort_values(["type", "bodyId"]).reset_index(drop=True)
mbons = mbons.sort_values(["type", "bodyId"]).reset_index(drop=True)
print(f"Kenyon cells: {len(kcs)}   MBONs: {len(mbons)} neurons, {mbons.type.nunique()} types")

# one row per brain region per pair -> add them up per neuron pair
_, conns = npx.fetch_adjacencies(kc_crit, mbon_crit, client=client)
conns = conns.groupby(["bodyId_pre", "bodyId_post"], as_index=False)["weight"].sum()

kc_idx = {b: i for i, b in enumerate(kcs.bodyId)}
mb_idx = {b: i for i, b in enumerate(mbons.bodyId)}
W = np.zeros((len(kcs), len(mbons)))  # W[kc, mbon] = synapse count
for pre, post, w in conns.itertuples(index=False):
    if pre in kc_idx and post in mb_idx:
        W[kc_idx[pre], mb_idx[post]] = w


# ---------------------------------------------------------------- 1. overall density
# Very small synapse counts are more likely tracing errors, so check several cutoffs.
print("\nDensity (share of all KC-MBON pairs that are connected):")
for t in [1, 3, 5, 10]:
    print(f"  >= {t:>2} synapses: {(W >= t).mean():.1%}")

M = W >= 3  # main mask from here on

# ---------------------------------------------------------------- 2. degrees
per_mbon = M.sum(0)  # how many KCs feed each MBON
per_kc = M.sum(1)    # how many MBONs each KC feeds
print("\nWith a 3-synapse cutoff:")
print(f"  KC inputs per MBON:  min {per_mbon.min()}, median {np.median(per_mbon):.0f}, max {per_mbon.max()}")
print(f"  MBON targets per KC: min {per_kc.min()}, median {np.median(per_kc):.0f}, max {per_kc.max()}")
print(f"  KCs with no MBON target: {(per_kc == 0).sum()}")


# ---------------------------------------------------------------- 3. block structure
def kc_class(t):
    if t.startswith("KCg"):
        return "gamma"
    if t.startswith("KCa'b'"):
        return "a'b'"
    if t.startswith("KCab"):
        return "ab"
    return "other"


blocks = pd.DataFrame(M, index=kcs.type.map(kc_class), columns=mbons.type)
blocks = blocks.groupby(level=0).mean().T.groupby(level=0).mean()
print("\nShare of pairs connected, by MBON type (rows) and KC class (columns):")
print(blocks.round(2).to_string())

np.savez(
    "kc_mbon_adjacency.npz",
    W=W,
    kc_ids=kcs.bodyId.values, kc_types=kcs.type.values,
    mbon_ids=mbons.bodyId.values, mbon_types=mbons.type.values,
)
print("\nSaved kc_mbon_adjacency.npz")
