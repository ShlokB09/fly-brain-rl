"""
fetch_pn_kc.py - Real odor input to each Kenyon cell.

Pulls every projection neuron (PN) -> KC connection from the hemibrain and
groups PNs by glomerulus (the unit an odor activates). Prints how many
glomeruli each KC listens to and whether the KC classes get different odor
input, then saves pn_kc_adjacency.npz in the SAME KC order as
kc_mbon_adjacency.npz.

Run (needs kc_mbon_adjacency.npz in the same folder):
    python3.13 fetch_pn_kc.py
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

kc_mbon = np.load("kc_mbon_adjacency.npz", allow_pickle=True)
kc_ids, kc_types = kc_mbon["kc_ids"], kc_mbon["kc_types"]
kc_idx = {b: i for i, b in enumerate(kc_ids)}

pn_crit = npx.NeuronCriteria(type=".*PN.*", regex=True)
kc_crit = npx.NeuronCriteria(type="KC.*", regex=True)
pns, _ = npx.fetch_neurons(pn_crit, client=client)
_, conns = npx.fetch_adjacencies(pn_crit, kc_crit, client=client)
conns = conns.groupby(["bodyId_pre", "bodyId_post"], as_index=False)["weight"].sum()

# Uniglomerular PNs are named <glomerulus>_<lineage>PN, e.g. DA1_lPN.
# Multiglomerular PNs start with "M_" and have no single glomerulus, so leave them out.
pn_type = dict(zip(pns.bodyId, pns.type))
conns["pn_type"] = conns.bodyId_pre.map(pn_type)
n_all = conns.weight.sum()
conns = conns[~conns.pn_type.str.startswith("M_")]
conns["glom"] = conns.pn_type.str.split("_").str[0]
print(f"PN neurons: {len(pns)}   uniglomerular share of PN->KC synapses: "
      f"{conns.weight.sum() / n_all:.0%}")

gloms = sorted(conns.glom.unique())
g_idx = {g: i for i, g in enumerate(gloms)}
G = np.zeros((len(gloms), len(kc_ids)))  # G[glomerulus, kc] = synapse count
for g, kc, w in conns.groupby(["glom", "bodyId_post"]).weight.sum().reset_index().itertuples(index=False):
    if kc in kc_idx:
        G[g_idx[g], kc_idx[kc]] += w
print(f"Glomeruli: {len(gloms)}")


def kc_class(t):
    if t.startswith("KCg"):
        return "gamma"
    if t.startswith("KCa'b'"):
        return "a'b'"
    if t.startswith("KCab"):
        return "ab"
    return "other"


cls = np.array([kc_class(t) for t in kc_types])
M = G >= 3
per_kc = M.sum(0)
print("\nGlomeruli per KC (>= 3 synapses), by KC class:")
for c in ["gamma", "a'b'", "ab"]:
    v = per_kc[cls == c]
    print(f"  {c:<6} n={len(v):>4}  median {np.median(v):.0f}  "
          f"no olfactory input: {(v == 0).sum()} ({(v == 0).mean():.0%})")
print("  (subtypes with the most KCs lacking olfactory input:)")
no_input = pd.Series(kc_types[per_kc == 0]).value_counts().head(5)
print("   ", no_input.to_dict())

# Do classes listen to different glomeruli? Compare each class's average input profile.
prof = {c: M[:, cls == c].mean(1) for c in ["gamma", "a'b'", "ab"]}
print("\nSimilarity of glomerulus input between classes (1 = identical, 0 = no overlap):")
names = list(prof)
for i in range(3):
    for j in range(i + 1, 3):
        a, b = prof[names[i]], prof[names[j]]
        print(f"  {names[i]:<6} vs {names[j]:<6} {a @ b / np.linalg.norm(a) / np.linalg.norm(b):.2f}")

np.savez("pn_kc_adjacency.npz", G=G, glomeruli=np.array(gloms), kc_ids=kc_ids)
print("\nSaved pn_kc_adjacency.npz")
