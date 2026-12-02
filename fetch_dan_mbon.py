"""
fetch_dan_mbon.py - Which dopamine signal does each MBON's compartment get?

In the fly, each mushroom body compartment has its own dopamine neurons (DANs):
  PAM cluster  - mostly signal REWARD (e.g. sugar)
  PPL1 cluster - mostly signal PUNISHMENT (e.g. shock, bitter)
Dopamine depresses the KC->MBON synapses in its own compartment only.

This script reads, for each MBON in kc_mbon_adjacency.npz:
  - its instance name, which in the hemibrain contains its compartment(s),
    e.g. "MBON01(y5B'2a)_R"
  - how many synapses it receives from PAM DANs vs PPL1 DANs
    (DANs synapse onto MBON dendrites inside their compartment)
and saves dan_mbon.npz in the SAME MBON order as kc_mbon_adjacency.npz.

Part 2: what drives the 168 KCs with no olfactory input (dropped so far)?
Lists their main input neuron types (leaving out KCs, APL, DPM, DANs, MBONs)
and saves kc_other_input.csv. If those KCs carry a different sense (for
example vision), they give the real wiring something to route.

Nothing is decided here; it only prints what the data say, so we can check the
labels against the literature before building the model on them.

Run (needs kc_mbon_adjacency.npz and pn_kc_adjacency.npz in the same folder):
    python3.13 fetch_dan_mbon.py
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
mbon_ids, mbon_types = kc_mbon["mbon_ids"], kc_mbon["mbon_types"]

# ---------------------------------------------------------------- MBON names
mbons, _ = npx.fetch_neurons(npx.NeuronCriteria(bodyId=list(mbon_ids)), client=client)
instance = dict(zip(mbons.bodyId, mbons.instance))
mbon_instances = np.array([str(instance.get(b, "")) for b in mbon_ids])

# ---------------------------------------------------------------- DAN -> MBON synapses
dan_crit = npx.NeuronCriteria(type="(PAM|PPL1).*", regex=True)
dans, _ = npx.fetch_neurons(dan_crit, client=client)
print(f"DANs: {len(dans)} neurons  "
      f"(PAM {dans.type.str.startswith('PAM').sum()}, PPL1 {dans.type.str.startswith('PPL1').sum()})")

_, conns = npx.fetch_adjacencies(dan_crit, npx.NeuronCriteria(bodyId=list(mbon_ids)), client=client)
conns = conns.groupby(["bodyId_pre", "bodyId_post"], as_index=False)["weight"].sum()
dan_type = dict(zip(dans.bodyId, dans.type))
conns["cluster"] = conns.bodyId_pre.map(dan_type).str.extract(r"^(PAM|PPL1)")[0]
syn = conns.groupby(["bodyId_post", "cluster"]).weight.sum().unstack(fill_value=0)
for c in ["PAM", "PPL1"]:
    if c not in syn:
        syn[c] = 0
pam = np.array([syn.PAM.get(b, 0) for b in mbon_ids], dtype=float)
ppl1 = np.array([syn.PPL1.get(b, 0) for b in mbon_ids], dtype=float)
total = pam + ppl1
pam_share = np.divide(pam, total, out=np.full_like(pam, np.nan), where=total > 0)

# ---------------------------------------------------------------- report
table = pd.DataFrame({"type": mbon_types, "instance": mbon_instances,
                      "PAM_syn": pam.astype(int), "PPL1_syn": ppl1.astype(int),
                      "PAM_share": pam_share.round(2)})
pd.set_option("display.width", 200)
print("\nDopamine input to each MBON (PAM_share 1.0 = only reward DANs, 0.0 = only punishment DANs):")
print(table.to_string(index=False))
clear = (pam_share >= 0.9) | (pam_share <= 0.1)
print(f"\nMBONs with a clear label (>= 90% from one cluster): {clear.sum()} of {len(mbon_ids)}")
print(f"MBONs with no DAN synapses at all: {(total == 0).sum()}")

np.savez("dan_mbon.npz", mbon_ids=mbon_ids, mbon_instances=mbon_instances,
         pam_syn=pam, ppl1_syn=ppl1, pam_share=pam_share)
print("\nSaved dan_mbon.npz")


# ---------------------------------------------------------------- part 2: non-olfactory KCs
pn_kc = np.load("pn_kc_adjacency.npz", allow_pickle=True)
kc_ids, kc_types = kc_mbon["kc_ids"], kc_mbon["kc_types"]
silent = (np.where(pn_kc["G"] >= 3, pn_kc["G"], 0).sum(0) == 0)
silent_ids = [int(b) for b in kc_ids[silent]]
print(f"\nKCs with no olfactory input: {len(silent_ids)}  "
      f"{pd.Series(kc_types[silent]).value_counts().to_dict()}")

up, conns = npx.fetch_adjacencies(None, npx.NeuronCriteria(bodyId=silent_ids), client=client)
conns = conns.groupby(["bodyId_pre", "bodyId_post"], as_index=False)["weight"].sum()
conns["pre_type"] = conns.bodyId_pre.map(dict(zip(up.bodyId, up.type))).fillna("(untyped)")
skip = r"^(KC|APL|DPM|PAM|PPL|MBON)"
conns = conns[~conns.pre_type.str.contains(skip, regex=True)]
conns = conns[conns.weight >= 3]
kc_sub = dict(zip(kc_ids, kc_types))
conns["kc_type"] = conns.bodyId_post.map(kc_sub)
summary = (conns.groupby("pre_type")
           .agg(synapses=("weight", "sum"), kcs_reached=("bodyId_post", "nunique"))
           .sort_values("synapses", ascending=False))
print("\nMain input types to those KCs (>= 3 synapses per pair; KC/APL/DPM/DAN/MBON left out):")
print(summary.head(20).to_string())
conns.to_csv("kc_other_input.csv", index=False)
print("\nSaved kc_other_input.csv")
