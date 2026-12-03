"""
fetch_flywire.py - Build the Fly_Brain6 input files from the FlyWire connectome,
one set per brain hemisphere, so the hemibrain result can be replicated.

WHAT FLYWIRE IS
  FlyWire (Dorkenwald et al. 2024, Schlegel et al. 2024) is an electron-microscopy
  reconstruction of a WHOLE adult female fly brain (both hemispheres), from a
  different fly than the hemibrain. "Materialization version 783" is the frozen,
  public snapshot of it: every neuron ID and synapse count below is from v783.
  Because the hemibrain is (most of) one hemisphere of one fly, FlyWire gives two
  new, independent hemispheres to test on.

INPUT FILES (download once into flywire/data/, see the command in the README step):
  proofread_connections_783.feather
      Zenodo record 10676866 (CC BY 4.0). One row per (pre neuron, post neuron,
      neuropil) with >= 1 synapse. Columns used: pre_pt_root_id, post_pt_root_id,
      syn_count. No synapse-count threshold applied by FlyWire.
  Supplemental_file1_neuron_annotations.tsv
      github.com/flyconnectome/flywire_annotations. Cell class, cell type,
      hemibrain_type (the matching hemibrain type) and side for every neuron.

HOW HEMIBRAIN TYPES MAP TO FLYWIRE
  KCs   : cell_class == "Kenyon_Cell"; named by hemibrain_type (KCg-m, KCg-d,
          KCab-c, KCab-p, KCa'b'-m, ...) so kc_class() in the old scripts still works.
  MBONs : cell_type MBON01..MBON35 (FlyWire, like our hemibrain query, has no MBON08).
  PNs   : cell_class == "ALPN" and cell_sub_class == "uniglomerular"; glomerulus =
          the part of cell_type before "_" (DA1_lPN -> DA1). Hemibrain used all
          ".*PN.*" types minus "M_*"; FlyWire's ALPN class is the cleaner list, so
          WEDPN types are never in here (--inputs clean removed them anyway). VP
          glomeruli are kept in the file; --inputs clean drops them as before.
  DANs  : cell_type PAM* / PPL1*.
  KCs are taken from ONE side, and MBONs by the side of the mushroom body their
  dendrites are in (most KC input), not their soma side. DANs and the inputs
  (PNs, visual) come from either side, as in the real brain.

OUTPUT (same file names and formats as the hemibrain files, so Fly_Brain5.load_data
can read them unchanged from another folder):
  flywire/left/  and  flywire/right/
      kc_mbon_adjacency.npz  pn_kc_adjacency.npz  dan_mbon.npz  kc_other_input.csv

This step only builds and describes the data. Nothing is tested here.

Run:
    python3.13 fetch_flywire.py
"""
import os
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather
import pyarrow.compute as pc

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "flywire", "data")
CONN = os.path.join(DATA, "proofread_connections_783.feather")
ANN = os.path.join(DATA, "Supplemental_file1_neuron_annotations.tsv")
SKIP = r"^(?:KC|APL|DPM|PAM|PPL|MBON)"   # left out of the non-odor input list, as in fetch_dan_mbon.py


def kc_class(t):
    if t.startswith("KCg"):
        return "gamma"
    if t.startswith("KCa'b'"):
        return "a'b'"
    if t.startswith("KCab"):
        return "ab"
    return "other"


# ---------------------------------------------------------------- annotations
ann = pd.read_csv(ANN, sep="\t", dtype=str, low_memory=False)
ann["root_id"] = ann.root_id.astype(np.int64)
ann["cell_type"] = ann.cell_type.fillna("")
ann["hemibrain_type"] = ann.hemibrain_type.fillna("")
ann["ctype"] = np.where(ann.cell_type != "", ann.cell_type,
                        np.where(ann.hemibrain_type != "", ann.hemibrain_type, "(untyped)"))
ctype = dict(zip(ann.root_id, ann.ctype))

is_kc = ann.cell_class == "Kenyon_Cell"
is_mbon = ann.cell_type.str.match(r"^MBON\d")
is_dan = ann.cell_type.str.match(r"^(PAM|PPL1)")
is_pn = (ann.cell_class == "ALPN") & (ann.cell_sub_class == "uniglomerular")
pn_glom = dict(zip(ann.root_id[is_pn], ann.cell_type[is_pn].str.split("_").str[0]))

# ---------------------------------------------------------------- connections
# Read only rows whose POST neuron is a KC, MBON (any side): that is everything we need.
targets = ann.root_id[is_kc | is_mbon].values
tab = feather.read_table(CONN, columns=["pre_pt_root_id", "post_pt_root_id", "neuropil", "syn_count"])
tab = tab.filter(pc.is_in(tab["post_pt_root_id"], value_set=pa.array(targets)))
raw = tab.to_pandas().rename(columns={"pre_pt_root_id": "pre", "post_pt_root_id": "post",
                                      "syn_count": "weight"})
conns = raw.groupby(["pre", "post"], as_index=False)["weight"].sum()  # add up neuropils
# DAN -> MBON synapses inside the mushroom-body lobes/peduncle only (MB_ML, MB_VL, MB_PED, MB_CA).
# That is where a compartment's dopamine acts on the KC->MBON synapses. The hemibrain
# script counted DAN synapses anywhere on the MBON (dendrite or axon); both are printed.
raw_mb = raw[raw.neuropil.astype(str).str.startswith("MB_")]
print(f"Connections onto KCs/MBONs (all neuropils summed): {len(conns):,} pairs, "
      f"{conns.weight.sum():,} synapses")


def matrix(pre_ids, post_ids, c):
    """W[pre, post] = synapse count"""
    pi = {b: i for i, b in enumerate(pre_ids)}
    qi = {b: i for i, b in enumerate(post_ids)}
    c = c[c.pre.isin(pi) & c.post.isin(qi)]
    W = np.zeros((len(pre_ids), len(post_ids)))
    W[c.pre.map(pi).values, c.post.map(qi).values] = c.weight.values
    return W


# Which mushroom body is each MBON's dendrite in? Some MBONs (MBON03, 04, 05, 06, 25, 34)
# have their cell body on the OPPOSITE side from their dendrites, so soma side is the wrong
# grouping (the hemibrain shows the same thing: e.g. MBON05(y4>y1y2)_L gets all its KC input
# from the right mushroom body). Assign each MBON to the side whose KCs give it the most synapses.
kc_side = dict(zip(ann.root_id[is_kc], ann.side[is_kc]))
mb_all = ann[is_mbon]
kcm = conns[conns.pre.isin(kc_side) & conns.post.isin(set(mb_all.root_id))].copy()
kcm["s"] = kcm.pre.map(kc_side)
dom = kcm.groupby(["post", "s"]).weight.sum().unstack(fill_value=0).idxmax(axis=1)
mb_side = mb_all.root_id.map(dom).fillna(mb_all.side)
moved = mb_all[mb_side.values != mb_all.side.values]
print("MBONs whose dendrites are in the opposite mushroom body from their soma:",
      sorted(moved.cell_type.tolist()))

for side in ["left", "right"]:
    out = os.path.join(HERE, "flywire", side)
    os.makedirs(out, exist_ok=True)
    print(f"\n================ {side.upper()} hemisphere ================")

    kcs = ann[is_kc & (ann.side == side)].copy()
    kcs["type"] = np.where(kcs.hemibrain_type != "", kcs.hemibrain_type, kcs.cell_type)
    kcs = kcs.sort_values(["type", "root_id"])
    mbons = mb_all[(mb_side == side).values].sort_values(["cell_type", "root_id"])
    kc_ids, kc_types = kcs.root_id.values, kcs.type.values
    mbon_ids, mbon_types = mbons.root_id.values, mbons.cell_type.values
    mbon_inst = np.array([f"{t}_{side[0].upper()}" for t in mbon_types])
    print(f"Kenyon cells: {len(kc_ids)}   MBONs: {len(mbon_ids)} neurons, "
          f"{len(set(mbon_types))} types")
    print("  KC subtypes:", pd.Series(kc_types).value_counts().to_dict())

    # ------------------------------------------------ 1. KC -> MBON
    W = matrix(kc_ids, mbon_ids, conns)
    print("\nKC->MBON density (hemibrain: 17.8% at >= 3 synapses):")
    for t in [1, 3, 5, 10]:
        print(f"  >= {t:>2} synapses: {(W >= t).mean():.1%}")
    M = W >= 3
    print(f"  KC inputs per MBON (>=3): median {np.median(M.sum(0)):.0f}, "
          f"min {M.sum(0).min()}, max {M.sum(0).max()}")
    print(f"  MBON targets per KC (>=3): median {np.median(M.sum(1)):.0f}; "
          f"KCs with none: {(M.sum(1) == 0).sum()}")
    blocks = pd.DataFrame(M, index=[kc_class(t) for t in kc_types], columns=mbon_types)
    blocks = blocks.groupby(level=0).mean().T.groupby(level=0).mean()
    print("Share of pairs connected, by MBON type and KC class:")
    print(blocks.round(2).to_string())
    np.savez(os.path.join(out, "kc_mbon_adjacency.npz"), W=W,
             kc_ids=kc_ids, kc_types=kc_types, mbon_ids=mbon_ids, mbon_types=mbon_types)

    # ------------------------------------------------ 2. PN -> KC, by glomerulus
    pc_ = conns[conns.pre.isin(pn_glom) & conns.post.isin(set(kc_ids))].copy()
    pc_["glom"] = pc_.pre.map(pn_glom)
    gloms = sorted(pc_.glom.unique())
    gi = {g: i for i, g in enumerate(gloms)}
    ki = {b: i for i, b in enumerate(kc_ids)}
    G = np.zeros((len(gloms), len(kc_ids)))
    for g, kc, w in pc_.groupby(["glom", "post"]).weight.sum().reset_index().itertuples(index=False):
        G[gi[g], ki[kc]] += w
    per_kc = (G >= 3).sum(0)
    print(f"\nGlomeruli: {len(gloms)}  (hemibrain: 66, incl. VP)  "
          f"median glomeruli per KC (>=3): {np.median(per_kc[per_kc > 0]):.0f}")
    silent = per_kc == 0
    print(f"KCs with no olfactory input: {silent.sum()} (hemibrain: 168)  "
          f"{pd.Series(kc_types[silent]).value_counts().to_dict()}")
    np.savez(os.path.join(out, "pn_kc_adjacency.npz"), G=G, glomeruli=np.array(gloms), kc_ids=kc_ids)

    # ------------------------------------------------ 3. DAN -> MBON (which dopamine each MBON gets)
    # all DANs (either side): a few DANs innervate both mushroom bodies
    dan_ids = set(ann.root_id[is_dan])
    dans = ann[is_dan & (ann.side == side)]

    def pam_ppl1(c):
        dc = c[c.pre.isin(dan_ids) & c.post.isin(set(mbon_ids))].copy()
        dc["cluster"] = dc.pre.map(ctype).str.extract(r"^(PAM|PPL1)")[0]
        syn = dc.groupby(["post", "cluster"]).weight.sum().unstack(fill_value=0)
        pam = np.array([syn["PAM"].get(b, 0) if "PAM" in syn else 0 for b in mbon_ids], float)
        ppl1 = np.array([syn["PPL1"].get(b, 0) if "PPL1" in syn else 0 for b in mbon_ids], float)
        tot = pam + ppl1
        return pam, ppl1, np.divide(pam, tot, out=np.full_like(pam, np.nan), where=tot > 0)

    pam, ppl1, share = pam_ppl1(conns)          # anywhere on the MBON (hemibrain method)
    pam_mb, ppl1_mb, share_mb = pam_ppl1(raw_mb)  # inside the mushroom body only
    print(f"\nDANs on this side: {len(dans)}  (PAM {dans.cell_type.str.startswith('PAM').sum()}, "
          f"PPL1 {dans.cell_type.str.startswith('PPL1').sum()})")
    tbl = pd.DataFrame({"type": mbon_types, "root_id": mbon_ids,
                        "PAM": pam.astype(int), "PPL1": ppl1.astype(int), "share_all": share,
                        "PAM_MB": pam_mb.astype(int), "PPL1_MB": ppl1_mb.astype(int),
                        "share_MB": share_mb})
    pd.set_option("display.width", 200)
    print("Dopamine input per MBON NEURON (share = PAM / (PAM + PPL1); >= 0.5 -> labeled reward).")
    print("  share_all: DAN synapses anywhere (as hemibrain).  share_MB: inside the mushroom body only.")
    print(tbl.round(2).to_string(index=False))
    for t in ["MBON33", "MBON11"]:
        r = tbl[tbl.type == t]
        print(f"  >> {t}: share_all {r.share_all.round(2).tolist()}  share_MB {r.share_MB.round(2).tolist()}"
              f"   (hemibrain: {'0.42' if t == 'MBON33' else '0.75'})")
    np.savez(os.path.join(out, "dan_mbon.npz"), mbon_ids=mbon_ids, mbon_instances=mbon_inst,
             pam_syn=pam, ppl1_syn=ppl1, pam_share=share,
             pam_syn_mb=pam_mb, ppl1_syn_mb=ppl1_mb, pam_share_mb=share_mb)

    # ------------------------------------------------ 4. inputs to the non-odor KCs
    oc = conns[conns.post.isin(set(kc_ids[silent]))].copy()
    oc["pre_type"] = oc.pre.map(ctype).fillna("(untyped)")
    oc = oc[~oc.pre_type.str.contains(SKIP, regex=True)]
    oc = oc[oc.weight >= 3]
    oc["kc_type"] = oc.post.map(dict(zip(kc_ids, kc_types)))
    oc = oc.rename(columns={"pre": "bodyId_pre", "post": "bodyId_post"})
    summ = (oc.groupby("pre_type").agg(synapses=("weight", "sum"), kcs_reached=("bodyId_post", "nunique"))
            .sort_values("synapses", ascending=False))
    print(f"\nMain inputs to the non-odor KCs (hemibrain top types: aMe12, PLP095, aMe20/26, LT, MC62):")
    print(summ.head(15).to_string())
    oc[["bodyId_pre", "bodyId_post", "weight", "pre_type", "kc_type"]].to_csv(
        os.path.join(out, "kc_other_input.csv"), index=False)
    print(f"Saved 4 files to flywire/{side}/")
