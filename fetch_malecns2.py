"""
fetch_malecns2.py - Step 2 on the male CNS: the other three input files Fly_Brain6
needs, per hemisphere, in the same format as the hemibrain files.

Needs malecns/left/ and malecns/right/kc_mbon_adjacency.npz from fetch_malecns.py
(this script keeps the same KC and MBON order).

Per side it writes:
  pn_kc_adjacency.npz  odor input: uniglomerular PNs grouped by glomerulus (same rule
                       as fetch_pn_kc.py: types matching ".*PN.*", "M_*" multiglomerular
                       PNs left out; --inputs clean later drops VP and WEDPN as before)
  dan_mbon.npz         PAM vs PPL1 synapses onto each MBON, two ways:
                         pam_share     DAN synapses anywhere on the MBON (hemibrain method)
                         pam_share_mb  only synapses inside mushroom-body ROIs
                       (the planned graded labels use pam_share_mb)
  kc_other_input.csv   inputs to the KCs with no olfactory input (the visual channel),
                       leaving out KC/APL/DPM/DAN/MBON, as in fetch_dan_mbon.py

Descriptive only, no test.
Run:  python3.13 fetch_malecns2.py | tee malecns_fetch2_log.txt
"""
import os
import re
import numpy as np
import pandas as pd
import neuprint as npx

HERE = os.path.dirname(os.path.abspath(__file__))
client = npx.Client("neuprint.janelia.org", dataset="male-cns:v1.0",
                    token=os.environ["NEUPRINT_APPLICATION_CREDENTIALS"])
pd.set_option("display.width", 200)

# Mushroom-body ROIs: anything named MB..., plus the calyx, peduncle and lobe ROIs
# (hemibrain-style names CA(R), PED(R), aL(R), a'L(R), bL(R), b'L(R), gL(R)).
MB_ROI = re.compile(r"(?:MB|^CA\(|^PED\(|^a'?L\(|^b'?L\(|^gL\()")
SKIP = r"^(?:KC|APL|DPM|PAM|PPL|MBON)"


def adj(pre, post):
    """Per-ROI connection table (one row per pre, post, roi)."""
    _, c = npx.fetch_adjacencies(pre, post, client=client)
    return c


for side in ["left", "right"]:
    out = os.path.join(HERE, "malecns", side)
    d = np.load(os.path.join(out, "kc_mbon_adjacency.npz"), allow_pickle=True)
    kc_ids, kc_types = d["kc_ids"], d["kc_types"].astype(str)
    mbon_ids, mbon_types = d["mbon_ids"], d["mbon_types"].astype(str)
    kc_crit = npx.NeuronCriteria(bodyId=[int(b) for b in kc_ids])
    mb_crit = npx.NeuronCriteria(bodyId=[int(b) for b in mbon_ids])
    print(f"\n================ {side.upper()}: {len(kc_ids)} KCs, {len(mbon_ids)} MBONs ================")

    # ------------------------------------------------ 1. PN -> KC by glomerulus
    pn_crit = npx.NeuronCriteria(type=".*PN.*", regex=True)
    pns, _ = npx.fetch_neurons(pn_crit, client=client)
    c = adj(pn_crit, kc_crit).groupby(["bodyId_pre", "bodyId_post"], as_index=False)["weight"].sum()
    c["pn_type"] = c.bodyId_pre.map(dict(zip(pns.bodyId, pns.type))).astype(str)
    n_all = c.weight.sum()
    c = c[~c.pn_type.str.startswith("M_")]
    c["glom"] = c.pn_type.str.split("_").str[0]
    print(f"PN->KC: uniglomerular share of synapses {c.weight.sum() / n_all:.0%} (hemibrain 99%)")
    gloms = sorted(c.glom.unique())
    gi = {g: i for i, g in enumerate(gloms)}
    ki = {b: i for i, b in enumerate(kc_ids)}
    G = np.zeros((len(gloms), len(kc_ids)))
    for g, kc, w in c.groupby(["glom", "bodyId_post"]).weight.sum().reset_index().itertuples(index=False):
        G[gi[g], ki[kc]] += w
    per_kc = (G >= 3).sum(0)
    silent = per_kc == 0
    print(f"Glomeruli: {len(gloms)} (hemibrain 66)   median glomeruli per KC: "
          f"{np.median(per_kc[~silent]):.0f} (hemibrain 5-7)")
    print(f"KCs with no olfactory input: {silent.sum()} (hemibrain 168)  "
          f"{pd.Series(kc_types[silent]).value_counts().to_dict()}")
    np.savez(os.path.join(out, "pn_kc_adjacency.npz"), G=G, glomeruli=np.array(gloms), kc_ids=kc_ids)

    # ------------------------------------------------ 2. DAN -> MBON
    dan_crit = npx.NeuronCriteria(type="(PAM|PPL1).*", regex=True)
    dans, _ = npx.fetch_neurons(dan_crit, client=client)
    c = adj(dan_crit, mb_crit)
    c["cluster"] = c.bodyId_pre.map(dict(zip(dans.bodyId, dans.type))).str.extract(r"^(PAM|PPL1)")[0]
    roi_tot = c.groupby("roi").weight.sum().sort_values(ascending=False)
    in_mb = roi_tot.index.to_series().str.contains(MB_ROI)
    print("DAN->MBON synapses by ROI (* = counted as mushroom body):")
    print("  " + ", ".join(f"{r}{'*' if m else ''} {int(w)}" for r, w, m in
                           zip(roi_tot.index[:15], roi_tot.values[:15], in_mb.values[:15])))

    def shares(cc):
        s = cc.groupby(["bodyId_post", "cluster"]).weight.sum().unstack(fill_value=0)
        pam = np.array([s["PAM"].get(b, 0) if "PAM" in s else 0 for b in mbon_ids], float)
        ppl = np.array([s["PPL1"].get(b, 0) if "PPL1" in s else 0 for b in mbon_ids], float)
        t = pam + ppl
        return pam, ppl, np.divide(pam, t, out=np.full_like(pam, np.nan), where=t > 0)

    pam, ppl, share = shares(c)
    pam_mb, ppl_mb, share_mb = shares(c[c.roi.astype(str).str.contains(MB_ROI)])
    tbl = pd.DataFrame({"type": mbon_types, "bodyId": mbon_ids, "PAM": pam.astype(int),
                        "PPL1": ppl.astype(int), "share_all": share.round(2),
                        "PAM_MB": pam_mb.astype(int), "PPL1_MB": ppl_mb.astype(int),
                        "share_MB": share_mb.round(2)})
    print(tbl.to_string(index=False))
    for t, hb in [("MBON33", "0.42"), ("MBON11", "0.75 (_L fragment)")]:
        r = tbl[tbl.type == t]
        print(f"  >> {t}: share_all {r.share_all.tolist()}  share_MB {r.share_MB.tolist()}"
              f"   (hemibrain {hb}; FlyWire MB-only 0.30/0.27 for MBON33, 0.04/0.07 for MBON11)")
    inst = np.array([f"{t}_{side[0].upper()}" for t in mbon_types])
    np.savez(os.path.join(out, "dan_mbon.npz"), mbon_ids=mbon_ids, mbon_instances=inst,
             pam_syn=pam, ppl1_syn=ppl, pam_share=share,
             pam_syn_mb=pam_mb, ppl1_syn_mb=ppl_mb, pam_share_mb=share_mb)

    # ------------------------------------------------ 3. inputs to the non-odor KCs
    silent_ids = [int(b) for b in kc_ids[silent]]
    up, c = npx.fetch_adjacencies(None, npx.NeuronCriteria(bodyId=silent_ids), client=client)
    c = c.groupby(["bodyId_pre", "bodyId_post"], as_index=False)["weight"].sum()
    c["pre_type"] = c.bodyId_pre.map(dict(zip(up.bodyId, up.type))).fillna("(untyped)").astype(str)
    c = c[~c.pre_type.str.contains(SKIP, regex=True)]
    c = c[c.weight >= 3]
    c["kc_type"] = c.bodyId_post.map(dict(zip(kc_ids, kc_types)))
    summ = (c.groupby("pre_type").agg(synapses=("weight", "sum"), kcs_reached=("bodyId_post", "nunique"))
            .sort_values("synapses", ascending=False))
    print(f"Non-odor KCs reached by any input: {c.bodyId_post.nunique()} of {len(silent_ids)}")
    print("Main inputs (hemibrain top: aMe12, PLP095, aMe20/26, LT types, MC62):")
    print(summ.head(12).to_string())
    c.to_csv(os.path.join(out, "kc_other_input.csv"), index=False)
    print(f"Saved 3 files to malecns/{side}/")
