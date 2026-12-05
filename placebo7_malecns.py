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

Hemibrain placebo at the ORIGINAL binary labels (stated 2026-12-04, after 4.25 and
before any run with --labels binary):
  The largest effects in the project (4.12-4.16: punished non-odor cues about +0.14
  to +0.17, connectome HIGHER) used binary labels (PAM share >= 0.5 = reward, so
  MBON33 counts as punishment) at eta 0.1, rho 0.01, clean inputs (4.15 setup).
  They were never placebo-tested.
    python3.13 placebo7_malecns.py --dataset hemibrain --labels binary --eta 0.1 --rho 0.01 --seed_start 6300
  Same 100 placebo wirings (seeds 900000-900099), 20 task seeds (6300-6319).
  PRIMARY: empirical two-sided p on auc_nonodor_bad < 0.05, connectome HIGHER.
    Pass: under these labels the real hemibrain wiring has an aversive advantage
    beyond random wiring (the label itself remains contested, 4.19-4.21).
    Fail: even the project's largest effect is within what a random fixed wiring shows.
  SECONDARY: auc_nonodor_good, connectome LOWER. Committed either way.

Male CNS LEFT, more seeds, own-score statistic (stated 2026-12-04, after 4.26 and
before any run with --stat own):
  Why: 4.24 gave the left hemisphere p = 0.21 on 20 seeds. Section 4.26 found that the
  "wiring minus fresh shuffle" statistic adds noise, because every placebo wiring is
  compared with fresh shuffles of ITSELF. Re-ranked by each wiring's own score
  (exploratory), the left hemisphere was at p = 0.050. This repeats the left
  hemisphere with the better statistic and 3 times the seeds, on fresh seeds.
    python3.13 placebo7_malecns.py --side left --stat own --n_seeds 60 --seed_start 6400
  Same 100 placebo wirings (seeds 900000-900099), 4.22 settings (graded MB-only
  labels, eta 0.003, rho 0.1, clean inputs), task seeds 6400-6459. No fresh shuffles
  are run: every wiring sees exactly the same 60 tasks.
  Statistic: each wiring's mean auc_nonodor_bad over the 60 seeds.
  PRIMARY: empirical two-sided p = (1 + number of placebo wirings at least as far
    from the placebo median as the connectome) / 101, p < 0.05, connectome BELOW
    the median.
    Pass: the left hemisphere's punished-cue deficit is beyond random wiring, so the
    male CNS shows it in both hemispheres.
    Fail: only the male CNS right hemisphere (1 of 4 hemisphere tests) is beyond
    random wiring.
  SECONDARY: the same on auc_nonodor_good, connectome ABOVE the median.
  Reported, no test: auc_nonodor; the placebo spread; and, for comparison, the
    real wiring's rank among the placebos. Committed either way.

Cell-type-preserving placebo, male CNS (stated 2026-12-04, after 4.27 and before
any run with --placebo celltype):
  Why: 4.24 and 4.27 show the male CNS wiring is worse on punished visual cues than
  random wirings that keep only each neuron's number of connections. That random
  wiring destroys the known cell-type pattern (visual KCs, mostly KCg-d and KCab-p,
  send most of their output to MBON27/19/33/35; Li 2020, Rubin & Aso 2024). This
  asks whether the effect needs anything BEYOND that pattern.
  Placebo wirings: the same degree-preserving swaps, but only between two
  connections whose KCs belong to the same group, group = KC type x channel
  (visual or not). Every KC keeps its number of connections, and every group keeps
  exactly how many connections it sends to each MBON; only which cell in the group
  connects to which MBON is randomized. Single-cell types cannot swap and stay as
  they are. Placebo seeds 910000-910099.
    python3.13 placebo7_malecns.py --side left  --stat own --placebo celltype --n_seeds 60 --seed_start 6500
    python3.13 placebo7_malecns.py --side right --stat own --placebo celltype --n_seeds 60 --seed_start 6600
  Statistic and test as in 4.27 (own mean score, two-sided p around the placebo
  median, 101 wirings).
  PRIMARY, for EACH hemisphere: auc_nonodor_bad, p < 0.05.
    Fail in both (expected by Claude): the punished-cue deficit is explained by the
    cell-type pattern; the claim is "known anatomy, shown to change learning in this
    model", not cell-level wiring.
    Pass in either: there is structure below the type level that matters.
  Reported, no test: auc_nonodor_good, auc_nonodor; the share of real connections
    each placebo wiring keeps. Committed either way.

FlyWire, a third fly (stated 2026-12-05, after 4.28 and before any model run on
FlyWire data):
  Why: the male CNS shows a type-level punished-cue deficit beyond random wiring
  (4.24, 4.27, 4.28); the hemibrain does not (4.25, 4.26). FlyWire (female, like the
  hemibrain) asks which way a third fly goes.
  Threshold: FlyWire has fewer KC->MBON synapses per KC (45-49 vs hemibrain 165).
  At the usual >= 3 synapses the model drops MBON19 and MBON33 on both sides (under
  10 odor-KC inputs), the neurons the effect runs through. Rule, fixed before any
  model run: use the threshold whose KC->MBON density is closest to the hemibrain's
  17.8%. That is >= 2 synapses (left 18.2%, right 16.9%; >= 1 gives 24.1/22.7%,
  >= 3 gives 14.1/13.0%). Applied to every connection type (PN->KC, visual->KC too).
  Labels: graded, each side's own mushroom-body-only PAM shares (as the male CNS).
  All other settings as 4.27 (eta 0.003, rho 0.1, clean inputs, own-score statistic).
    python3.13 placebo7_malecns.py --dataset flywire --side left  --min_syn 2 --stat own --n_seeds 60 --seed_start 6700
    python3.13 placebo7_malecns.py --dataset flywire --side right --min_syn 2 --stat own --n_seeds 60 --seed_start 6800
  PRIMARY, for EACH hemisphere: auc_nonodor_bad vs 100 degree-preserving random
    wirings, connectome below the placebo median, two-sided p < 0.05.
    Pass in both: the deficit is beyond random wiring in a third fly (and a female
    one), so the hemibrain is the odd one out.
    Fail in both: FlyWire behaves like the hemibrain. Claude's prediction: fail,
    because FlyWire's MBON33 PAM share (0.30 / 0.27) is close to the corrected
    hemibrain value (0.285) and below the male CNS (0.39 / 0.34), which points to
    the labels, not the sex of the fly, as what separates the datasets.
    One of each: mixed, not replicated.
  SECONDARY (run only if a hemisphere passes the primary): cell-type placebo on
    that hemisphere, seeds 6900-6959 (left) / 7000-7059 (right), --placebo celltype.
  Caveats stated in advance: a lower threshold than the other datasets; FlyWire
  still undercounts MBON01/02; results here are weaker evidence than the male CNS.
  Committed either way.

Label swap: male CNS wiring with FlyWire's MBON33 dopamine share (stated 2026-12-05,
after 4.29 and before any run with --mbon33_share):
  Why: the punished-cue deficit beats random wiring in both male CNS hemispheres
  (4.24, 4.27) but in neither female connectome (hemibrain 4.25-4.26, FlyWire 4.29).
  The male CNS also gives MBON33 a higher share of reward (PAM) dopamine inside the
  mushroom body (0.39 left, 0.34 right) than FlyWire (0.30, 0.27) or the corrected
  hemibrain (0.285). So "male wiring" and "male labels" are confounded. This keeps
  the male CNS wiring and every other label, and sets only MBON33's share to
  FlyWire's value for the same side.
    python3.13 placebo7_malecns.py --side left  --mbon33_share 0.30 --stat own --n_seeds 60 --seed_start 7100
    python3.13 placebo7_malecns.py --side right --mbon33_share 0.27 --stat own --n_seeds 60 --seed_start 7200
  Same 100 degree-preserving random wirings (900000-900099), each with the same
  swapped label; 4.27 settings and statistic.
  PRIMARY, for EACH hemisphere: auc_nonodor_bad, connectome below the placebo
    median, two-sided p < 0.05.
    Survives in both: the male wiring itself carries the effect; the MBON33 label
      difference does not explain why the female connectomes fail.
    Fails in both: the effect depended on the male CNS's higher MBON33 share.
    One of each: mixed.
  Shlok's prediction, posted 2026-12-05 04:44 UTC before this test was written:
    survives, "since there must be a difference between male MBON33 neurons compared
    to females". Claude's: fails in the left (already borderline at p = 0.030),
    survives in the right (p = 0.010, with the largest effect) -> mixed.
  Committed either way.

Does the missing MBON02 explain the right hemisphere? (stated 2026-12-05, after 4.30
and before any run with --drop_mbon):
  Why: the male CNS right hemisphere is the one robust case (p = 0.010 in 4.24 and
  4.30, under either MBON33 label). It is also the only hemisphere with no MBON02:
  both MBON02 neurons (reward compartment beta2 beta'2a, PAM share 1.0) draw on the
  left mushroom body (4.22). Test: remove both MBON02 neurons from the LEFT
  hemisphere, so it matches the right, and repeat the 4.27 test (left's own labels).
    python3.13 placebo7_malecns.py --side left --drop_mbon MBON02 --stat own --n_seeds 60 --seed_start 7300
  The 100 random wirings are drawn from the left wiring without MBON02 (same
  placebo seeds). 60 fresh seeds, 4.27 settings and statistic.
  PRIMARY: auc_nonodor_bad, real connectome below the placebo median, two-sided
    p < 0.05, AND its distance below the median at least 0.15 (about the right
    hemisphere's 0.18-0.26; with MBON02 the left's was 0.099 in 4.27).
    Both: MBON02's absence can explain why the right hemisphere stands out.
    p < 0.05 but distance < 0.15: MBON02 is not the main reason.
    p >= 0.05: removing MBON02 does not strengthen the left's deficit.
  Reported, no test: the distance itself, rewarded cues, all non-odor cues.
  Committed either way.

Does MBON27 carry the male CNS deficit? (stated 2026-12-05, after the exploratory
lesion search of REPORT 4.32 and before any run of these commands):
  The search (lesion7_malecns.py, right, 10 random wirings x 20 seeds 7400-7419)
  removed one MBON type at a time. Removing MBON27 (reward compartment alpha'3,
  PAM share 1.0, ~73% of its KC input from visual KCs) closed 88% of the gap
  between the real wiring and the random median (0.238 -> 0.028); no other type
  closed more than 26%. Because that came from a search over 35 types, it is
  confirmed here on fresh seeds with 100 random wirings.
  Hypothesis (Claude's, not tested directly): MBON27 is a hub where most visual KCs
  converge. Rewarded visual cues depress those synapses; because visual cues share
  KCs, that also raises approach to the punished visual cues. Random wirings spread
  visual KCs over more MBONs, so less of this spills over.
    python3.13 placebo7_malecns.py --side right --drop_mbon MBON27 --stat own --n_seeds 60 --seed_start 7500
    python3.13 placebo7_malecns.py --side left  --drop_mbon MBON27 --stat own --n_seeds 60 --seed_start 7600
  PRIMARY (right): with MBON27 removed, the real wiring is NOT beyond the random
    range on auc_nonodor_bad (two-sided p >= 0.05) AND sits less than 0.10 below
    the random median (intact right: 0.18-0.26 below).
    Both: confirmed, MBON27 carries most of the right hemisphere's deficit.
    Otherwise: the search result does not replicate on fresh seeds.
  SECONDARY (left, same rule; intact left was 0.099 below the median in 4.27).
  Reported, no test: rewarded cues (the reward-side advantage is expected to
    shrink too), all non-odor cues. Committed either way.

Causal test: does MBON27's share of visual input decide the deficit? (stated
2026-12-05, after the descriptive comparison of REPORT 4.34 and before any run
with --mbon27_min_syn):
  4.34 found that, in the model's wiring, MBON27 (gamma5d) is 73-78% visual in the
  male CNS (deficit present) but 54-59% visual in the hemibrain and FlyWire (no
  deficit). Manipulation: a separate synapse threshold for MBON27's KC inputs only;
  every other connection keeps the dataset's usual threshold.
    Hemibrain, MBON27 at >= 5 synapses: 84 visual / 31 odor KCs (73%, male-like).
    Male CNS right, MBON27 at >= 2 synapses: 94 visual / 71 odor KCs (57%, hemibrain-like).
  Random wirings are degree-preserving shuffles of the modified wiring (same seeds).
  4.27 statistic, 60 fresh seeds each; hemibrain with its 4.21 B labels.
    python3.13 placebo7_malecns.py --dataset hemibrain --mbon27_min_syn 5 --stat own --n_seeds 60 --seed_start 7700
    python3.13 placebo7_malecns.py --side right       --mbon27_min_syn 2 --stat own --n_seeds 60 --seed_start 7800
  PRIMARY A (hemibrain, deficit should APPEAR): auc_nonodor_bad below the random
    median, two-sided p < 0.05.
  PRIMARY B (male right, deficit should DISAPPEAR): p >= 0.05 AND less than 0.10
    below the median (intact: 0.18-0.26 below).
  Both: MBON27's visual share is causal for the deficit in this model.
  B only: making MBON27 less visual removes it, but more visual is not enough on
    the hemibrain's other wiring/labels.  A only or neither: the share is not the cause.
  Claude's prediction: B passes, A fails (the hemibrain's gap grows but stays within
  the random range, because its other labels, e.g. MBON33 0.285, also weaken it, 4.30).
  Committed either way.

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
DEFAULT_ETA, DEFAULT_RHO = 0.003, 0.1         # REPORT 4.22 settings

def make_data_dir(side, base="malecns", mbon33_share=None, drop_mbon=None):
    """Copy of the male CNS (or FlyWire) files with pam_share = mushroom-body-only share (as in tune7_malecns.py)."""
    import shutil
    src = os.path.join(HERE, base, side)
    dst = os.path.join(HERE, base, f"{side}_pammb" + ("" if mbon33_share is None else f"_mbon33_{mbon33_share}")
                       + ("" if drop_mbon is None else f"_no{drop_mbon}"))
    os.makedirs(dst, exist_ok=True)
    for f in ["kc_mbon_adjacency.npz", "pn_kc_adjacency.npz", "kc_other_input.csv"]:
        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    v = dict(np.load(os.path.join(src, "dan_mbon.npz"), allow_pickle=True))
    share = v["pam_share_mb"].astype(float).copy()
    gap = np.isnan(share)
    share[gap] = v["pam_share"][gap]
    if mbon33_share is not None:
        hit = np.array([str(n).startswith("MBON33") for n in v["mbon_instances"]])
        assert hit.sum() == 1, "expected one MBON33 per side"
        print(f"MBON33 PAM share {share[hit][0]:.2f} -> {mbon33_share:.2f}")
        share[hit] = mbon33_share
    v["pam_share"] = share
    if drop_mbon is not None:                       # remove every neuron of one MBON type
        keep = np.array([str(n).rsplit("_", 1)[0] != drop_mbon for n in v["mbon_instances"]])  # exact type
        print(f"Removed {(~keep).sum()} {drop_mbon} neuron(s)")
        assert (~keep).sum() >= 1
        v = {k: (a[keep] if a.shape[:1] == keep.shape else a) for k, a in v.items()}
        d = dict(np.load(os.path.join(src, "kc_mbon_adjacency.npz"), allow_pickle=True))
        d["W"], d["mbon_ids"], d["mbon_types"] = d["W"][:, keep], d["mbon_ids"][keep], d["mbon_types"][keep]
        np.savez(os.path.join(dst, "kc_mbon_adjacency.npz"), **d)
    np.savez(os.path.join(dst, "dan_mbon.npz"), **v)
    return dst


if __name__ == "__main__":
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--dataset", choices=["malecns", "hemibrain", "flywire"], default="malecns")
    pre.add_argument("--min_syn", type=int, default=3)
    pre.add_argument("--mbon33_share", type=float, default=None)
    pre.add_argument("--drop_mbon", default=None)
    pre.add_argument("--mbon27_min_syn", type=int, default=None)
    pre.add_argument("--side", choices=["left", "right"])
    pre.add_argument("--labels", choices=["graded", "binary"], default="graded")
    pre.add_argument("--eta", type=float, default=DEFAULT_ETA)
    pre.add_argument("--rho", type=float, default=DEFAULT_RHO)
    pre.add_argument("--placebo", choices=["degree", "celltype"], default="degree")
    a0 = pre.parse_known_args()[0]
    os.environ["FLY7_PLACEBO"] = a0.placebo
    os.environ["FLY7_MIN_SYN"] = str(a0.min_syn)
    os.environ["FLY7_MBON27_MINSYN"] = "" if a0.mbon27_min_syn is None else str(a0.mbon27_min_syn)
    os.environ["FLY7_GRADED"] = "1" if a0.labels == "graded" else "0"
    os.environ["FLY7_ETA"], os.environ["FLY7_RHO"] = str(a0.eta), str(a0.rho)
    if a0.dataset == "hemibrain":
        os.environ["FLY7_DATA_DIR"] = HERE                       # the hemibrain files in this folder
        os.environ["FLY7_PAM_OVERRIDE"] = ("MBON11=0.06 MBON33=0.285"  # REPORT 4.21 B
                                           if a0.labels == "graded" else "")  # binary: labels as in 4.12-4.16
    else:
        assert a0.side, "--side is required for the male CNS and FlyWire"
        os.environ["FLY7_DATA_DIR"] = make_data_dir(a0.side, a0.dataset, a0.mbon33_share, a0.drop_mbon)
        os.environ["FLY7_PAM_OVERRIDE"] = ""

import Fly_Brain5 as fb5   # noqa: E402
fb5.HERE = os.environ["FLY7_DATA_DIR"]
if os.environ.get("FLY7_MBON27_MINSYN"):                       # separate threshold for MBON27's KC inputs only
    _orig_load = fb5.load_data

    def _load_mbon27(*a, **k):
        D = _orig_load(*a, **k)
        d = np.load(os.path.join(fb5.HERE, "kc_mbon_adjacency.npz"), allow_pickle=True)
        v = np.load(os.path.join(fb5.HERE, "dan_mbon.npz"), allow_pickle=True)
        names = [str(x) for x in v["mbon_instances"]]
        hit = 0
        for col, nm in enumerate(D["mbon_names"]):
            if str(nm).startswith("MBON27"):
                j = names.index(str(nm))
                D["M"][:, col] = (d["W"][:, j] >= int(os.environ["FLY7_MBON27_MINSYN"])).astype(D["M"].dtype)
                hit += 1
        assert hit >= 1, "no MBON27 in the model"
        return D
    fb5.load_data = _load_mbon27
if os.environ.get("FLY7_MIN_SYN", "3") != "3":                 # synapse threshold for every connection type
    import functools
    fb5.load_data = functools.partial(fb5.load_data, min_synapses=int(os.environ["FLY7_MIN_SYN"]))
import Fly_Brain4 as fb    # noqa: E402
import Fly_Brain6 as f6    # noqa: E402

INIT = (True, "punish", os.environ["FLY7_GRADED"] == "1",                     # clean inputs, MBON33 as measured
        tuple(os.environ["FLY7_PAM_OVERRIDE"].split()))
SETTINGS = (0.0, float(os.environ["FLY7_ETA"]), float(os.environ["FLY7_RHO"]), "indegree")  # overlap, eta, rho, norm


_GROUPS = None


def group_shuffle(M, groups, rng, swaps_per_edge=10):
    """fb.degree_preserving_shuffle, but a swap (a->b, c->d) -> (a->d, c->b) is only
    made when KCs a and c are in the same group. Keeps every KC's degree and every
    group's number of connections to each MBON."""
    M = M.astype(bool).copy()
    kc, mb = np.nonzero(M)
    by_group = {}
    for e, k in enumerate(kc):
        by_group.setdefault(groups[k], []).append(e)
    pools = [np.array(v) for v in by_group.values() if len(np.unique(kc[v])) > 1]
    sizes = np.array([len(v) for v in pools], float)
    pick = rng.choice(len(pools), size=swaps_per_edge * len(kc), p=sizes / sizes.sum())
    for g in pick:
        i, j = rng.choice(pools[g], 2)
        a, b, c, d = kc[i], mb[i], kc[j], mb[j]
        if b == d or a == c or M[a, d] or M[c, b]:
            continue
        M[a, b] = M[c, d] = False
        M[a, d] = M[c, b] = True
        mb[i], mb[j] = d, b
    return M.astype(np.float32)


def kc_groups():
    """KC type x channel (visual or not), one label per KC row of the model's M."""
    global _GROUPS
    if _GROUPS is None:
        d = np.load(os.path.join(os.environ["FLY7_DATA_DIR"], "kc_mbon_adjacency.npz"), allow_pickle=True)
        types = d["kc_types"].astype(str)
        assert len(types) == f6._DATA["M"].shape[0]
        _GROUPS = np.array([f"{t}|{'vis' if v else 'odor'}" for t, v in zip(types, f6._DATA["visual"])])
    return _GROUPS


def make_placebo(real, k):
    if os.environ.get("FLY7_PLACEBO", "degree") == "celltype":
        return group_shuffle(real, kc_groups(), np.random.default_rng(910000 + k))
    return fb.degree_preserving_shuffle(real, np.random.default_rng(PLACEBO_SEED + k))


def one(job):
    """wiring = -1 for the real connectome, k >= 0 for placebo wiring k.
    Returns this wiring's run and a fresh-shuffle run on the same seed."""
    wiring, seed, trials, own = job
    D = f6._DATA
    real = D["M"]
    if wiring >= 0:
        D["M"] = make_placebo(real, wiring)
    try:
        a = f6.run_one((seed, "connectome", trials, 20, SETTINGS))      # uses D["M"] as is
        b = None if own else f6.run_one((seed, "degree_shuffle", trials, 20, SETTINGS))  # fresh shuffle of D["M"]
    finally:
        D["M"] = real
    return {"wiring": wiring, "seed": seed,
            **{f"{m}_w": a[m] for m in ["auc_nonodor_bad", "auc_nonodor_good", "auc_nonodor"]},
            **({} if own else {f"{m}_s": b[m] for m in ["auc_nonodor_bad", "auc_nonodor_good", "auc_nonodor"]})}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["malecns", "hemibrain", "flywire"], default="malecns")
    parser.add_argument("--mbon27_min_syn", type=int, default=None,
                        help="separate synapse threshold for MBON27's KC inputs only")
    parser.add_argument("--drop_mbon", default=None, help="remove every neuron of this MBON type, e.g. MBON02")
    parser.add_argument("--mbon33_share", type=float, default=None,
                        help="replace MBON33's PAM share (male CNS / FlyWire only)")
    parser.add_argument("--min_syn", type=int, default=3, help="synapse threshold (default 3, as everywhere else)")
    parser.add_argument("--side", choices=["left", "right"])
    parser.add_argument("--labels", choices=["graded", "binary"], default="graded")
    parser.add_argument("--eta", type=float, default=DEFAULT_ETA)
    parser.add_argument("--rho", type=float, default=DEFAULT_RHO)
    parser.add_argument("--n_placebo", type=int, default=N_PLACEBO)
    parser.add_argument("--n_seeds", type=int, default=N_SEEDS)
    parser.add_argument("--seed_start", type=int, required=True)
    parser.add_argument("--placebo", choices=["degree", "celltype"], default="degree",
                        help="degree: random wiring, same degrees (4.24-4.27); celltype: shuffle only within KC type x channel")
    parser.add_argument("--stat", choices=["diff", "own"], default="diff",
                        help="diff: wiring minus fresh shuffle (4.24-4.26); own: the wiring's own score (no fresh shuffles)")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    n_plac, n_seeds, trials = (3, 2, 200) if args.check else (args.n_placebo, args.n_seeds, 2000)
    if args.check:
        print("CHECK MODE: only tests that it runs; ignore the numbers.")
    seeds = range(args.seed_start, args.seed_start + n_seeds)
    where = (("HEMIBRAIN (4.21 B labels)" if args.labels == "graded" else "HEMIBRAIN (binary labels, 4.12-4.16)")
             if args.dataset == "hemibrain" else f"{'FLYWIRE' if args.dataset == 'flywire' else 'MALE CNS'} {args.side}")
    print(f"{where}: real wiring + {n_plac} placebo wirings, seeds {seeds.start}-{seeds.stop - 1}, "
          f"eta {SETTINGS[1]}, rho {SETTINGS[2]}, {args.labels} labels, clean inputs")
    own = args.stat == "own"
    print("Statistic: " + ("each wiring's own mean score" if own else "mean (wiring - fresh shuffle)"))
    if args.placebo == "celltype":
        f6.init_worker(*INIT)
        real = f6._DATA["M"].astype(bool)
        g = kc_groups()
        print(f"Placebo: shuffle within {len(set(g))} groups (KC type x channel)")
        kept = [(make_placebo(real, k).astype(bool) & real).sum() / real.sum() for k in range(min(n_plac, 5))]
        print(f"  share of real connections kept by placebo wirings 0-{len(kept) - 1}: "
              + ", ".join(f"{x:.2f}" for x in kept))
        deg = [(fb.degree_preserving_shuffle(real, np.random.default_rng(PLACEBO_SEED + k)).astype(bool) & real).sum()
               / real.sum() for k in range(2)]
        print(f"  (degree-only random wirings keep {deg[0]:.2f}, {deg[1]:.2f})")
    if args.dataset == "flywire" or args.min_syn != 3 or args.drop_mbon or args.mbon27_min_syn:
        f6.init_worker(*INIT)
        D = f6._DATA
        print(f"  threshold >= {args.min_syn} synapses: {D['M'].shape[0]} KCs ({D['visual'].sum()} non-odor), "
              f"{D['M'].shape[1]} MBONs, density {D['M'].mean():.3f}")
        for c, nm in enumerate(D["mbon_names"]):
            if str(nm).startswith("MBON27"):
                col = D["M"][:, c].astype(bool)
                print(f"  {nm}: {(col & D['visual']).sum()} visual / {(col & ~D['visual']).sum()} other KCs "
                      f"({(col & D['visual']).sum() / col.sum():.0%} visual)")
        print("  MBON33 / MBON19 kept: "
              + ", ".join(f"{n} (PAM {p:.2f})" for n, p in zip(D['mbon_names'], D['pam_share'])
                          if str(n).startswith(("MBON33", "MBON19"))))
    jobs = [(w, s, trials, own) for w in range(-1, n_plac) for s in seeds]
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
        if own:
            v = df[f"{m}_w"].groupby(df.wiring).mean()
            real, plac = v.loc[-1], v.drop(-1).to_numpy()
            med = np.median(plac)
            n_ext = int((np.abs(plac - med) >= abs(real - med)).sum())
            print(f"\n{label}: {m}, each wiring's mean over {n_seeds} seeds")
            print(f"  real connectome     {real:.3f}  ({'below' if real < med else 'above'} the placebo median)")
            print(f"  placebo wirings     median {med:.3f}, SD {plac.std():.3f}, "
                  f"2.5-97.5%: {np.percentile(plac, 2.5):.3f} to {np.percentile(plac, 97.5):.3f}, "
                  f"min {plac.min():.3f}, max {plac.max():.3f}")
            print(f"  placebo wirings below the connectome: {(plac < real).sum()}, above: {(plac > real).sum()}")
            print(f"  empirical two-sided p = {(1 + n_ext) / (len(plac) + 1):.3f}  "
                  f"({n_ext} of {len(plac)} placebos at least as far from the median)")
            continue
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
    tag = "hemibrain" if args.dataset == "hemibrain" else f"{args.dataset}_{args.side}"
    tag += "" if args.min_syn == 3 else f"_syn{args.min_syn}"
    tag += "" if args.mbon33_share is None else f"_mbon33-{args.mbon33_share}"
    tag += "" if args.drop_mbon is None else f"_no{args.drop_mbon}"
    tag += "" if args.mbon27_min_syn is None else f"_mbon27syn{args.mbon27_min_syn}"
    tag += "" if args.labels == "graded" else "_binary"
    tag += "" if (args.eta, args.rho) == (DEFAULT_ETA, DEFAULT_RHO) else f"_eta{args.eta}_rho{args.rho}"
    tag += "" if (n_plac, n_seeds) == (N_PLACEBO, N_SEEDS) or args.check else f"_{n_plac}x{n_seeds}"
    tag += "_own" if own else ""
    tag += "_celltype" if args.placebo == "celltype" else ""
    out = f"placebo7_{tag}_seeds{seeds.start}-{seeds.stop - 1}{suffix}.csv"
    df.to_csv(os.path.join(HERE, out), index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
