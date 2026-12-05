"""
silence7_vogt.py: compare the model with real fly behavior (Vogt et al. 2014, eLife 3:e02395).

THE FLY DATA (Vogt et al. 2014, Figures 6 and 7)
  Flies learned to link a color (blue or green) with sugar (appetitive) or with
  shock (aversive). Kenyon cell (KC) groups were then silenced with shibire:
    - all KCs (MB010B) silenced: both visual memories impaired
    - gamma KCs (MB009B) silenced: both visual memories impaired
      (for aversive memory, silencing at retrieval alone was enough)
    - alpha/beta KCs (MB008B, 17D) silenced: visual memory not significantly impaired
    - alpha'/beta' KCs (MB186B, c305a) silenced: visual memory not impaired,
      but aversive ODOR memory impaired (Fig 6B)
  Flies were mixed males and females.

WHAT THIS SCRIPT DOES
  Same model and settings as placebo7_malecns.py (Fly_Brain6 dopamine rule, graded
  MB-only PAM labels, clean inputs, eta 0.003, rho 0.1, 2000 training trials, real
  wiring only, no shuffles). After training, it "silences" one KC group AT TEST:
  those KCs send nothing to the MBONs. Training is left intact, as in the
  retrieval-only block. MBON activity keeps the same divisor (the number of active
  KCs before silencing), so silencing removes signal and does not rescale the rest.

  Memory strength for one cue = change in approach drive from before to after
  training, signed so that learning in the right direction is positive
  (rewarded cue: drive up; punished cue: drive down). Both drives are computed with
  the same KCs silenced. We average over the 5 rewarded or 5 punished visual cues,
  then over seeds.
  Retained = (memory strength with the group silenced) / (memory strength intact).
  Assumption: a fly's choice score (PI) grows in proportion to this drive difference.
  This holds when PIs are far from the ceiling, as in Vogt 2014. The model has no
  term for shock voltage or sugar dose, so sugar memory is NOT compared with shock
  memory. Only each memory against itself (silenced vs intact) is compared.

STATED TEST (written before any run; seeds L 8000-8099, R 8100-8199, male CNS)
  Classifying each result:
    impaired = retained <= 0.50
    spared   = retained >= 0.75
    unclear  = anything in between (counts as a failure of that check)
  PRIMARY (male CNS, both hemispheres, rewarded and punished visual cues, 12 checks):
    gamma KCs silenced           -> impaired
    alpha/beta KCs silenced      -> spared
    alpha'/beta' KCs silenced    -> spared
  The model matches the flies only if all 12 checks pass. Silencing all KCs is a
  sanity check (it must give retained ~0); it is not part of the test.
  The 95% bootstrap CI (over seeds) of every retained value is printed and goes in
  the report, but the decision uses the point estimate.
  SECONDARY (reported, not decisive):
    - same 12 checks on the hemibrain (4.21 B labels, seeds 8200-8299) and FlyWire
      (>=2 synapses as in 4.29, seeds L 8300-8399, R 8400-8499)
    - odor, punished cues: alpha'/beta' silenced -> impaired (Fig 6B). Not expected
      in this model, where odor KCs are spread over all types.
  Main risk, known in advance: in the model, part of the visual KCs are KCab-p
  (alpha/beta), so silencing alpha/beta may remove real visual signal and the
  "spared" check could fail.
  A pass means the model's routing of visual signals is consistent with these fly
  lesions. It does NOT test the main finding (real wiring vs random wiring), since
  no fly has random wiring. Committed either way.

Run (one per line):
  python3.13 silence7_vogt.py --dataset malecns --side left  --seed_start 8000
  python3.13 silence7_vogt.py --dataset malecns --side right --seed_start 8100
  python3.13 silence7_vogt.py --dataset hemibrain             --seed_start 8200
  python3.13 silence7_vogt.py --dataset flywire --side left  --seed_start 8300
  python3.13 silence7_vogt.py --dataset flywire --side right --seed_start 8400
Smoke test: add --check (3 seeds, 200 trials; ignore the numbers).
"""
import os
import sys
import argparse
import shutil
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ETA, RHO, TRIALS, N_SEEDS = 0.003, 0.1, 2000, 100
GROUPS = {"all KCs": None, "gamma": ("KCg",), "alpha/beta": ("KCab",), "alpha'/beta'": ("KCa'b'",)}
IMPAIRED, SPARED = 0.50, 0.75
EXPECT = {"gamma": "impaired", "alpha/beta": "spared", "alpha'/beta'": "spared"}


def make_data_dir(side, base):
    """Same as placebo7_malecns.make_data_dir with no overrides: pam_share = mushroom-body-only share."""
    src = os.path.join(HERE, base, side)
    dst = os.path.join(HERE, base, f"{side}_pammb")
    os.makedirs(dst, exist_ok=True)
    for f in ["kc_mbon_adjacency.npz", "pn_kc_adjacency.npz", "kc_other_input.csv"]:
        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    v = dict(np.load(os.path.join(src, "dan_mbon.npz"), allow_pickle=True))
    share = v["pam_share_mb"].astype(float).copy()
    gap = np.isnan(share)
    share[gap] = v["pam_share"][gap]
    v["pam_share"] = share
    np.savez(os.path.join(dst, "dan_mbon.npz"), **v)
    return dst


ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["malecns", "hemibrain", "flywire"], default="malecns")
ap.add_argument("--side", choices=["left", "right"])
ap.add_argument("--seed_start", type=int, required=True)
ap.add_argument("--check", action="store_true")
args = ap.parse_args()
if args.dataset == "hemibrain":
    DATA, OVERRIDE, MIN_SYN = HERE, ("MBON11=0.06", "MBON33=0.285"), 3     # REPORT 4.21 B
else:
    assert args.side, "--side is required for the male CNS and FlyWire"
    DATA, OVERRIDE = make_data_dir(args.side, args.dataset), ()
    MIN_SYN = 2 if args.dataset == "flywire" else 3                         # 4.29 density rule

import Fly_Brain5 as fb5   # noqa: E402
fb5.HERE = DATA
if MIN_SYN != 3:
    import functools
    fb5.load_data = functools.partial(fb5.load_data, min_synapses=MIN_SYN)
import Fly_Brain6 as f6    # noqa: E402

f6.init_worker(True, "punish", True, OVERRIDE)                              # clean inputs, graded labels
D = f6._DATA
f6.OVERLAP, f6.ETA, f6.RHO, f6.NORM = 0.0, ETA, RHO, "indegree"            # placebo7 SETTINGS
types = np.load(os.path.join(DATA, "kc_mbon_adjacency.npz"), allow_pickle=True)["kc_types"].astype(str)
assert len(types) == D["M"].shape[0]
silence = {g: (np.ones(len(types), bool) if pre is None else np.char.startswith(types, pre[0]))
           for g, pre in GROUPS.items()}


def drive(agent, active, off):
    """Approach drive with the KCs in `off` sending nothing; same divisor as intact."""
    n = max(1, active.sum())
    on = active & ~off
    m = (agent.w[:, on] * agent.mask[:, on]).sum(1) / n * agent.norm
    p = agent.p
    return (m * (1 - p)).sum() / (1 - p).sum() - (m * p).sum() / p.sum()


def one_seed(seed, trials):
    rng = np.random.default_rng(seed)
    task = f6.Conditioning(rng, D["G"].shape[0], D["H"].shape[0])
    agent = f6.DopamineMB(D["M"], D["G"], D["H"], D["olfactory"], D["reward_mbon"], D["visual"], D["pam_share"])
    active = [agent.kc_activity(task.odor[c], task.other[c]) for c in range(2 * f6.N_CUES)]
    conds = {"intact": np.zeros(len(types), bool), **silence}
    before = {k: np.array([drive(agent, a, off) for a in active]) for k, off in conds.items()}
    order = np.random.default_rng(seed + 10_000)                            # same trial order as Fly_Brain6
    for _ in range(trials):
        c = int(order.integers(2 * f6.N_CUES))
        r, p = task.outcome(c)
        agent.learn(active[c], r, p)
    rows = []
    sign = np.where(task.good, 1.0, -1.0)
    for k, off in conds.items():
        after = np.array([drive(agent, a, off) for a in active])
        s = (after - before[k]) * sign                                      # memory strength per cue
        vis, good = slice(f6.N_CUES, None), task.good
        rows.append({"seed": seed, "silenced": k,
                     "visual_rewarded": s[vis][good[vis]].mean(), "visual_punished": s[vis][~good[vis]].mean(),
                     "odor_rewarded": s[:f6.N_CUES][good[:f6.N_CUES]].mean(),
                     "odor_punished": s[:f6.N_CUES][~good[:f6.N_CUES]].mean(),
                     "active_kcs_silenced_visual": float(np.mean([(a & off).sum() / max(1, a.sum())
                                                                  for a in active[f6.N_CUES:]]))})
    return rows


def main():
    n_seeds, trials = (3, 200) if args.check else (N_SEEDS, TRIALS)
    if args.check:
        print("CHECK MODE: only tests that it runs; ignore the numbers.")
    seeds = range(args.seed_start, args.seed_start + n_seeds)
    where = "HEMIBRAIN (4.21 B labels)" if args.dataset == "hemibrain" else f"{args.dataset.upper()} {args.side}"
    print(f"{where}: real wiring, seeds {seeds.start}-{seeds.stop - 1}, eta {ETA}, rho {RHO}, "
          f"{trials} trials, >= {MIN_SYN} synapses, graded labels, clean inputs")
    vis = D["visual"]
    print("Visual (non-odor) KCs by type: " + ", ".join(
        f"{t} {n}" for t, n in zip(*np.unique(types[vis], return_counts=True))))
    for g, off in silence.items():
        print(f"  {g:13s} silences {off.sum():5d} KCs ({(off & vis).sum()} of {vis.sum()} visual)")
    rows = [r for s in seeds for r in one_seed(s, trials)]
    df = pd.DataFrame(rows)
    intact = df[df.silenced == "intact"].set_index("seed")
    boot = np.random.default_rng(0)
    print("\nMemory strength intact (mean over seeds): " + ", ".join(
        f"{m} {intact[m].mean():.4f}" for m in ["visual_rewarded", "visual_punished", "odor_rewarded", "odor_punished"]))
    print("\nRetained = silenced / intact   [95% bootstrap CI over seeds]")
    verdicts = []
    for g in GROUPS:
        sub = df[df.silenced == g].set_index("seed").loc[intact.index]
        print(f"\n{g} silenced (on average {sub.active_kcs_silenced_visual.mean():.0%} of the active visual KCs)")
        for m in ["visual_rewarded", "visual_punished", "odor_rewarded", "odor_punished"]:
            a, b = sub[m].to_numpy(), intact[m].to_numpy()
            ret = a.mean() / b.mean()
            idx = boot.integers(len(a), size=(2000, len(a)))
            ci = np.percentile(a[idx].mean(1) / b[idx].mean(1), [2.5, 97.5])
            cls = "impaired" if ret <= IMPAIRED else "spared" if ret >= SPARED else "unclear"
            tag = ""
            if g in EXPECT and m.startswith("visual"):
                ok = cls == EXPECT[g]
                verdicts.append(ok)
                tag = f"  fly: {EXPECT[g]} -> {'MATCH' if ok else 'MISMATCH'}"
            if g == "alpha'/beta'" and m == "odor_punished":
                tag = "  fly (Fig 6B): impaired -> " + ("MATCH" if cls == "impaired" else "MISMATCH") + " (secondary)"
            print(f"  {m:16s} {ret:6.2f}  [{ci[0]:.2f}, {ci[1]:.2f}]  {cls}{tag}")
    print(f"\nVisual checks matching the flies in this run: {sum(verdicts)} of {len(verdicts)}")
    print("(PRIMARY needs all 6 on the male CNS left AND all 6 on the right.)")
    tag = "hemibrain" if args.dataset == "hemibrain" else f"{args.dataset}_{args.side}"
    out = f"silence7_vogt_{tag}_seeds{seeds.start}-{seeds.stop - 1}{'_check' if args.check else ''}.csv"
    df.to_csv(os.path.join(HERE, out), index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
