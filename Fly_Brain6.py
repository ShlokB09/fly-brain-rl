"""
Fly_Brain6.py - The same circuit as Fly_Brain5, but it learns like a fly:
no gradient descent, no trained readout, only dopamine-gated plasticity.

Learning rule (a "three-factor" rule; Hige et al. 2015, Aso et al. 2014):
  A KC->MBON synapse changes only if the KC is active on that trial.
    - if the MBON's compartment gets its dopamine signal: the synapse is
      DEPRESSED      w -= eta * w
    - if not: it slowly RECOVERS toward full strength   w += rho * (1 - w)
  Reward compartments (PAM) get dopamine when the trial is rewarded,
  punishment compartments (PPL1) when it is punished. Weights stay in [0, 1].
  Nothing else in the model learns.

Behavior (fixed, not learned; the valence logic of Aso et al. 2014):
  MBONs in reward compartments push the fly AWAY, MBONs in punishment
  compartments push it TOWARD. So
      approach drive = mean(punishment-MBON activity) - mean(reward-MBON activity)
  Reward depresses the "away" MBONs for that cue -> the fly approaches it.
  Punishment depresses the "toward" MBONs -> the fly avoids it.
  The fly approaches a cue if its drive is above the drive the same cue had
  before any learning (its naive response), and avoids it otherwise.

Task (classical conditioning, like fly training in a T-maze):
  10 odor cues + 10 non-odor cues, as in Fly_Brain5. In each channel, 5 cues
  are "good" (reward 80% of trials, punishment 10%) and 5 are "bad" (reward
  10%, punishment 80%). Each trial presents one cue at random with its outcome;
  the fly does not choose during training.
  Test every 20 trials: score = share of cues the fly treats correctly
  (approach good, avoid bad). 0.5 = chance, 1.0 = perfect.

Everything else as Fly_Brain5: real PN->KC and non-odor->KC wiring, top 5% of
reachable KCs active, MBON activity normalized by each MBON's KC input count,
24 reward and 26 punishment MBONs from the hemibrain dopamine labels.

Settings, chosen on throwaway seeds 900-905 BEFORE the real run, looking only
at whether learning works (pooled over both conditions, never at the difference):
  - OVERLAP = 0 (Fly_Brain4/5 used 0.5). With a purely local rule there is no
    trained readout to pull similar cues apart, and at 0.5 two cues share ~55%
    of their active KCs: good and bad cues then depress mostly the same synapses
    and nothing is learned well (final scores ~0.7). At 0 they share ~20%.
    This is the reason flies keep KC codes sparse and decorrelated (Lin et al. 2014).
  - eta 0.1, rho 0.01 (also tried 0.05/0, 0.1/0, 0.3/0.03: all similar).
  - The non-odor channel only reaches ~0.8 at best (8 active KCs per cue), so
    "trials to 0.9" is often never reached there. The primary metric is
    therefore the AVERAGE score over the whole training run, which rewards
    both learning fast and learning well, and has no ceiling problem.

Conditions: connectome, degree_shuffle (new shuffle per seed).
Metrics:
  auc_nonodor / auc_odor     - mean test score over all of training (higher = better)
  speed_nonodor / speed_odor - trials until the score first reaches 0.9
  final_nonodor / final_odor - score at the end

Decision rule (stated before the real run, seeds 190-289):
  ONE primary test: connectome vs degree_shuffle on auc_nonodor, two-sided
  paired sign-flip, p < 0.05. Everything else is exploratory.

Replication (stated 2026-12-02, after the first run and the mechanism check,
before any replication run):
  python3.13 Fly_Brain6.py --seed_start 290 --seeds 100
  PRIMARY: same test (connectome vs shuffle, auc_nonodor, p < 0.05).
  Two secondary predictions from mechanism6.py, each at p < 0.025:
    connectome HIGHER on auc_nonodor_bad (learning to avoid punished cues)
    connectome LOWER  on auc_nonodor_good (learning to approach rewarded cues)
Robustness (descriptive, direction and CI only):
  python3.13 Fly_Brain6.py --seed_start 390 --seeds 100 --overlap 0.25
  python3.13 Fly_Brain6.py --seed_start 490 --seeds 100 --eta 0.05 --rho 0.005

Normalization check (stated 2026-12-03, before any run with --norm none):
  python3.13 Fly_Brain6.py --seed_start 590 --seeds 100 --norm none
  MBON activity is a raw sum (no division by KC input count), everything else
  as the main run. PRIMARY: connectome vs shuffle, auc_nonodor, p < 0.05.
  SECONDARY: connectome vs shuffle, auc_nonodor_bad, p < 0.025.
  If both pass, the aversive advantage does not depend on normalization.
  If neither passes, it was produced by normalization amplifying small MBONs.

Label-fix check (stated 2026-12-03, before any run with --inputs clean):
  The literature review (LITREVIEW.md) found two input-labeling errors:
    - the non-odor (visual) channel included octopamine neurons (OA-VPM3, OA-VPM4,
      OA-ASM1, OA-VUMa2, OA-VUMa7: 204 of 9,930 synapses, 2%), which are
      neuromodulators, not senses
    - the odor channel included the VP glomeruli (temperature and humidity) and
      two WEDPN types (6% of PN->KC synapses)
  --inputs clean removes both (see Fly_Brain5.load_data). The visual channel keeps
  the same 168 KCs; the 14 KCs whose only PN input was VP are driven by no cue.
  python3.13 Fly_Brain6.py --seed_start 700 --seeds 100 --inputs clean
  Everything else as the main run (overlap 0, eta 0.1, rho 0.01, norm indegree).
  PRIMARY: connectome vs shuffle, auc_nonodor, two-sided paired, p < 0.05.
  SECONDARY: connectome vs shuffle, auc_nonodor_bad, connectome higher, p < 0.025.
  Both pass: the result survives the label fixes.
  Primary fails: the result depended on mislabeled inputs; REPORT 4.12-4.14 must
  be qualified. The CSV and this outcome are committed either way.

Appetitive-cost test (stated 2026-12-03, before any run on these seeds):
  In all five runs that recorded it, the connectome scored LOWER than the shuffle
  on rewarded non-odor cues (p = 0.42, 0.12, 0.43, 0.031, 0.005). This was noticed
  after the fact, so it is tested here on fresh seeds. 400 seeds, because the
  earlier gaps (0.01 to 0.06) are small next to seed-to-seed variation.
  python3.13 Fly_Brain6.py --seed_start 1000 --seeds 400 --inputs clean
  PRIMARY: connectome vs shuffle, auc_nonodor_good, two-sided paired, p < 0.05,
  AND connectome lower. Pass: the real wiring trades a small appetitive cost for
  its aversive gain. Fail: no appetitive cost is established ("aversive gain,
  appetitive unclear"). The CSV and this outcome are committed either way.

MBON33 label check (stated 2026-12-03, before any run with --mbon33):
  MBON33 (gamma2gamma3) is labeled a punishment-compartment MBON only because 42%
  (< 50%) of its dopamine input is from PAM. 55% of its KC inputs are visual KCs,
  so it may carry much of the result. Rubin & Aso 2024 found that activating it is
  appetitive. Two variants, each at the best setting from REPORT 4.18
  (eta 0.003, rho 0.1), clean labels, fresh seeds:
  python3.13 Fly_Brain6.py --seed_start 2300 --seeds 200 --inputs clean --eta 0.003 --rho 0.1 --mbon33 reward
  python3.13 Fly_Brain6.py --seed_start 2500 --seeds 200 --inputs clean --eta 0.003 --rho 0.1 --mbon33 drop
  (reward = MBON33 counted as a reward MBON; drop = MBON33 removed from the circuit,
  before shuffling.)
  For EACH variant, the stated test is the robust result from 4.18:
    connectome higher on auc_nonodor_bad, two-sided paired, p < 0.025
    (0.05 split over the two variants).
  Exploratory: auc_nonodor_good (expected lower) and auc_nonodor.
  Pass in both: the aversive advantage does not hinge on MBON33's label.
  Fail in either: it does, and the report must say which label it needs.

Graded-label test (stated 2026-12-03, before any run with --labels graded):
  The MBON33 check (REPORT 4.19) showed the direction of the trade-off hinges on
  forcing each MBON to be all-reward or all-punishment at a 50% cutoff. With
  --labels graded, each MBON uses its measured PAM share p (dan_mbon.npz):
    dopamine on a trial  g = p * reward + (1 - p) * punishment
    weight change        w <- w - eta * g * w + rho * (1 - g) * (1 - w)
    approach drive       = mean of MBON activity weighted by (1 - p)
                           minus mean weighted by p
  For MBONs with p = 0 or 1 this is the same as before; 7 MBONs are mixed
  (MBON33 0.42, MBON11 0.75, MBON10 0.88, MBON30 0.21, MBON20 0.16, MBON15 0.13,
  MBON34 0.11). Settings from REPORT 4.18, clean labels, fresh seeds:
  python3.13 Fly_Brain6.py --seed_start 2700 --seeds 200 --inputs clean --eta 0.003 --rho 0.1 --labels graded
  PRIMARY: connectome vs shuffle on auc_nonodor_bad, two-sided paired, p < 0.05.
    Connectome higher: with data-based labels the real wiring favors aversive
    visual learning. Connectome lower: it favors appetitive. Not significant: no
    direction is established.
  Exploratory: auc_nonodor_good, auc_nonodor, auc_odor.

FlyWire-corrected PAM shares (stated 2026-12-03, before any run with --pam_override):
  The FlyWire v783 connectome gives MBON11 (gamma1pedc) a PAM share of 0.04 (left)
  and 0.08 (right), not the hemibrain's 0.75 (likely a truncation artifact of the
  hemibrain's left side), and MBON33 a share of 0.43/0.42 by the hemibrain method
  but 0.30/0.27 counting only synapses inside the mushroom body
  (flywire_vs_hemibrain.txt). Graded labels, 4.18 settings, clean inputs:
  A: python3.13 Fly_Brain6.py --seed_start 2900 --seeds 200 --inputs clean --eta 0.003 --rho 0.1 --labels graded --pam_override MBON11=0.06
  B: python3.13 Fly_Brain6.py --seed_start 3100 --seeds 200 --inputs clean --eta 0.003 --rho 0.1 --labels graded --pam_override MBON11=0.06 MBON33=0.285
  (0.06 and 0.285 = means of FlyWire left and right.)
  For each: connectome vs shuffle on auc_nonodor_bad, two-sided paired, p < 0.025
  (0.05 split over two). Direction decides, as in 4.20.
  Same direction as 4.20 (connectome lower) in both: the appetitive tilt survives
  the corrections. Connectome higher in either: the direction is not settled by
  hemibrain labels and must wait for the full FlyWire replication.

Run:  python3.13 Fly_Brain6.py --check     (smoke test)
      python3.13 Fly_Brain6.py             (seeds 190-289)
Needs Fly_Brain4.py, Fly_Brain5.py, kc_mbon_adjacency.npz, pn_kc_adjacency.npz,
dan_mbon.npz and kc_other_input.csv in the same folder. No PyTorch needed by
this file itself (the helpers it imports do load it).
"""
import os
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

import Fly_Brain4 as fb
import Fly_Brain5 as fb5

HERE = os.path.dirname(os.path.abspath(__file__))
ETA = 0.1            # depression per dopamine pairing
RHO = 0.01           # recovery per unpaired activation
N_CUES = 10          # per channel
OVERLAP = 0.0        # see 'Settings' in the docstring
NORM = "indegree"    # MBON activity: 'indegree' (divide by KC input count) or 'none' (raw sum)
CRITERION = 0.9
CONDITIONS = ["connectome", "degree_shuffle"]
_DATA = {}


# ---------------------------------------------------------------- circuit
class DopamineMB:
    def __init__(self, mask, G, H, olfactory, reward_mbon, visual=None, pam_share=None):
        visual = ~olfactory if visual is None else visual
        self.p = None if pam_share is None else np.asarray(pam_share, float)   # graded labels (REPORT 4.20)
        self.mask = mask.T.astype(bool)                       # [mbon, kc]
        self.G, self.H = G, H
        self.norm = mask.shape[0] / mask.sum(0) if NORM == "indegree" else np.ones(mask.shape[1])
        self.rew = reward_mbon
        self.w = np.ones(self.mask.shape)                      # all synapses start at full strength
        self.k_odor = max(1, int(fb5.KC_ACTIVE * olfactory.sum()))
        self.k_other = max(1, int(fb5.KC_ACTIVE * visual.sum()))

    def kc_activity(self, odor, other):
        drive = odor @ self.G + other @ self.H
        k = self.k_odor if odor.sum() > 0 else self.k_other
        thresh = np.sort(drive)[-k]
        return (drive >= thresh) & (drive > 0)                 # boolean, [kc]

    def mbon(self, active):
        n = max(1, active.sum())
        return (self.w[:, active] * self.mask[:, active]).sum(1) / n * self.norm

    def approach_drive(self, active):
        m = self.mbon(active)
        if self.p is not None:                                 # each MBON counts toward both sides by its share
            return (m * (1 - self.p)).sum() / (1 - self.p).sum() - (m * self.p).sum() / self.p.sum()
        return m[~self.rew].mean() - m[self.rew].mean()

    def learn(self, active, reward, punish):
        if self.p is not None:                                 # graded: dopamine strength = share of that cluster
            g = (self.p * reward + (1 - self.p) * punish)[:, None]
            syn = self.mask[:, active]
            w = self.w[:, active]
            w = w - ETA * g * w + RHO * (1 - g) * (1 - w)
            self.w[:, active] = np.where(syn, w, self.w[:, active])
            return
        da = np.where(self.rew, reward, punish).astype(bool)   # which compartments get dopamine
        syn = self.mask[:, active]
        w = self.w[:, active]
        w = np.where(da[:, None], w - ETA * w, w + RHO * (1 - w))
        self.w[:, active] = np.where(syn, w, self.w[:, active])


# ---------------------------------------------------------------- task
class Conditioning:
    def __init__(self, rng, n_odor_units, n_other_units):
        def cues(n_units):
            shared = rng.exponential(size=n_units)
            return np.stack([OVERLAP * shared + (1 - OVERLAP) * rng.exponential(size=n_units)
                             for _ in range(N_CUES)])
        od, ot = cues(n_odor_units), cues(n_other_units)
        self.odor = np.concatenate([od, np.zeros_like(od)])
        self.other = np.concatenate([np.zeros_like(ot), ot])
        good = np.concatenate([rng.permutation([1] * 5 + [0] * 5) for _ in range(2)]).astype(bool)
        self.good = good
        self.p_reward = np.where(good, 0.8, 0.1)
        self.p_punish = np.where(good, 0.1, 0.8)
        self.rng = rng

    def outcome(self, c):
        u = self.rng.random()
        return (u < self.p_reward[c]), (self.p_reward[c] <= u < self.p_reward[c] + self.p_punish[c])


def scores(agent, task, active, naive):
    drive = np.array([agent.approach_drive(a) for a in active])
    correct = (drive > naive) == task.good
    non = correct[N_CUES:]
    good_non = task.good[N_CUES:]
    return correct[:N_CUES].mean(), non.mean(), non[good_non].mean(), non[~good_non].mean()


# ---------------------------------------------------------------- one run
def init_worker(clean_labels=False, mbon33="punish", graded=False, pam_override=()):
    D = fb5.load_data(clean_labels=clean_labels)
    D["graded"] = graded
    if pam_override:                                            # e.g. ("MBON11=0.06",): replace a PAM share
        D["pam_share"] = D["pam_share"].astype(float).copy()
        for item in pam_override:
            name, val = item.split("=")
            hit = np.array([str(n).startswith(name + "(") for n in D["mbon_names"]])
            assert hit.sum() >= 1, item
            D["pam_share"][hit] = float(val)
        D["reward_mbon"] = D["pam_share"] >= 0.5
    if mbon33 != "punish":
        i = [k for k, n in enumerate(D["mbon_names"]) if str(n).startswith("MBON33")]
        assert len(i) == 1, i
        if mbon33 == "reward":
            D["reward_mbon"] = D["reward_mbon"].copy()
            D["reward_mbon"][i[0]] = True
        else:                                                   # drop
            keep = np.ones(len(D["mbon_names"]), bool)
            keep[i[0]] = False
            D["M"], D["reward_mbon"], D["mbon_names"] = D["M"][:, keep], D["reward_mbon"][keep], D["mbon_names"][keep]
            D["pam_share"] = D["pam_share"][keep]
    _DATA.update(D)


def run_one(job):
    seed, name, trials, eval_every, settings = job
    global OVERLAP, ETA, RHO, NORM
    OVERLAP, ETA, RHO, NORM = settings          # each worker process gets the run's settings
    D = _DATA
    rng = np.random.default_rng(seed)
    mask = D["M"] if name == "connectome" else fb.degree_preserving_shuffle(D["M"], rng)
    task = Conditioning(np.random.default_rng(seed), D["G"].shape[0], D["H"].shape[0])
    agent = DopamineMB(mask, D["G"], D["H"], D["olfactory"], D["reward_mbon"], D["visual"],
                       D["pam_share"] if D.get("graded") else None)
    active = [agent.kc_activity(task.odor[c], task.other[c]) for c in range(2 * N_CUES)]
    naive = np.array([agent.approach_drive(a) for a in active])
    order = np.random.default_rng(seed + 10_000)
    curve = []
    for t in range(trials):
        c = int(order.integers(2 * N_CUES))
        r, p = task.outcome(c)
        agent.learn(active[c], r, p)
        if (t + 1) % eval_every == 0:
            curve.append(scores(agent, task, active, naive))
    curve = np.array(curve)

    def speed(col):
        hit = np.nonzero(curve[:, col] >= CRITERION)[0]
        return (hit[0] + 1) * eval_every if len(hit) else np.nan

    return {"seed": seed, "condition": name,
            "auc_odor": curve[:, 0].mean(), "auc_nonodor": curve[:, 1].mean(),
            "auc_nonodor_good": curve[:, 2].mean(), "auc_nonodor_bad": curve[:, 3].mean(),
            "speed_odor": speed(0), "speed_nonodor": speed(1),
            "final_odor": curve[-1, 0], "final_nonodor": curve[-1, 1]}


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--seed_start", type=int, default=190)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--eval_every", type=int, default=20)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--overlap", type=float, default=OVERLAP, help="robustness checks only")
    parser.add_argument("--eta", type=float, default=ETA, help="robustness checks only")
    parser.add_argument("--rho", type=float, default=RHO, help="robustness checks only")
    parser.add_argument("--norm", choices=["indegree", "none"], default=NORM, help="robustness checks only")
    parser.add_argument("--mbon33", choices=["punish", "reward", "drop"], default="punish",
                        help="MBON33 label check: punish (default, as labeled), reward, or drop")
    parser.add_argument("--labels", choices=["binary", "graded"], default="binary",
                        help="graded = each MBON gets reward/punishment dopamine and output weight by its PAM share")
    parser.add_argument("--pam_override", nargs="+", default=[],
                        help="replace PAM shares, e.g. MBON11=0.06 MBON33=0.285 (REPORT 4.21)")
    parser.add_argument("--inputs", choices=["original", "clean"], default="original",
                        help="clean = label fixes from LITREVIEW.md (no OA in visual, no VP/WEDPN in odor)")
    args = parser.parse_args()
    if args.check:
        args.seeds, args.trials = 1, 200
        print("CHECK MODE: 1 seed, 200 trials. Only tests that it runs; ignore the numbers.")

    seeds = range(args.seed_start, args.seed_start + args.seeds)
    print(f"Seeds {seeds.start}-{seeds.stop - 1}, overlap {args.overlap}, eta {args.eta}, rho {args.rho}, norm {args.norm}, "
          f"inputs {args.inputs}, MBON33 {args.mbon33}, labels {args.labels}, PAM override {args.pam_override or 'none'}, {args.trials} trials, {args.workers} workers")
    settings = (args.overlap, args.eta, args.rho, args.norm)
    jobs = [(s, c, args.trials, args.eval_every, settings) for s in seeds for c in CONDITIONS]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(args.inputs == "clean", args.mbon33, args.labels == "graded",
                                       tuple(args.pam_override))) as ex:
        futures = [ex.submit(run_one, j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            rows.append(f.result())
            if i % 10 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} runs done", flush=True)
    df = pd.DataFrame(rows).sort_values(["condition", "seed"])
    never = args.trials + args.eval_every
    metrics = ["auc_nonodor", "auc_odor", "speed_nonodor", "speed_odor", "final_nonodor", "final_odor",
               "auc_nonodor_good", "auc_nonodor_bad"]
    for m in ["speed_nonodor", "speed_odor"]:
        df[m + "_n"] = df[m].isna()
        df[m] = df[m].fillna(never)

    print(f"\n{args.seeds} seed(s). mean ± SD (speeds count 'never reached 0.9' as {never})")
    print(f"{'':<16}" + "".join(f"{m:>17}" for m in metrics) + "   never (non-odor/odor)")
    tab = {c: {m: df[df.condition == c][m].to_numpy(dtype=float) for m in metrics} for c in CONDITIONS}
    for c in CONDITIONS:
        sub = df[df.condition == c]
        print(f"{c:<16}" + "".join(f"{v.mean():>9.3g} ± {v.std():<6.2g}" for v in tab[c].values())
              + f"   {sub.speed_nonodor_n.sum()}/{sub.speed_odor_n.sum()}")

    if args.seeds >= 5:
        rng = np.random.default_rng(0)
        a, b = tab["connectome"]["auc_nonodor"], tab["degree_shuffle"]["auc_nonodor"]
        d = a - b
        boot = [rng.choice(d, len(d)).mean() for _ in range(10_000)]
        print("\nPRIMARY TEST (stated before the run): connectome vs degree_shuffle, auc_nonodor, p < 0.05")
        print(f"  connectome {a.mean():.3f} vs shuffle {b.mean():.3f}, difference {d.mean():+.3f} "
              f"(95% CI {np.percentile(boot, 2.5):+.3f} to {np.percentile(boot, 97.5):+.3f}), "
              f"p = {fb.paired_permutation_p(a, b, rng):.3f}, connectome better on {(d > 0).sum()}, "
              f"worse on {(d < 0).sum()} of {len(d)} seeds")
        a, b = tab["connectome"]["auc_nonodor_bad"], tab["degree_shuffle"]["auc_nonodor_bad"]
        print(f"\nSECONDARY (label-fix check): auc_nonodor_bad, connectome {a.mean():.3f} vs shuffle {b.mean():.3f}, "
              f"difference {(a - b).mean():+.3f}, p = {fb.paired_permutation_p(a, b, np.random.default_rng(1)):.3f} (pass: connectome higher, p < 0.025)")
        print("\nExploratory, connectome vs shuffle:")
        for m in metrics[1:]:
            print(f"  {m:<14} p = {fb.paired_permutation_p(tab['connectome'][m], tab['degree_shuffle'][m], rng):.3f}")

    tag = "" if settings[:3] == (0.0, 0.1, 0.01) else f"_ov{args.overlap}_eta{args.eta}_rho{args.rho}"
    tag += "" if args.norm == "indegree" else "_normnone"
    tag += "" if args.inputs == "original" else "_clean"
    tag += "" if args.mbon33 == "punish" else f"_mbon33{args.mbon33}"
    tag += "" if args.labels == "binary" else "_graded"
    tag += "" if not args.pam_override else "_pam" + "_".join(x.replace("=", "") for x in args.pam_override)
    name = "fly_brain6_check.csv" if args.check else f"fly_brain6_seeds{seeds.start}-{seeds.stop - 1}{tag}.csv"
    out = os.path.join(HERE, name)
    df.to_csv(out, index=False)
    print(f"\nAll runs saved to {out}")


if __name__ == "__main__":
    main()
