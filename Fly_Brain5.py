"""
Fly_Brain5.py - Compartment-specific learning, with a second (non-odor) input channel.

Why this model: in Fly_Brain4 the real KC->MBON wiring never beat a
degree-preserving shuffle. A shuffle keeps how many KCs each MBON hears and only
changes WHICH KCs. That can only matter if KCs carry different information and
MBONs learn different things. Fly_Brain4 had neither. This model adds both,
using only what the hemibrain shows (fetch_dan_mbon.py):

  1. Two learning signals. Each MBON is labeled by its dopamine input:
       reward MBONs (PAM share >= 0.5)       learn only from reward
       punishment MBONs (PAM share < 0.5)    learn only from punishment
     Value of an arm = reward value - punishment value.
  2. Two input channels.
       odor channel     - 66 glomeruli -> 1,759 olfactory KCs (real PN->KC wiring)
       non-odor channel - the real upstream neurons of the 168 KCs with no odor
                          input (mostly KCg-d and KCab-p), from kc_other_input.csv
     In the connectome these 168 KCs feed a few dedicated MBONs (up to 58% of an
     MBON's input; 20 MBONs get none). A shuffle spreads them thinly (max ~19%).
  3. MBON activity is normalized by each MBON's number of KC inputs (REPORT 4.10).
     Connectome and shuffle have identical numbers, so this cannot favor either.

Each KC's activity: top 5% of the KCs that the cue's channel can reach
(odor: 5% of 1,759; non-odor: 5% of 168), as in Fly_Brain4.

Task: 10 odor cues and 10 non-odor cues, presented at random. Each cue has 5 arms
with values -0.6, -0.3, 0, +0.3, +0.6 in a random order. An arm gives reward (+1)
with probability 0.2 + max(value, 0) and punishment with probability
0.2 + max(-value, 0), otherwise nothing. Every cue therefore produces both
signals, and the best arm is the one with the most reward AND least punishment.
Greedy score per cue = (value of chosen arm + 0.6) / 1.2 (1.0 = best arm, 0.5 = chance).

Conditions: connectome, degree_shuffle (new shuffle per seed, over all 1,927 KCs).

Metrics (acquisition only, 6,000 episodes, greedy score every 100):
  speed_nonodor - episodes until the greedy score on the 10 non-odor cues first reaches 0.9
  speed_odor    - same for the 10 odor cues
  final_nonodor, final_odor - greedy score at the end

Decision rule (stated before the real run, seeds 130-149, lr 0.03):
  ONE primary test: connectome vs degree_shuffle on speed_nonodor,
  two-sided paired sign-flip, p < 0.05. "Never reached 0.9" = 6,100 episodes.
  Shlok's prediction, written before the run: the real wiring helps learning.
  Everything else is exploratory.

Run:  python3.13 Fly_Brain5.py --check   (smoke test)
      python3.13 Fly_Brain5.py           (seeds 130-149)
Needs kc_mbon_adjacency.npz, pn_kc_adjacency.npz, dan_mbon.npz, kc_other_input.csv
and Fly_Brain4.py in the same folder.
"""
import os
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import Fly_Brain4 as fb

HERE = os.path.dirname(os.path.abspath(__file__))
KC_ACTIVE = 0.05
N_CUES = 10          # per channel
N_ARMS = 5
OVERLAP = 0.5
VALUES = np.array([-0.6, -0.3, 0.0, 0.3, 0.6])
CRITERION = 0.9
CONDITIONS = ["connectome", "degree_shuffle"]
_DATA = {}


# ---------------------------------------------------------------- data
def load_data(min_synapses=3, min_kc_inputs=10, clean_labels=False):
    """clean_labels=False reproduces every run up to REPORT 4.14 exactly.
    clean_labels=True applies the two label fixes from LITREVIEW.md (REPORT 4.15):
      - odor channel: drop the VP glomeruli (temperature/humidity, Marin et al. 2020)
        and the WEDPN types, so the channel is olfactory PNs only
      - visual channel: drop octopamine neurons (OA-*), which are neuromodulators,
        not sensory inputs
    In both modes the visual channel is the same 168 KCs (no PN input at all) and
    the same 50 MBONs are kept. With clean labels, 14 KCs whose only PN input was
    VP belong to neither channel: they stay wired to MBONs but no cue drives them."""
    d = np.load(os.path.join(HERE, "kc_mbon_adjacency.npz"), allow_pickle=True)
    p = np.load(os.path.join(HERE, "pn_kc_adjacency.npz"), allow_pickle=True)
    v = np.load(os.path.join(HERE, "dan_mbon.npz"), allow_pickle=True)
    o = pd.read_csv(os.path.join(HERE, "kc_other_input.csv"))
    assert (d["kc_ids"] == p["kc_ids"]).all() and (d["mbon_ids"] == v["mbon_ids"]).all()

    G = np.where(p["G"] >= min_synapses, p["G"], 0.0)              # [glomerulus, kc]
    any_pn = G.sum(0) > 0                                          # KCs with any PN input
    visual = ~any_pn                                               # the 168 non-odor (visual) KCs
    if clean_labels:
        gl = p["glomeruli"].astype(str)
        thermo = np.char.startswith(gl, "VP") | np.char.startswith(gl, "WEDPN")
        G = G[~thermo]
        o = o[~o.pre_type.str.startswith("OA-")]
    olfactory = G.sum(0) > 0
    M = d["W"] >= min_synapses                                     # [kc, mbon], all 1,927 KCs
    keep = M[any_pn].sum(0) >= min_kc_inputs                       # same 50 MBONs as Fly_Brain4
    M = M[:, keep]

    # non-odor channel: one unit per upstream cell type (untyped cells: one unit each)
    o = o[o.weight >= min_synapses].copy()
    o["unit"] = np.where(o.pre_type == "(untyped)", "body" + o.bodyId_pre.astype(str), o.pre_type)
    units = sorted(o.unit.unique())
    u_idx = {u: i for i, u in enumerate(units)}
    k_idx = {b: i for i, b in enumerate(d["kc_ids"])}
    H = np.zeros((len(units), len(d["kc_ids"])))
    for u, b, w in o.groupby(["unit", "bodyId_post"]).weight.sum().reset_index().itertuples(index=False):
        H[u_idx[u], k_idx[b]] += w
    H[:, ~visual] = 0                                              # this channel = the 168 non-odor KCs only

    reward_mbon = v["pam_share"][keep] >= 0.5
    return {"M": M.astype(np.float32), "G": G.astype(np.float32), "H": H.astype(np.float32),
            "olfactory": olfactory, "visual": visual, "reward_mbon": reward_mbon,
            "pam_share": v["pam_share"][keep],
            "mbon_names": v["mbon_instances"][keep]}


# ---------------------------------------------------------------- network
class TwoSignalMB(nn.Module):
    def __init__(self, mask, G, H, olfactory, reward_mbon):
        super().__init__()
        n_kc, n_mbon = mask.shape
        self.register_buffer("G", torch.tensor(G))                 # fixed odor wiring
        self.register_buffer("H", torch.tensor(H))                 # fixed non-odor wiring
        self.register_buffer("mask", torch.tensor(mask.T))         # [mbon, kc]
        self.register_buffer("norm", torch.tensor(n_kc / mask.sum(0), dtype=torch.float32))
        self.register_buffer("rew", torch.tensor(reward_mbon))
        self.kc_mbon_raw = nn.Parameter(torch.empty(n_mbon, n_kc).uniform_(-1.0, 1.0))
        self.read_r = nn.Linear(int(reward_mbon.sum()), N_ARMS)    # reward value per arm
        self.read_p = nn.Linear(int((~reward_mbon).sum()), N_ARMS) # punishment value per arm
        self.k_odor = max(1, int(KC_ACTIVE * olfactory.sum()))
        self.k_other = max(1, int(KC_ACTIVE * (~olfactory).sum()))

    def kc_activity(self, odor, other):
        drive = odor @ self.G + other @ self.H                     # [batch, kc]
        is_odor = odor.sum(1, keepdim=True) > 0
        k = torch.where(is_odor, self.k_odor, self.k_other)
        thresh = torch.stack([d.topk(int(kk)).values[-1] for d, kk in zip(drive, k)]).unsqueeze(1)
        active = ((drive >= thresh) & (drive > 0)).float()
        return active / active.sum(1, keepdim=True).clamp(min=1)

    def forward(self, odor, other):
        kc = self.kc_activity(odor, other)
        w = F.softplus(self.kc_mbon_raw) * self.mask
        mbon = (kc @ w.T) * self.norm                              # normalized by in-degree
        v_r = self.read_r(mbon[:, self.rew])
        v_p = self.read_p(mbon[:, ~self.rew])
        return v_r, v_p


# ---------------------------------------------------------------- task
class TwoChannelTask:
    def __init__(self, rng, n_odor_units, n_other_units):
        def cues(n_units):
            shared = rng.exponential(size=n_units)
            return np.stack([OVERLAP * shared + (1 - OVERLAP) * rng.exponential(size=n_units)
                             for _ in range(N_CUES)]).astype(np.float32)
        od, ot = cues(n_odor_units), cues(n_other_units)
        z_od, z_ot = np.zeros_like(od), np.zeros_like(ot)
        self.odor = np.concatenate([od, z_od])                     # cue i: odor part
        self.other = np.concatenate([z_ot, ot])                    # cue i: non-odor part
        self.values = np.stack([rng.permutation(VALUES) for _ in range(2 * N_CUES)])
        self.rng = rng

    def step(self, cue, arm):
        v = self.values[cue, arm]
        u = self.rng.random()
        p_r, p_p = 0.2 + max(v, 0), 0.2 + max(-v, 0)
        return (1.0, 0.0) if u < p_r else ((0.0, 1.0) if u < p_r + p_p else (0.0, 0.0))


def greedy_scores(agent, task):
    with torch.no_grad():
        v_r, v_p = agent(torch.tensor(task.odor), torch.tensor(task.other))
        choice = (v_r - v_p).argmax(1).numpy()
    s = (task.values[np.arange(2 * N_CUES), choice] + 0.6) / 1.2
    return s[:N_CUES].mean(), s[N_CUES:].mean()                    # odor, non-odor


# ---------------------------------------------------------------- one run
def init_worker():
    torch.set_num_threads(1)
    _DATA.update(load_data())


def run_one(job):
    seed, name, lr, episodes, eval_every = job
    D = _DATA
    rng = np.random.default_rng(seed)
    mask = D["M"] if name == "connectome" else fb.degree_preserving_shuffle(D["M"], rng)
    torch.manual_seed(seed)
    task = TwoChannelTask(np.random.default_rng(seed), D["G"].shape[0], D["H"].shape[0])
    agent = TwoSignalMB(mask, D["G"], D["H"], D["olfactory"], D["reward_mbon"])
    opt = torch.optim.Adam(agent.parameters(), lr=lr)
    explore = np.random.default_rng(seed + 10_000)
    odor_t, other_t = torch.tensor(task.odor), torch.tensor(task.other)
    curve = []
    for ep in range(episodes):
        c = int(explore.integers(2 * N_CUES))
        v_r, v_p = agent(odor_t[c:c + 1], other_t[c:c + 1])
        eps = max(0.1, 1.0 - ep / (0.3 * episodes))
        arm = int(explore.integers(N_ARMS)) if explore.random() < eps else int((v_r - v_p).argmax(1))
        r, p = task.step(c, arm)
        loss = (v_r[0, arm] - r) ** 2 + (v_p[0, arm] - p) ** 2     # each signal trains its own MBONs
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (ep + 1) % eval_every == 0:
            curve.append(greedy_scores(agent, task))
    curve = np.array(curve)                                        # [evals, (odor, non-odor)]

    def speed(col):
        hit = np.nonzero(curve[:, col] >= CRITERION)[0]
        return (hit[0] + 1) * eval_every if len(hit) else np.nan

    return {"seed": seed, "condition": name, "lr": lr,
            "speed_odor": speed(0), "speed_nonodor": speed(1),
            "final_odor": curve[-1, 0], "final_nonodor": curve[-1, 1]}


# ---------------------------------------------------------------- main
def describe():
    D = load_data()
    M, olf, rew = D["M"], D["olfactory"], D["reward_mbon"]
    share = M[~olf].sum(0) / M.sum(0)
    S = fb.degree_preserving_shuffle(M, np.random.default_rng(0)).astype(bool)
    share_s = S[~olf].sum(0) / S.sum(0)
    print(f"KCs: {M.shape[0]} ({olf.sum()} odor, {(~olf).sum()} non-odor). MBONs: {M.shape[1]} "
          f"({rew.sum()} reward, {(~rew).sum()} punishment). Non-odor input units: {D['H'].shape[0]}")
    print(f"Largest non-odor share of one MBON's input: connectome {share.max():.0%}, "
          f"one shuffle {share_s.max():.0%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--seed_start", type=int, default=130)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--episodes", type=int, default=6000)
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.check:
        args.seeds, args.episodes = 1, 600
        print("CHECK MODE: 1 seed, 600 episodes. Only tests that it runs; ignore the numbers.")
    describe()

    seeds = range(args.seed_start, args.seed_start + args.seeds)
    print(f"\nSeeds {seeds.start}-{seeds.stop - 1}, lr {args.lr}, {args.episodes} episodes, {args.workers} workers")
    jobs = [(s, c, args.lr, args.episodes, args.eval_every) for s in seeds for c in CONDITIONS]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as ex:
        futures = [ex.submit(run_one, j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            rows.append(f.result())
            if i % 10 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} runs done", flush=True)
    df = pd.DataFrame(rows).sort_values(["condition", "seed"])
    never = args.episodes + args.eval_every
    metrics = ["speed_nonodor", "speed_odor", "final_nonodor", "final_odor"]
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
        a, b = tab["connectome"]["speed_nonodor"], tab["degree_shuffle"]["speed_nonodor"]
        d = a - b
        boot = [rng.choice(d, len(d)).mean() for _ in range(10_000)]
        print("\nPRIMARY TEST (stated before the run): connectome vs degree_shuffle, speed_nonodor, p < 0.05")
        print(f"  connectome {a.mean():.0f} vs shuffle {b.mean():.0f} episodes, difference {d.mean():+.0f} "
              f"(95% CI {np.percentile(boot, 2.5):+.0f} to {np.percentile(boot, 97.5):+.0f}), "
              f"p = {fb.paired_permutation_p(a, b, rng):.3f}, connectome faster on {(d < 0).sum()}, "
              f"slower on {(d > 0).sum()} of {len(d)} seeds")
        print("\nExploratory, connectome vs shuffle:")
        for m in metrics[1:]:
            print(f"  {m:<14} p = {fb.paired_permutation_p(tab['connectome'][m], tab['degree_shuffle'][m], rng):.3f}")

    name = "fly_brain5_check.csv" if args.check else f"fly_brain5_seeds{seeds.start}-{seeds.stop - 1}.csv"
    out = os.path.join(HERE, name)
    df.to_csv(out, index=False)
    print(f"\nAll runs saved to {out}")


if __name__ == "__main__":
    main()
