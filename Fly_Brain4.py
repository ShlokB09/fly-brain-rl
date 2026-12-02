"""
Fly_Brain4.py - Kenyon cell -> MBON circuit with REAL odor input wiring.

Same as Fly_Brain3.py except:
  - odors are patterns over the hemibrain's 66 glomeruli, not 50 made-up PNs
  - PN->KC wiring is the real hemibrain wiring (synapse counts, >= 3 synapses)
  - KCs with no olfactory input (mostly visual KCg-d and KCab-p) are dropped
    from every condition, so the shuffle can't hand MBONs silent inputs

Circuit (modeled on the fly mushroom body):
  odor (activity of N_PN projection neurons)
    -> fixed PN->KC wiring from the hemibrain (each KC gets ~5-7 glomeruli)
    -> only the top 5% most-driven KCs stay active (APL inhibition)
    -> KC->MBON weights: the ONLY place the mask applies, and where most
       learning happens (dopamine-gated plasticity in the real fly)
    -> MBON->arm readout (same in every condition)

Three conditions, identical except for the KC->MBON mask:
  connectome     - real hemibrain synapses (>= 3 synapses counts as a connection)
  degree_shuffle - same number of connections per KC and per MBON, rewired at
                   random. Tests whether WHICH KCs connect matters, not just HOW MANY.
  dense          - every KC connects to every MBON. Tests whether sparsity matters.

Task: N_ODORS overlapping odors, each with its own reward table over N_ARMS.
  Phase 1 (acquisition): learn the best arm for each odor.
  Generalization test (end of phase 1): noisy versions of the odors the agent
      never saw; scored against the original odor's table.
  Phase 2 (reversal): every reward table flips (best arm becomes worst).

Metrics (decided before the real run):
  acq_final  - greedy score at end of acquisition (1.0 = best arm for every odor)
  acq_speed  - episodes until greedy score first reaches 0.9
  generalize - greedy score on the unseen noisy odors
  rev_final  - greedy score at end of reversal
  rev_speed  - episodes after the flip until greedy score first reaches 0.9

Run:  python3.13 Fly_Brain4.py               (1 seed, quick check)
      python3.13 Fly_Brain4.py --seeds 20    (real comparison)
Needs kc_mbon_adjacency.npz and pn_kc_adjacency.npz in the same folder.
"""
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
N_PN = None          # set from the data: number of glomeruli
KC_ACTIVE = 0.05     # share of KCs left active after APL inhibition
N_ODORS = 10
N_ARMS = 5
OVERLAP = 0.5        # how much all odors share (0 = unrelated, 1 = identical)
TEST_NOISE = 0.3     # how different the generalization odors are
CRITERION = 0.9
CONDITIONS = ["connectome", "degree_shuffle", "dense"]


# ---------------------------------------------------------------- connectome
def load_data(min_synapses=3, min_kc_inputs=10):
    global N_PN
    d = np.load(os.path.join(HERE, "kc_mbon_adjacency.npz"), allow_pickle=True)
    p = np.load(os.path.join(HERE, "pn_kc_adjacency.npz"), allow_pickle=True)
    assert (d["kc_ids"] == p["kc_ids"]).all(), "KC order differs between the two files"

    G = np.where(p["G"] >= min_synapses, p["G"], 0.0)  # [glomerulus, kc] synapse counts
    olfactory = G.sum(0) > 0                            # drop KCs with no odor input
    G = G[:, olfactory]
    M = d["W"][olfactory] >= min_synapses               # [kc, mbon]
    keep = M.sum(0) >= min_kc_inputs                    # drop MBONs the hemibrain cut off
    N_PN = G.shape[0]
    print(f"Dropped {(~olfactory).sum()} KCs with no olfactory input")
    return M[:, keep].astype(np.float32), d["mbon_types"][keep], G.astype(np.float32)


def degree_preserving_shuffle(M, rng, swaps_per_edge=10):
    """Rewire edges in pairs: (a->b, c->d) becomes (a->d, c->b).
    Every KC and every MBON keeps exactly its number of connections."""
    M = M.astype(bool).copy()
    kc, mb = np.nonzero(M)
    n_edges = len(kc)
    for _ in range(swaps_per_edge * n_edges):
        i, j = rng.integers(n_edges, size=2)
        a, b, c, d = kc[i], mb[i], kc[j], mb[j]
        if b == d or a == c or M[a, d] or M[c, b]:
            continue  # swap would create a duplicate or do nothing
        M[a, b] = M[c, d] = False
        M[a, d] = M[c, b] = True
        mb[i], mb[j] = d, b
    return M.astype(np.float32)


# ---------------------------------------------------------------- network
class MushroomBody(nn.Module):
    def __init__(self, mask, pn_kc):
        super().__init__()
        n_kc, n_mbon = mask.shape
        self.register_buffer("pn_kc", torch.tensor(pn_kc))           # fixed, not learned
        self.register_buffer("mask", torch.tensor(mask.T))           # [mbon, kc]
        # KC->MBON synapses are excitatory, so weights stay positive (softplus below).
        # Learning can still weaken them toward zero, like dopamine-driven depression.
        self.kc_mbon_raw = nn.Parameter(torch.empty(n_mbon, n_kc).uniform_(-1.0, 1.0))
        self.readout = nn.Linear(n_mbon, N_ARMS)
        self.k = max(1, int(KC_ACTIVE * n_kc))

    def kc_activity(self, odor):
        drive = odor @ self.pn_kc                                    # [batch, kc]
        thresh = drive.topk(self.k, dim=1).values[:, -1:]
        active = (drive >= thresh).float()                           # top 5% fire
        return active / self.k                                       # keep total input size fixed

    def forward(self, odor):
        kc = self.kc_activity(odor)
        w = F.softplus(self.kc_mbon_raw) * self.mask
        mbon = kc @ w.T                                              # always >= 0, never "dead"
        return self.readout(mbon)                                    # one value per arm


# ---------------------------------------------------------------- task
class OdorTask:
    def __init__(self, rng):
        shared = rng.exponential(size=N_PN)
        self.odors = np.stack([OVERLAP * shared + (1 - OVERLAP) * rng.exponential(size=N_PN)
                               for _ in range(N_ODORS)]).astype(np.float32)
        base = np.linspace(0.1, 0.9, N_ARMS)
        self.p = np.stack([rng.permutation(base) for _ in range(N_ODORS)])
        # 5 noisy variants of each odor, never trained on
        noise = rng.exponential(size=(5, N_ODORS, N_PN))
        self.test_odors = ((1 - TEST_NOISE) * self.odors + TEST_NOISE * noise).astype(np.float32)
        self.rng = rng

    def reverse(self):
        self.p = 1.0 - self.p   # with base 0.1..0.9 this maps best <-> worst exactly

    def step(self, odor, arm):
        return float(self.rng.random() < self.p[odor, arm])


def greedy_score(agent, task, odors=None):
    """No exploration: expected reward of the agent's top choice / best possible."""
    odors = task.odors if odors is None else odors
    with torch.no_grad():
        choice = agent(torch.tensor(odors)).argmax(1).numpy()
    return task.p[np.arange(N_ODORS), choice].mean() / task.p.max(1).mean()


def generalization_score(agent, task):
    return np.mean([greedy_score(agent, task, v) for v in task.test_odors])


# ---------------------------------------------------------------- train
def run_phase(agent, opt, task, episodes, eval_every, rng, eps_fn):
    curve = []
    for ep in range(episodes):
        o = int(rng.integers(N_ODORS))
        q = agent(torch.tensor(task.odors[o:o + 1]))
        arm = int(rng.integers(N_ARMS)) if rng.random() < eps_fn(ep) else q.argmax(1).item()
        loss = (q[0, arm] - task.step(o, arm)) ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (ep + 1) % eval_every == 0:
            curve.append(greedy_score(agent, task))
    return np.array(curve)


def episodes_to_criterion(curve, eval_every):
    hit = np.nonzero(curve >= CRITERION)[0]
    return (hit[0] + 1) * eval_every if len(hit) else np.nan


def run_seed(seed, M, pn_kc, args):
    rng = np.random.default_rng(seed)
    masks = {"connectome": M,
             "degree_shuffle": degree_preserving_shuffle(M, rng),
             "dense": np.ones_like(M)}

    out = {}
    for name in CONDITIONS:
        # same seed -> same odors, reward tables, odor order and starting weights
        torch.manual_seed(seed)
        task = OdorTask(np.random.default_rng(seed))
        agent = MushroomBody(masks[name], pn_kc)
        opt = torch.optim.Adam(agent.parameters(), lr=args.lr)
        explore = np.random.default_rng(seed + 10_000)

        acq = run_phase(agent, opt, task, args.episodes, args.eval_every, explore,
                        lambda ep: max(0.1, 1.0 - ep / (0.3 * args.episodes)))
        gen = generalization_score(agent, task)
        task.reverse()
        rev = run_phase(agent, opt, task, args.episodes, args.eval_every, explore,
                        lambda ep: 0.1)
        out[name] = {"curve": np.concatenate([acq, rev]),
                     "acq_final": acq[-1], "acq_speed": episodes_to_criterion(acq, args.eval_every),
                     "generalize": gen,
                     "rev_final": rev[-1], "rev_speed": episodes_to_criterion(rev, args.eval_every)}
    return out


# ---------------------------------------------------------------- stats
def paired_permutation_p(a, b, rng, n=10_000):
    """Two-sided paired test: how often does randomly flipping the sign of each
    seed's difference give a mean difference at least as big as the real one?"""
    d = a - b
    d = d[~np.isnan(d)]
    if len(d) < 5:
        return np.nan
    flips = rng.choice([-1, 1], size=(n, len(d)))
    return float((np.abs((flips * d).mean(1)) >= abs(d.mean())).mean())


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=3000, help="per phase")
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--eval_every", type=int, default=50)
    args = parser.parse_args()

    M, mbon_types, pn_kc = load_data()
    print(f"Odor input: {N_PN} glomeruli. KC->MBON mask: {M.shape[0]} KCs x {M.shape[1]} MBONs "
          f"({len(set(mbon_types))} types), density {M.mean():.1%}")

    runs = []
    for s in range(args.seeds):
        runs.append(run_seed(s, M, pn_kc, args))
        print(f"  seed {s + 1}/{args.seeds} done")

    metrics = ["acq_final", "acq_speed", "generalize", "rev_final", "rev_speed"]
    print(f"\n{args.seeds} seed(s), {args.episodes} episodes per phase. mean ± SD")
    print(f"{'':<16}" + "".join(f"{m:>17}" for m in metrics))
    table = {c: {m: np.array([r[c][m] for r in runs], dtype=float) for m in metrics} for c in CONDITIONS}
    for c in CONDITIONS:
        cells = []
        for m in metrics:
            v = table[c][m]
            cells.append(f"{np.nanmean(v):>8.3g} ± {np.nanstd(v):<6.2g}" if np.isfinite(v).any() else f"{'never':>17}")
        print(f"{c:<16}" + "".join(cells))

    if args.seeds >= 5:
        rng = np.random.default_rng(0)
        print("\nPaired p-values, connectome vs each control (one test per metric):")
        for ctrl in ["degree_shuffle", "dense"]:
            ps = [paired_permutation_p(table["connectome"][m], table[ctrl][m], rng) for m in metrics]
            print(f"  vs {ctrl:<14}" + "".join(f"{p:>12.3f}" for p in ps))

    n_acq = args.episodes // args.eval_every
    x = np.arange(1, 2 * n_acq + 1) * args.eval_every
    plt.figure(figsize=(10, 6))
    for c in CONDITIONS:
        curves = np.stack([r[c]["curve"] for r in runs])
        mean, sd = curves.mean(0), curves.std(0)
        plt.plot(x, mean, label=c, linewidth=2)
        plt.fill_between(x, mean - sd, mean + sd, alpha=0.2)
    plt.axvline(args.episodes, color="gray", linestyle="--", label="reversal")
    plt.xlabel("Episode")
    plt.ylabel("Greedy score (1.0 = best arm for every odor)")
    plt.title(f"KC->MBON circuit, real PN->KC input, {N_ODORS} odors, {args.seeds} seed(s)")
    plt.legend()
    plt.grid(alpha=0.3)
    path = os.path.join(HERE, f"kc_mbon_realPN_{args.seeds}seeds.png")
    plt.savefig(path, dpi=150)
    print(f"\nPlot saved to {path}")
    plt.show()


if __name__ == "__main__":
    main()
