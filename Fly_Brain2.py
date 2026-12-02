"""
Fly_Brain2.py - Connectome-constrained RL on a contextual 5-armed bandit.

Task: each trial shows one of 5 random cues (one-hot). Each cue has its own
best arm, so the agent must actually process its input to do well.

Three agents, identical except for the mask on the hidden layer:
  connectome - only connections that exist between MBONs in the hemibrain
  shuffled   - same number of connections, placed at random (density control)
  dense      - every connection allowed (no constraint)

Run:   python3 Fly_Brain2.py              (1 seed, quick check)
       python3 Fly_Brain2.py --seeds 10   (real comparison)
"""
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

N_CUES = 5
N_ARMS = 5
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "mbon_adjacency.npy")


# ---------------------------------------------------------------- connectome
def load_connectome():
    """Fetch MBON->MBON connectivity once, then reuse the saved copy."""
    if os.path.exists(CACHE):
        return np.load(CACHE)

    import neuprint as npx
    client = npx.Client(
        "neuprint.janelia.org",
        dataset="hemibrain:v1.2.1",
        token=os.environ["NEUPRINT_APPLICATION_CREDENTIALS"],
    )
    neurons, _ = npx.fetch_neurons(npx.NeuronCriteria(type="MBON.*", regex=True), client=client)
    _, conns = npx.fetch_adjacencies(neurons.bodyId.values, neurons.bodyId.values, client=client)    # neuprint gives one row per brain region; add them up per neuron pair
    conns = conns.groupby(["bodyId_pre", "bodyId_post"], as_index=False)["weight"].sum()

    ids = np.unique(np.concatenate([conns.bodyId_pre.values, conns.bodyId_post.values]))
    idx = {b: i for i, b in enumerate(ids)}
    A = np.zeros((len(ids), len(ids)))  # A[pre, post] = synapse count
    for pre, post, w in conns.itertuples(index=False):
        A[idx[pre], idx[post]] = w

    np.save(CACHE, A)
    return A


def make_masks(A, rng):
    conn = (A > 0).astype(np.float32)
    n = conn.shape[0]
    shuffled = rng.permutation(conn.flatten()).reshape(n, n)
    dense = np.ones_like(conn)
    return {"connectome": conn, "shuffled": shuffled, "dense": dense}


# ---------------------------------------------------------------- network
class MaskedLinear(nn.Module):
    """n -> n layer where only connections allowed by the mask carry signal."""

    def __init__(self, mask):
        super().__init__()
        n = mask.shape[0]
        # mask is [pre, post]; PyTorch weights are [out, in] = [post, pre]
        self.register_buffer("mask", torch.tensor(mask.T, dtype=torch.float32))
        bound = 1 / np.sqrt(n)
        self.weight = nn.Parameter(torch.empty(n, n).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.zeros(n))

    def forward(self, x):
        return x @ (self.weight * self.mask).T + self.bias


class Agent(nn.Module):
    def __init__(self, mask):
        super().__init__()
        n = mask.shape[0]
        self.inp = nn.Linear(N_CUES, n)
        self.hidden = MaskedLinear(mask)
        self.out = nn.Linear(n, N_ARMS)

    def forward(self, x):
        x = F.relu(self.inp(x))
        x = F.relu(self.hidden(x))
        return self.out(x)  # one Q-value per arm


# ---------------------------------------------------------------- task
class ContextualBandit:
    def __init__(self, rng):
        base = np.array([0.2, 0.4, 0.6, 0.75, 0.9])
        # each cue gets its own shuffled reward table, so the best arm depends on the cue
        self.p = np.stack([rng.permutation(base) for _ in range(N_CUES)])
        self.rng = rng

    def sample_cue(self):
        return int(self.rng.integers(N_CUES))

    def step(self, cue, arm):
        return float(self.rng.random() < self.p[cue, arm])


def one_hot(cue):
    x = torch.zeros(1, N_CUES)
    x[0, cue] = 1.0
    return x


# ---------------------------------------------------------------- train / evaluate
def greedy_score(agent, env):
    """No exploration, no reward noise: what would the agent pick for each cue?"""
    with torch.no_grad():
        choices = agent(torch.eye(N_CUES)).argmax(1).numpy()
    expected = env.p[np.arange(N_CUES), choices].mean()
    best = env.p.max(1).mean()
    frac_optimal = (choices == env.p.argmax(1)).mean()
    return expected / best, frac_optimal


def train(agent, env, episodes, lr, eval_every, explore_rng):
    opt = torch.optim.Adam(agent.parameters(), lr=lr)
    curve = []
    for ep in range(episodes):
        cue = env.sample_cue()
        q = agent(one_hot(cue))

        # explore a lot early, then mostly exploit
        eps = max(0.05, 1.0 - ep / (0.5 * episodes))
        if explore_rng.random() < eps:
            arm = int(explore_rng.integers(N_ARMS))
        else:
            arm = q.argmax(1).item()

        reward = env.step(cue, arm)
        loss = (q[0, arm] - reward) ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()

        if (ep + 1) % eval_every == 0:
            curve.append(greedy_score(agent, env)[0])
    return np.array(curve)


def run_seed(seed, A, episodes, lr, eval_every):
    masks = make_masks(A, np.random.default_rng(seed))
    results = {}
    for name, mask in masks.items():
        # same seed for every condition -> same task, same cue order, same starting draws
        torch.manual_seed(seed)
        env = ContextualBandit(np.random.default_rng(seed))
        agent = Agent(mask)
        curve = train(agent, env, episodes, lr, eval_every, np.random.default_rng(seed + 10_000))
        score, frac = greedy_score(agent, env)
        results[name] = {"curve": curve, "score": score, "frac": frac}
    return results


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--eval_every", type=int, default=50)
    args = parser.parse_args()

    A = load_connectome()
    conn_density = (A > 0).mean()
    print(f"Connectome: {A.shape[0]} neurons, density {conn_density:.1%}")

    all_runs = [run_seed(s, A, args.episodes, args.lr, args.eval_every) for s in range(args.seeds)]
    names = ["connectome", "shuffled", "dense"]

    print(f"\nGreedy evaluation after {args.episodes} episodes, {args.seeds} seed(s)")
    print("score = expected reward / best possible;  optimal = share of cues with the best arm")
    for name in names:
        scores = np.array([r[name]["score"] for r in all_runs])
        fracs = np.array([r[name]["frac"] for r in all_runs])
        print(f"  {name:<11} score {scores.mean():.3f} ± {scores.std():.3f}   "
              f"optimal {fracs.mean():.2f} ± {fracs.std():.2f}")

    x = np.arange(1, all_runs[0]["dense"]["curve"].size + 1) * args.eval_every
    plt.figure(figsize=(10, 6))
    for name in names:
        curves = np.stack([r[name]["curve"] for r in all_runs])
        mean, sd = curves.mean(0), curves.std(0)
        plt.plot(x, mean, label=name, linewidth=2)
        plt.fill_between(x, mean - sd, mean + sd, alpha=0.2)
    plt.xlabel("Episode")
    plt.ylabel("Greedy score (1.0 = always best arm)")
    plt.title(f"Contextual 5-armed bandit, {args.seeds} seed(s)")
    plt.legend()
    plt.grid(alpha=0.3)
    out = os.path.join(HERE, f"contextual_bandit_{args.seeds}seeds.png")
    plt.savefig(out, dpi=150)
    print(f"\nPlot saved to {out}")
    plt.show()


if __name__ == "__main__":
    main()
