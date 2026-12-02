"""
dense_control.py - Is sparse KC->MBON wiring faster because it is SPARSE,
or only because it has FEWER TRAINABLE WEIGHTS?

Connectome has 22,532 trainable KC->MBON weights; dense has 87,950 (3.9x more).
This script adds two dense networks that have exactly 22,532 trainable
KC->MBON weights, and runs them next to connectome and dense.

Four conditions, identical except the KC->MBON layer
(same odors, reward tables, odor order, exploration, readout start weights):

  connectome    - real hemibrain wiring, 22,532 weights, each learns on its own
  dense         - every KC -> every MBON, 87,950 weights, each learns on its own
  dense_tied    - every KC -> every MBON, but each KC's 50 connections are split
                  at random into as many groups as that KC has connectome
                  connections (5 to 21), and each group shares ONE weight.
                  So: 22,532 trainable numbers (the same count per KC as the
                  connectome), yet every connection carries signal AND learns.
                  PRIMARY control.
  dense_frozen  - every KC -> every MBON; the 22,532 connections at the
                  connectome's positions learn, the other 65,418 stay frozen
                  at their starting values. Exploratory.

Why dense_tied is the primary control and not dense_frozen:
  A frozen weight never changes, so a gradient update for one odor touches
  exactly the same weights in dense_frozen as in connectome. Its learning is
  still sparse; it only adds a fixed, unchanging signal on top. So
  dense_frozen cannot tell "fewer weights" apart from "less interference
  between odors": both predict it learns about as fast as the connectome.
  dense_tied keeps the weight count but makes every update reach every MBON,
  as in dense.

Decision rule (stated before the real run):
  ONE primary test: connectome vs dense_tied on acq_speed, lr 0.03 for all,
  fresh seeds 60-79, two-sided paired sign-flip test, p < 0.05.
  "Never reached 0.9" counts as 3,050 episodes. Everything else is exploratory.
  p < 0.05, connectome faster -> fewer weights do NOT explain the sparse
                                  advantage; what each update touches does
  p >= 0.05                    -> the parameter-count explanation survives
                                  (not proven); look at where dense_tied sits
                                  between connectome and dense
  If connectome vs dense does not replicate on these seeds, the primary test
  has nothing to explain, and the run says that instead.

Run:  python3.13 dense_control.py --check   (1 seed, about a minute)
      python3.13 dense_control.py           (seeds 60-79, the real run)
Needs Fly_Brain4.py and both .npz files in the same folder.
"""
import io
import os
import argparse
import contextlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import Fly_Brain4 as fb

CONDITIONS = ["connectome", "dense", "dense_tied", "dense_frozen"]
METRICS = ["acq_final", "acq_speed", "generalize", "rev_final", "rev_speed"]
_DATA = {}


# ---------------------------------------------------------------- networks
class TiedDense(fb.MushroomBody):
    """Dense KC->MBON wiring whose weights are shared within groups.
    groups[mbon, kc] = index of the shared weight that connection uses."""

    def __init__(self, groups, pn_kc):
        n_kc, n_mbon = groups.shape[1], groups.shape[0]
        # Build the parent with a dense mask so the random draws (KC->MBON
        # start weights, then readout) happen in the same order as every
        # other condition: same seed -> same readout start weights.
        super().__init__(np.ones((n_kc, n_mbon), dtype=np.float32), pn_kc)
        groups = torch.tensor(groups, dtype=torch.long)
        n_params = int(groups.max()) + 1
        # Each shared weight starts at the value of the first connection in its
        # group, so starting weights come from the same distribution as elsewhere.
        first = torch.full((n_params,), -1, dtype=torch.long)
        flat = groups.flatten()
        order = torch.arange(flat.numel() - 1, -1, -1)
        first[flat[order]] = order                        # last write = first index
        start = self.kc_mbon_raw.detach().flatten()[first].clone()
        del self.kc_mbon_raw
        self.shared = nn.Parameter(start)
        self.register_buffer("groups", groups)

    def forward(self, odor):
        kc = self.kc_activity(odor)
        w = F.softplus(self.shared[self.groups])          # [mbon, kc], all connected
        return self.readout(kc @ w.T)


class FrozenDense(fb.MushroomBody):
    """Dense KC->MBON wiring; only the positions in `trainable` learn."""

    def __init__(self, trainable, pn_kc):
        super().__init__(np.ones_like(trainable), pn_kc)
        self.register_buffer("trainable", torch.tensor(trainable.T))  # [mbon, kc]
        self.register_buffer("frozen", self.kc_mbon_raw.detach().clone())

    def forward(self, odor):
        kc = self.kc_activity(odor)
        raw = self.trainable * self.kc_mbon_raw + (1 - self.trainable) * self.frozen
        return self.readout(kc @ F.softplus(raw).T)       # mask is all ones here


def tied_groups(M, rng):
    """For each KC, split its 50 MBONs into d random, near-equal groups, where d
    is that KC's number of connectome connections. Returns [mbon, kc] indices."""
    n_kc, n_mbon = M.shape
    degree = M.sum(1).astype(int)
    groups = np.empty((n_mbon, n_kc), dtype=np.int64)
    start = 0
    for kc in range(n_kc):
        d = degree[kc]
        labels = np.arange(n_mbon) % d                    # near-equal group sizes
        groups[:, kc] = start + rng.permutation(labels)
        start += d
    return groups


def build_agent(name, seed, M, pn_kc):
    if name == "connectome":
        return fb.MushroomBody(M, pn_kc)
    if name == "dense":
        return fb.MushroomBody(np.ones_like(M), pn_kc)
    if name == "dense_tied":
        return TiedDense(tied_groups(M, np.random.default_rng(seed + 20_000)), pn_kc)
    if name == "dense_frozen":
        return FrozenDense(M, pn_kc)
    raise ValueError(name)


def trainable_kc_mbon(agent):
    if isinstance(agent, TiedDense):
        return agent.shared.numel()
    if isinstance(agent, FrozenDense):
        return int(agent.trainable.sum())
    return int(agent.mask.sum())


# ---------------------------------------------------------------- one run
def init_worker():
    torch.set_num_threads(1)
    with contextlib.redirect_stdout(io.StringIO()):
        M, _, pn_kc = fb.load_data()
    _DATA["M"], _DATA["pn_kc"] = M, pn_kc


def run_one(job):
    """One seed, one condition. Same procedure as Fly_Brain4.run_seed / lr_check.run_one."""
    seed, name, lr, episodes, eval_every = job
    M, pn_kc = _DATA["M"], _DATA["pn_kc"]
    torch.manual_seed(seed)
    task = fb.OdorTask(np.random.default_rng(seed))
    agent = build_agent(name, seed, M, pn_kc)
    opt = torch.optim.Adam(agent.parameters(), lr=lr)
    explore = np.random.default_rng(seed + 10_000)
    acq = fb.run_phase(agent, opt, task, episodes, eval_every, explore,
                       lambda ep: max(0.1, 1.0 - ep / (0.3 * episodes)))
    gen = fb.generalization_score(agent, task)
    task.reverse()
    rev = fb.run_phase(agent, opt, task, episodes, eval_every, explore, lambda ep: 0.1)
    return {"seed": seed, "condition": name, "lr": lr,
            "trainable_kc_mbon": trainable_kc_mbon(agent),
            "acq_final": acq[-1], "acq_speed": fb.episodes_to_criterion(acq, eval_every),
            "generalize": gen,
            "rev_final": rev[-1], "rev_speed": fb.episodes_to_criterion(rev, eval_every)}


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="1 seed, 600 episodes, sanity check only")
    parser.add_argument("--seed_start", type=int, default=60)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--episodes", type=int, default=3000, help="per phase")
    parser.add_argument("--eval_every", type=int, default=50)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.check:
        args.seeds, args.episodes = 1, 600
        print("CHECK MODE: 1 seed, 600 episodes. Too short to reach 0.9; this only tests that it runs.")

    seeds = range(args.seed_start, args.seed_start + args.seeds)
    print(f"Seeds {seeds.start}-{seeds.stop - 1}, lr {args.lr}, {args.episodes} episodes per phase, "
          f"{args.workers} workers")
    jobs = [(s, c, args.lr, args.episodes, args.eval_every) for s in seeds for c in CONDITIONS]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as ex:
        futures = [ex.submit(run_one, j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            rows.append(f.result())
            if i % 10 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} runs done", flush=True)
    df = pd.DataFrame(rows).sort_values(["condition", "seed"])
    # "Never reached 0.9" counts as one evaluation past the end: slower than any
    # hit, and the seed stays in the paired test instead of being dropped.
    never = args.episodes + args.eval_every
    for m in ["acq_speed", "rev_speed"]:
        df[m + "_or_never"] = df[m].fillna(never)

    print("\nTrainable KC->MBON weights:",
          {c: int(df[df.condition == c].trainable_kc_mbon.iloc[0]) for c in CONDITIONS})
    print(f"\n{args.seeds} seed(s). mean ± SD (speeds count 'never reached 0.9' as {never})")
    print(f"{'':<14}" + "".join(f"{m:>17}" for m in METRICS))
    cols = {m: m + "_or_never" if m.endswith("speed") else m for m in METRICS}
    table = {c: {m: df[df.condition == c][cols[m]].to_numpy(dtype=float) for m in METRICS}
             for c in CONDITIONS}
    for c in CONDITIONS:
        cells = [f"{np.mean(v):>8.3g} ± {np.std(v):<6.2g}" for v in table[c].values()]
        n_never = df[df.condition == c].acq_speed.isna().sum()
        print(f"{c:<14}" + "".join(cells) + f"   ({n_never} never reached 0.9 in acquisition)")

    if args.seeds >= 5:
        rng = np.random.default_rng(0)
        a, b = table["connectome"]["acq_speed"], table["dense_tied"]["acq_speed"]
        print("\nPRIMARY TEST (stated before the run): connectome vs dense_tied, acq_speed, p < 0.05")
        print(f"  connectome {a.mean():.0f} vs dense_tied {b.mean():.0f} episodes, "
              f"p = {fb.paired_permutation_p(a, b, rng):.3f}, "
              f"connectome faster on {(a < b).sum()}, tied on {(a == b).sum()}, "
              f"slower on {(a > b).sum()} of {args.seeds} seeds")
        print("\nEverything below is exploratory. Paired p-values per metric:")
        print(f"{'':<30}" + "".join(f"{m:>12}" for m in METRICS))
        for x, y in [("connectome", "dense"), ("dense_tied", "dense"), ("connectome", "dense_frozen")]:
            ps = [fb.paired_permutation_p(table[x][m], table[y][m], rng) for m in METRICS]
            print(f"  {x + ' vs ' + y:<28}" + "".join(f"{p:>12.3f}" for p in ps))

    name = "dense_control_check.csv" if args.check else f"dense_control_seeds{seeds.start}-{seeds.stop - 1}.csv"
    out = os.path.join(fb.HERE, name)
    df.to_csv(out, index=False)
    print(f"\nAll runs saved to {out}")


if __name__ == "__main__":
    main()
