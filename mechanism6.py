"""
mechanism6.py - Why does the real wiring learn non-odor cues better under the
dopamine rule (REPORT 4.12)? Descriptive analysis on the test seeds 190-289.

For every non-odor cue, in connectome and shuffle:
  own    - how far ONE correct dopamine pairing (reward for a good cue,
           punishment for a bad one) moves that cue's approach drive the right way
  cross  - how far the same pairing pushes the opposite-valence cues the WRONG way
  reach  - how many reward / punishment MBONs the cue's active KCs reach
  correct- whether the fully trained circuit (2,000 trials) treats the cue correctly
Results are split by good (rewarded) and bad (punished) cues.

Run:  python3.13 mechanism6.py      (about 2 minutes)
"""
import numpy as np
import pandas as pd
import Fly_Brain4 as fb
import Fly_Brain5 as fb5
import Fly_Brain6 as f6

D = fb5.load_data()
N = f6.N_CUES
rows = []
for seed in range(190, 290):
    rng = np.random.default_rng(seed)
    masks = {"connectome": D["M"], "degree_shuffle": fb.degree_preserving_shuffle(D["M"], rng)}
    for name, mask in masks.items():
        new = lambda: f6.DopamineMB(mask, D["G"], D["H"], D["olfactory"], D["reward_mbon"])
        task = f6.Conditioning(np.random.default_rng(seed), D["G"].shape[0], D["H"].shape[0])
        agent = new()
        act = [agent.kc_activity(task.odor[c], task.other[c]) for c in range(2 * N)]
        naive = np.array([agent.approach_drive(a) for a in act])
        one = {}
        for c in range(N, 2 * N):
            t = new()
            t.learn(act[c], task.good[c], not task.good[c])
            d = np.array([t.approach_drive(a) for a in act]) - naive
            sign = 1 if task.good[c] else -1
            opp = [o for o in range(N, 2 * N) if task.good[o] != task.good[c]]
            one[c] = (sign * d[c], np.mean([sign * d[o] for o in opp]))
        order = np.random.default_rng(seed + 10_000)          # same training as Fly_Brain6
        for _ in range(2000):
            c = int(order.integers(2 * N))
            r, p = task.outcome(c)
            agent.learn(act[c], r, p)
        final = np.array([agent.approach_drive(a) for a in act])
        for c in range(N, 2 * N):
            hit = agent.mask[:, act[c]].sum(1) > 0
            rows.append({"seed": seed, "condition": name,
                         "cue": "good (rewarded)" if task.good[c] else "bad (punished)",
                         "correct": float((final[c] > naive[c]) == task.good[c]),
                         "own": one[c][0], "cross": one[c][1],
                         "reach_reward": (hit & agent.rew).sum(), "reach_punish": (hit & ~agent.rew).sum()})
df = pd.DataFrame(rows)
pd.set_option("display.width", 160)
print("Non-odor cues, mean over 100 seeds x 5 cues per valence:")
print(df.groupby(["cue", "condition"])[["correct", "own", "cross", "reach_reward", "reach_punish"]].mean().round(3).to_string())
df.to_csv("mechanism6_seeds190-289.csv", index=False)
print("\nSaved mechanism6_seeds190-289.csv")
