# Connectome-Constrained RL Agents (Fly Brain)

**Research question:** Does connectome structure change how a reinforcement-learning agent learns, and how does that depend on task complexity?

This project builds a small neural network whose hidden-layer connections are masked by the fruit fly mushroom body connectome (FlyEM hemibrain v1.2.1, MBON neurons), then compares it with an unconstrained network of similar size on multi-armed bandit tasks.

**Status:** proof of concept. Results so far come from single runs with training (exploratory) rewards, so they are not yet evidence for any general claim. Planned fixes: multi-seed runs, greedy evaluation, shuffled-connectome and dense-mask controls, a meaningful state input, and a comparison with fly behavioral data.

## Setup

Requires Python 3.10+ (neuprint-python does not run on 3.9).

```bash
pip install -r requirements.txt
export NEUPRINT_APPLICATION_CREDENTIALS="<your neuPrint token>"
python Fly_Brain1.py
```

Get a token from your account page at https://neuprint.janelia.org. Never commit it to this repo.

## Files

- `Fly_Brain1.py`: fetches MBON connectivity, builds the constrained and unconstrained agents, trains both on a 5-arm bandit, and plots learning curves.
- `figures/`: plots from earlier runs.

## AI use

Code implementation assisted by Claude (Anthropic). Research question, experimental design, and analysis by Shlok Bharati.
