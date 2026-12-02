# Connectome-Constrained RL Agents (Fly Brain)

**Research question:** Does connectome structure change how a reinforcement-learning agent learns, and how does that depend on task complexity?

This project builds small neural networks whose connections are masked by the fruit fly mushroom body connectome (FlyEM hemibrain v1.2.1) and compares them with matched controls that differ only in the mask.

**Status:** proof of concept. Current model (`Fly_Brain4.py`): odor patterns over 66 real glomeruli -> real PN->KC wiring -> sparse Kenyon cell activity (top 5%) -> KC->MBON weights masked by the hemibrain -> arm values. Controls: degree-preserving shuffle of the KC->MBON wiring, and a dense (all-to-all) version. Five metrics fixed before running (acquisition score and speed, generalization to unseen odors, reversal score and speed), 20 seeds, paired permutation tests.

Result so far (`Fly_Brain3.py`, random PN->KC, 20 seeds): the real KC->MBON wiring did no better than the degree-preserving shuffle on any metric. Sparse wiring learned slightly faster than dense (p = 0.045 to 0.051), which does not survive correction for 10 tests.

## Setup

Requires Python 3.10+ (neuprint-python does not run on 3.9).

```bash
pip install -r requirements.txt
export NEUPRINT_APPLICATION_CREDENTIALS="<your neuPrint token>"
python fetch_kc_mbon.py   # saves kc_mbon_adjacency.npz
python fetch_pn_kc.py     # saves pn_kc_adjacency.npz
python Fly_Brain4.py --seeds 20
```

Get a token from your account page at https://neuprint.janelia.org. Never commit it to this repo. The `.npz` data files are not committed; the fetch scripts recreate them.

## Files

- `fetch_kc_mbon.py`: Kenyon cell -> MBON connectivity, density and compartment structure.
- `fetch_pn_kc.py`: projection neuron -> Kenyon cell connectivity grouped by glomerulus.
- `Fly_Brain4.py`: current model, real PN->KC input.
- `Fly_Brain3.py`: same model with random PN->KC input.
- `Fly_Brain2.py`: earlier MBON->MBON model on a contextual bandit (connectome, shuffled and dense masks all learned the same).
- `Fly_Brain1.py`: first proof of concept (confounded architecture, kept for the record).
- `figures/`: plots from runs.

## AI use

Code implementation assisted by Claude (Anthropic). Research question, experimental design, and analysis by Shlok Bharati.
