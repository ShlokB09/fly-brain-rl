# Connectome-Constrained Learning in the Fly Mushroom Body

**Question:** Does the real wiring of the fruit fly mushroom body (FlyEM hemibrain v1.2.1) change how a learning circuit learns, compared with matched controls that differ only in the wiring?

**Status:** proof of concept. Main model on the hemibrain; key result replicated on the male CNS connectome (both hemispheres), anatomy also checked in FlyWire. Every test was stated in the code before it was run, on fresh random seeds, and every result is reported, including nulls and reversals. The full write-up is [`REPORT.md`](REPORT.md) (Sections 4.1–4.25).

## Main findings (in this model)

1. **Gradient-trained networks (`Fly_Brain3`–`5`):** sparse KC→MBON wiring learned faster than dense wiring, but most of that came from dense output neurons being about 4 times more active, not from the wiring itself. The real wiring was no better than a degree-matched shuffle.
2. **Fly-like dopamine learning rule (`Fly_Brain6`):** Kenyon cell (KC)→output neuron (MBON) synapses weaken only when the KC is active and that compartment's dopamine fires, and behavior is a fixed readout. With this rule the real wiring differs from a degree-matched shuffle, but only for the ~168 **visual** Kenyon cells, which the hemibrain routes onto a few MBONs:
   - Visual learning becomes **lopsided by valence**: the real wiring helps one kind of learning (avoiding punished cues, or approaching rewarded ones) and hurts the other. Odor learning is unaffected.
   - **Which way it tips depends on the dopamine label of one output neuron, MBON33** (γ2γ3; 42% reward-type dopamine input). Labeled "punishment", the real wiring favors avoidance learning. Labeled "reward", removed, or given its hemibrain mix of dopamine inputs, it favors approach learning (Sections 4.19–4.20). With two shares corrected from the FlyWire connectome (MBON11, MBON33), the tilt toward approach learning kept its direction but shrank to about 2 points (Section 4.21). So with every data-based labeling tried, the real wiring tilts visual learning toward reward, by a small amount.
   - **Replicated in a second fly** (male CNS connectome, each hemisphere's own wiring and dopamine shares, stated in advance): punished visual cues −0.080 and −0.203, rewarded +0.039 and +0.080, p < 0.001 (Section 4.22). It also held with each wiring tuned to its own best learning rates (punished −0.070 / −0.186, rewarded +0.026 / +0.075; Section 4.23).
   - **But a placebo check (Section 4.24) shows the usual connectome-vs-shuffle p-values are too lenient:** a third of 100 random fixed wirings also "passed" them. Against those random wirings, only the male CNS right hemisphere stands out (p = 0.010); the left does not (p = 0.21), and the hemibrain effects of a few points are within the random range. A stated placebo test on the hemibrain itself also failed (p = 0.16, Section 4.25). So the tilt is clearly beyond random wiring in only 1 of the 3 hemispheres tested, and this model does not establish that the real wiring matters for visual learning.
   - With each wiring given its own best learning rates, the overall advantage of the real wiring shrinks to almost nothing (Section 4.18). What survives is the lopsidedness, not "better learning".
3. **Testable prediction:** silencing MBON33 in flies should change the balance between aversive and appetitive *visual* (color) learning, with no effect on odor learning. Genetic lines for MBON33 exist (Rubin & Aso 2024).

**Not shown:** anything about real flies (no behavioral data compared). That the valence tilt is a general property of fly wiring: it clears a placebo test in only one hemisphere (Section 4.24). FlyWire has too few KC→MBON synapses to run the model on (Section 4.22).

## Setup

Requires Python 3.10+ (neuprint-python does not run on 3.9).

```bash
pip install -r requirements.txt
export NEUPRINT_APPLICATION_CREDENTIALS="<your neuPrint token>"
python fetch_kc_mbon.py    # -> kc_mbon_adjacency.npz
python fetch_pn_kc.py      # -> pn_kc_adjacency.npz
python fetch_dan_mbon.py   # -> dan_mbon.npz, kc_other_input.csv
python Fly_Brain6.py --check
```

Get a token from your account page at https://neuprint.janelia.org. Never commit it. The `.npz` data files are not committed; the fetch scripts recreate them. Appendix A of `REPORT.md` lists the exact command and seeds for every result.

## Files

- `fetch_kc_mbon.py`, `fetch_pn_kc.py`, `fetch_dan_mbon.py`: pull KC→MBON, PN→KC and dopamine-neuron→MBON wiring, and the inputs to the non-odor (visual) KCs, from neuPrint.
- `Fly_Brain6.py`: current model (dopamine three-factor rule, classical conditioning). Options: `--inputs clean` (corrected input labels), `--labels graded` (measured dopamine shares), `--mbon33` (label check), `--eta/--rho` (learning rates).
- `fetch_flywire.py`, `flywire_vs_hemibrain.py`: FlyWire v783 inputs per hemisphere (from Zenodo, no token) and a comparison with the hemibrain.
- `fetch_malecns.py`, `fetch_malecns2.py`, `Fly_Brain7_malecns.py`, `tune7_malecns.py`, `placebo7_malecns.py`: male CNS v1.0 inputs per hemisphere (neuPrint), a wrapper that runs `Fly_Brain6` on them unchanged, per-wiring tuning, and a placebo test against 100 random fixed wirings.
- `tune6.py`: tunes learning rates separately for each wiring, then tests.
- `mechanism6.py`: why the real wiring differs (per-cue analysis).
- `Fly_Brain5.py`: gradient-trained model with reward/punishment compartments and the visual channel; also holds the shared data loader.
- `Fly_Brain3.py`, `Fly_Brain4.py`, `lr_check.py`, `dense_control.py`, `overlap_sweep.py`, `scale_check.py`: earlier gradient-trained models and controls (Sections 4.3–4.10).
- `Fly_Brain1.py`, `Fly_Brain2.py`: first proofs of concept, kept for the record.
- `REPORT.md`: full report. `LITREVIEW.md`: literature check of the model against fly biology.
- `*.csv`: per-seed results of every run; `figures/`: plots.

## AI use

AI use: code implementation assisted by Claude (Anthropic). Research question, experimental design, and analysis by Shlok Bharati.
