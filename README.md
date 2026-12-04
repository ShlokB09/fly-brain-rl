# Does the fruit fly's real wiring change how a learning circuit learns?

A computational study of the *Drosophila* mushroom body, the brain region where flies learn which odors and colors predict reward or punishment. I built learning models whose Kenyon cell (KC) → mushroom body output neuron (MBON) connections come from electron-microscopy connectomes, then compared the real wiring with controls that differ **only** in the wiring.

**Status:** finished proof of concept, done out of curiosity. Every test was written into the code and committed *before* it was run, on fresh random seeds, and every result is reported, including the nulls and the reversals. Full write-up: [`REPORT.md`](REPORT.md) (Sections 4.1–4.26). Literature check: [`LITREVIEW.md`](LITREVIEW.md).

## Headline result

**1. The anatomy replicates across five hemispheres from three connectomes.** The ~145–170 *visual* KCs per hemisphere (KCγd, KCαβp) send their output to the same few MBONs in the hemibrain, FlyWire (left/right) and the male CNS (left/right). Share of each MBON's KC input that comes from visual KCs:

| MBON | Hemibrain | FlyWire L / R | Male CNS L / R |
|---|---|---|---|
| MBON27 | 82% | 66 / 62% | 80 / 88% |
| MBON19 | 49% | 57 / 49% | 53 / 37% |
| MBON33 | 56% | 38 / 43% | 52 / 57% |
| MBON35 | 37% | 26 / 21% | 36 / 33% |

Most other MBONs get under 15% of their KC input from visual KCs. This concentration was already known (Li et al. 2020; Rubin & Aso 2024); the new part is checking it in FlyWire and the male CNS (REPORT 4.22).

**2. Whether that wiring changes learning is mostly *not* supported.** With a fly-like dopamine learning rule, the real wiring makes visual learning lopsided by valence: worse at avoiding punished visual cues, better at approaching rewarded ones. Compared with a degree-matched shuffle, this replicated in the male CNS with p < 0.001 in both hemispheres. But a placebo test showed that comparison is too lenient: about a third of 100 *random* fixed wirings "pass" it too. Against those 100 random wirings, the real wiring stands out in **only 1 of 3 hemispheres** (male CNS right, p = 0.010). The hemibrain (p = 0.16) and male CNS left (p = 0.21) are within the random range (REPORT 4.24–4.25). The project's largest early effect, +0.17 on punished visual cues in the hemibrain with the original binary dopamine labels, also falls within the random range (p = 0.53, REPORT 4.26). Across random wirings, better punished learning goes with worse rewarded learning, so the valence trade-off itself shows up in random fixed wirings too (correlation −0.57); it is not special to the real one. An after-the-fact check with a less noisy statistic (exploratory, REPORT 4.26) leaves these conclusions unchanged but puts the male CNS left hemisphere at the edge (p = 0.05) rather than clearly null.

![Real wiring vs 100 random wirings](figures/placebo_punished_visual.png)

**Conclusion:** in this model, the real KC→MBON wiring does not change visual learning in a way that a random wiring with the same number of connections per neuron would not, except in one hemisphere. That is not evidence about real flies: no fly behavior was compared.

## Nulls and reversals (read these first)

| What was tested | Result | REPORT |
|---|---|---|
| Real wiring vs degree-matched shuffle, gradient-trained agents | No difference on any measure in 4 runs | 4.3–4.6 |
| Sparse wiring learns faster than dense | True, but ~76% of the gap is an activity-scale artifact (dense MBONs are ~4× more active) | 4.8, 4.10 |
| Sparse advantage comes from less interference between odors | Not supported (slope p = 0.37) | 4.9 |
| Real wiring slows non-odor learning (gradient model) | Missed the threshold twice (p = 0.056, 0.057) | 4.11 |
| Real wiring learns visual cues *better* (dopamine rule) | Shrank from +0.04 to +0.007 when each wiring got its own best learning rates | 4.17–4.18 |
| Real wiring favors avoidance learning | Reversed when MBON33's dopamine label was corrected; it depended on one neuron's label | 4.19–4.21 |
| Real wiring beats 100 random fixed wirings | Failed in 2 of 3 hemispheres | 4.24–4.25 |
| Original hemibrain effect (+0.17 punished, binary labels) beats random wirings | Failed (p = 0.53); random wirings vary much more at that learning rate | 4.26 |

## Reproduce

Python 3.13 (anything 3.10+ works; neuprint-python does not run on 3.9). Get a neuPrint token from your account page at https://neuprint.janelia.org and keep it in an environment variable, never in a file.

```bash
pip install -r requirements.txt
export NEUPRINT_APPLICATION_CREDENTIALS="<your neuPrint token>"

# Hemibrain v1.2.1 wiring (neuPrint) -> .npz files, not committed
python3.13 fetch_kc_mbon.py && python3.13 fetch_pn_kc.py && python3.13 fetch_dan_mbon.py
# Male CNS v1.0 wiring (neuPrint) -> malecns/<side>/
python3.13 fetch_malecns.py && python3.13 fetch_malecns2.py

# Headline placebo tests (REPORT 4.24-4.26), then the figure above
python3.13 placebo7_malecns.py --side left  --seed_start 6000
python3.13 placebo7_malecns.py --side right --seed_start 6100
python3.13 placebo7_malecns.py --dataset hemibrain --seed_start 6200
python3.13 placebo7_malecns.py --dataset hemibrain --labels binary --eta 0.1 --rho 0.01 --seed_start 6300
python3.13 plot_placebo.py
```

FlyWire anatomy (REPORT 4.22, no token): download `proofread_connections_783.feather` (Zenodo 10676866) and the `flywire_annotations` neuron TSV into `flywire/data/`, then run `fetch_flywire.py` and `flywire_vs_hemibrain.py`. REPORT Appendix A lists the exact command and seeds for every section. The per-seed results behind every number in REPORT are the committed `*.csv` files, so the statistics can be rechecked without rerunning anything.

## Files

- `Fly_Brain6.py`: main model (dopamine-gated three-factor learning rule, classical conditioning, odor and visual KCs). `Fly_Brain7_malecns.py` runs it unchanged on the male CNS.
- `tune6.py`, `tune7_malecns.py`: per-wiring learning-rate tuning. `placebo7_malecns.py`: placebo test against 100 random fixed wirings. `mechanism6.py`: per-cue analysis.
- `fetch_*.py`: pull wiring from neuPrint (hemibrain, male CNS) or FlyWire files. `flywire_vs_hemibrain.py`: anatomy comparison.
- `Fly_Brain1.py`–`Fly_Brain5.py`, `lr_check.py`, `dense_control.py`, `overlap_sweep.py`, `scale_check.py`: earlier gradient-trained models and controls (REPORT 4.1–4.11).
- `*.csv`: per-seed results. `*_log.txt`: fetch logs. `figures/`: plots.

## AI use

AI use: code implementation assisted by Claude (Anthropic). Research question, experimental design, and analysis by Shlok Bharati.
