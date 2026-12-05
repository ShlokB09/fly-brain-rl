# Does the fruit fly's real wiring change how a learning circuit learns?

A computational study of the *Drosophila* mushroom body, the brain region where flies learn which odors and colors predict reward or punishment. I built learning models whose Kenyon cell (KC) → mushroom body output neuron (MBON) connections come from electron-microscopy connectomes, then compared the real wiring with controls that differ **only** in the wiring.

**Status:** finished proof of concept, done out of curiosity. Every test was written into the code and committed *before* it was run, on fresh random seeds, and every result is reported, including the nulls and the reversals. Full write-up: [`REPORT.md`](REPORT.md) (Sections 4.1–4.36). Literature check: [`LITREVIEW.md`](LITREVIEW.md).

## Headline result

**1. The anatomy replicates across five hemispheres from three connectomes.** The ~145–170 *visual* KCs per hemisphere (KCγd, KCαβp) send their output to the same few MBONs in the hemibrain, FlyWire (left/right) and the male CNS (left/right). Share of each MBON's KC input that comes from visual KCs:

| MBON | Hemibrain | FlyWire L / R | Male CNS L / R |
|---|---|---|---|
| MBON27 | 82% | 66 / 62% | 80 / 88% |
| MBON19 | 49% | 57 / 49% | 53 / 37% |
| MBON33 | 56% | 38 / 43% | 52 / 57% |
| MBON35 | 37% | 26 / 21% | 36 / 33% |

Most other MBONs get under 15% of their KC input from visual KCs. This concentration was already known (Li et al. 2020; Rubin & Aso 2024); the new part is checking it in FlyWire and the male CNS (REPORT 4.22).

**2. In one fly, the real wiring makes learning from punished visual cues worse than random wiring does. In two other flies, it does not.** With a fly-like dopamine learning rule, the real wiring learns to avoid punished visual cues worse than a degree-matched shuffle does. In the male CNS this held in both hemispheres (p < 0.001). But a placebo test showed that comparison is too lenient: about a third of 100 *random* fixed wirings "pass" it too. So the real test is against those 100 random wirings with the same number of connections per neuron:

| Hemisphere | Punished visual cues vs 100 random wirings | REPORT |
|---|---|---|
| Male CNS right | worse than all 100, p = 0.010 | 4.24 |
| Male CNS left | worse than 98 of 100, p = 0.030 (second stated test; the first, with a noisier statistic, gave p = 0.21) | 4.24, 4.27 |
| Hemibrain, data-based dopamine labels | within the random range, p = 0.16 | 4.25 |
| Hemibrain, original binary labels (the early +0.17 effect) | within the random range, p = 0.53 | 4.26 |
| Male CNS left / right vs 100 shuffles *within* each KC type | not beaten: p = 0.059 / 0.33 | 4.28 |
| FlyWire left / right (≥ 2 synapses) vs 100 random wirings | within the random range, p = 0.069 / 0.70 | 4.29 |
| Male CNS left / right with FlyWire's MBON33 dopamine label | left within range (p = 0.11), right still worse than all 100 (p = 0.010) | 4.30 |

The deficit beats random wiring in **2 of 5 hemispheres, both in the one male fly**; the two female connectomes (hemibrain, FlyWire) do not show it. Part of that difference is one dopamine label: giving the male CNS FlyWire's MBON33 label shrinks the effect by about a third, and only the right hemisphere still passes. The matching *gain* on rewarded visual cues is not beyond random wiring in any of them (male CNS left p = 0.47). Across random wirings, better punished learning goes with worse rewarded learning (correlation −0.57), so a valence trade-off by itself is not special to the real wiring. And when the random wirings keep the cell-type pattern (each KC type keeps its MBON targets, only individual cells are shuffled), the real wiring no longer stands out: the effect comes from the known type-level routing, not from which individual cell connects where. And it runs through one output neuron: removing MBON27, the reward-side MBON with the most visual-KC input, removes the deficit in both male hemispheres (REPORT 4.32–4.33).

![Real wiring vs 100 random wirings](figures/placebo_punished_visual.png)

**Conclusion:** in this model, the male CNS wiring makes punished visual cues harder to learn than almost any random wiring with the same number of connections per neuron, in both hemispheres. That comes from the known cell-type routing of visual KCs (shuffling within KC types removes it, REPORT 4.28), not from cell-level wiring. Caveats: it is one fly (the hemibrain and FlyWire do not show it), the left hemisphere needed a second test with a cleaner statistic to pass, and the plot above shows the earlier statistic. The one comparison with fly behavior (KC silencing, Vogt et al. 2014; REPORT 4.36) matches for rewarded visual memory but not for punished visual memory, the cues this result is about.

## Nulls and reversals (read these first)

| What was tested | Result | REPORT |
|---|---|---|
| Real wiring vs degree-matched shuffle, gradient-trained agents | No difference on any measure in 4 runs | 4.3–4.6 |
| Sparse wiring learns faster than dense | True, but ~76% of the gap is an activity-scale artifact (dense MBONs are ~4× more active) | 4.8, 4.10 |
| Sparse advantage comes from less interference between odors | Not supported (slope p = 0.37) | 4.9 |
| Real wiring slows non-odor learning (gradient model) | Missed the threshold twice (p = 0.056, 0.057) | 4.11 |
| Real wiring learns visual cues *better* (dopamine rule) | Shrank from +0.04 to +0.007 when each wiring got its own best learning rates | 4.17–4.18 |
| Real wiring favors avoidance learning | Reversed when MBON33's dopamine label was corrected; it depended on one neuron's label | 4.19–4.21 |
| Real wiring beats 100 random fixed wirings (first statistic, 20 seeds) | Failed in 2 of 3 hemispheres; the male CNS left later passed with 60 seeds and a cleaner statistic | 4.24–4.25, 4.27 |
| Real wiring's gain on rewarded visual cues beats random wirings | Not in any hemisphere tested | 4.24–4.27 |
| Real wiring beats shuffles that keep the KC-type pattern | Not in either male CNS hemisphere (p = 0.059, 0.33) | 4.28 |
| A third fly (FlyWire) shows the punished-cue deficit beyond random wiring | Not in either hemisphere (p = 0.069, 0.70) | 4.29 |
| Male CNS left keeps its deficit with a female-like MBON33 label | No (p = 0.11); the right does (p = 0.010) | 4.30 |
| The right hemisphere's missing MBON02 explains why it stands out | Not mainly: removing MBON02 from the left closes only about a fifth of the left–right gap | 4.31 |
| Which output neuron carries the deficit | MBON27 (reward side, most visual-KC input): removing it puts both male hemispheres back in the random range (search, then stated test on fresh seeds) | 4.32–4.33 |
| MBON27 matters because its input is mostly visual | No: diluting it with odor inputs leaves the male deficit intact, and making the hemibrain's MBON27 male-like does not create one | 4.34–4.35 |
| The model matches fly KC-silencing data (Vogt et al., 2014) | Rewarded visual memory needs γ KCs, as in flies; punished visual memory leans on α/β KCs (KCαβp), which flies do not need. 4 of 6 checks in all five hemispheres | 4.36 |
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

# Headline placebo tests (REPORT 4.24-4.31), then the figure above
python3.13 placebo7_malecns.py --side left  --seed_start 6000
python3.13 placebo7_malecns.py --side right --seed_start 6100
python3.13 placebo7_malecns.py --dataset hemibrain --seed_start 6200
python3.13 placebo7_malecns.py --dataset hemibrain --labels binary --eta 0.1 --rho 0.01 --seed_start 6300
python3.13 placebo7_malecns.py --side left --stat own --n_seeds 60 --seed_start 6400
python3.13 placebo7_malecns.py --side left  --stat own --placebo celltype --n_seeds 60 --seed_start 6500
python3.13 placebo7_malecns.py --side right --stat own --placebo celltype --n_seeds 60 --seed_start 6600
python3.13 placebo7_malecns.py --dataset flywire --side left  --min_syn 2 --stat own --n_seeds 60 --seed_start 6700
python3.13 placebo7_malecns.py --dataset flywire --side right --min_syn 2 --stat own --n_seeds 60 --seed_start 6800
python3.13 placebo7_malecns.py --side left  --mbon33_share 0.30 --stat own --n_seeds 60 --seed_start 7100
python3.13 placebo7_malecns.py --side right --mbon33_share 0.27 --stat own --n_seeds 60 --seed_start 7200
python3.13 placebo7_malecns.py --side left --drop_mbon MBON02 --stat own --n_seeds 60 --seed_start 7300
python3.13 silence7_vogt.py --dataset malecns --side left --seed_start 8000    # fly-behavior check, 4.36
python3.13 silence7_vogt.py --dataset malecns --side right --seed_start 8100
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
