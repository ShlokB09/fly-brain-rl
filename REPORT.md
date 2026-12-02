# Does the fly's real wiring help a learning agent? A proof-of-concept with the mushroom body connectome

**Author:** Shlok Bharati
**Status:** proof of concept (POC), December 2026. Draft.

> **Who wrote what.** Sections 3 (Methods), 4 (Results), the tables, the figures and the reference list were drafted with AI help (Claude, Anthropic) from the code and saved results in this repository. Sections 1, 2, 6 and 7 are written by Shlok Bharati. Every number in Section 4 can be regenerated from the scripts and CSV files listed in Appendix A.
>
> *(Shlok: edit this box once your sections are written, so it matches what actually happened.)*

---

## 1. Summary *(Shlok writes)*

Write 4 to 6 sentences: the question, what you built, the one confirmed result, the null result, and the biggest limitation. A reader who stops here should not come away believing more than the data shows.

Facts you can draw on (all from Section 4):
- Confirmed (stated before running, fresh seeds): sparse KC→MBON wiring reached criterion faster than dense wiring (788 vs 1,140 episodes, p = 0.005, 15 of 20 seeds).
- Null: the real hemibrain wiring did no better than a degree-matched shuffle on any metric, in three separate runs.
- Biggest caveats: one task family, gradient learning instead of dopamine rules, dense has about 4× more trainable weights.

---

## 2. Background and question *(Shlok writes)*

Prompts:
- What is the mushroom body, and why is it the right circuit for a learning question? (Kenyon cells, MBONs, dopamine neurons in a few sentences.)
- What does "connectome-constrained" mean here? Only connections that exist in the fly brain are allowed to carry signal.
- Why are controls the whole point? A real-wiring network can differ from a normal network in at least two ways: *how many* connections (sparsity) and *which* connections (specific wiring). The two controls separate these.
- Prior work: Litwin-Kumar et al. (2017) predict that the sparse number of inputs each Kenyon cell receives (about 7 glomeruli) maximizes the dimension of the KC representation. **Be careful:** their argument is about the *input* side (PN→KC). Our sparsity manipulation is on the *output* side (KC→MBON), and they also show dense wiring can win when the synapses are trained by supervised plasticity, which is closer to what our gradient training does. Say clearly whether you think their result predicts ours, or only motivates the question.
- State the research question in one sentence.

---

## 3. Methods

### 3.1 Concepts used in this report

- **Bandit task.** The agent repeatedly picks one of several "arms" (choices). Each arm pays a reward of 1 with some fixed probability. The agent must learn which arm pays best. In a *contextual* bandit the best arm depends on a cue the agent sees, here an odor.
- **Greedy evaluation.** During training the agent sometimes picks a random arm on purpose to explore (epsilon-greedy). To measure what it has learned, we switch exploration off and score only its top choice.
- **Seed.** The number that fixes all randomness in one run (odors, reward tables, starting weights, exploration). Running 20 seeds is running the experiment 20 times.
- **Paired test.** Within a seed, all three conditions see the same odors, reward tables, odor order and starting weights. So we compare conditions seed by seed and test the per-seed differences.
- **Bonferroni correction.** When you run 10 tests at p < 0.05, you expect about one false positive by luck. Dividing the threshold by the number of tests (0.05 / 10 = 0.005) controls this.
- **Degree-preserving shuffle.** Rewiring the connections at random while every neuron keeps exactly the same number of connections it had. It keeps "how many" and destroys "which".

### 3.2 Connectome data

Data come from the FlyEM hemibrain v1.2.1 (Scheffer et al., 2020), accessed with neuprint-python 0.6.3. The hemibrain is an electron-microscopy reconstruction of most of one female fly's central brain.

- `fetch_kc_mbon.py` queries all neurons whose type matches `KC.*` (1,927 Kenyon cells) and `MBON.*` (71 MBONs, 36 types), and sums synapse counts across brain regions for every KC→MBON pair.
- `fetch_pn_kc.py` queries all projection neurons (PNs) that synapse onto KCs. Uniglomerular PNs are grouped by glomerulus (66 glomeruli); multiglomerular PNs (type `M_*`) are left out. Uniglomerular PNs carry 99% of PN→KC synapses.
- A pair counts as connected if it has **at least 3 synapses** (smaller counts are more likely tracing errors).
- KCs with no olfactory input at this threshold are dropped (168 KCs, mostly the visual KCγ-d and KCαβ-p subtypes), leaving **1,759 KCs**.
- MBONs with fewer than 10 KC inputs are dropped, because the hemibrain volume cuts off parts of some neurons. This leaves **50 MBON neurons**, still covering all 36 MBON types present in the query. The MBON08 type does not appear in our query result.
- Final KC→MBON mask: 1,759 × 50, **25.6% connected** (22,532 of 87,950 possible pairs). Median 12 MBON targets per KC; median 338 KC inputs per MBON.

### 3.3 Model (`Fly_Brain4.py`)

```
odor (activity over 66 glomeruli)
  → fixed PN→KC weights (hemibrain synapse counts; not learned)
  → keep only the top 5% most-driven KCs active (models APL inhibition)
  → KC→MBON weights  ← the ONLY place the three conditions differ; learned
  → MBON→arm readout (dense linear layer, same in every condition; learned)
  → one value estimate per arm (5 arms)
```

- KC activity is binary (active or not) and divided by the number of active KCs, so total input size is fixed.
- KC→MBON weights are kept positive with a softplus, because these synapses are excitatory in the fly. An earlier version with signed weights and ReLU MBONs failed (all MBONs went silent), which is why this design was chosen.
- `Fly_Brain3.py` is identical except the PN→KC wiring is random: 50 made-up PNs, each KC samples 7 at random. It uses all 1,927 KCs.

### 3.4 Conditions

All three are identical except the KC→MBON mask:

| Condition | KC→MBON mask | What it tests |
|---|---|---|
| connectome | Real hemibrain connections | — |
| degree_shuffle | Real connections rewired at random, each KC and each MBON keeps its number of connections (new shuffle per seed) | Does it matter *which* KCs connect to which MBONs? |
| dense | Every KC connects to every MBON | Does it matter that the wiring is *sparse*? |

Note: dense has 87,950 trainable KC→MBON weights, connectome and shuffle have 22,532 (3.9× fewer).

### 3.5 Task

- 10 odors. Each odor is a random pattern over the 66 glomeruli. Odors overlap: half of each pattern is shared by all odors (`OVERLAP = 0.5`), so they are similar, like related smells.
- Each odor has its own reward table over 5 arms: the probabilities 0.1, 0.3, 0.5, 0.7, 0.9 in a random order.
- **Acquisition** (3,000 episodes): one episode = one random odor, one choice, one reward. Exploration rate falls from 1.0 to 0.1 over the first 900 episodes.
- **Generalization test** (after acquisition, no learning): 5 noisy versions of each odor (30% replaced by new random activity), never trained on, scored against the original odor's reward table.
- **Reversal** (3,000 more episodes): every reward table flips (0.9 ↔ 0.1, and so on), so the best arm becomes the worst. Exploration stays at 0.1.

### 3.6 Training

Each episode, the loss is the squared error between the chosen arm's predicted value and the reward received (0 or 1). Optimizer: Adam. Learning rate (lr): 0.01 in the Fly_Brain3 and Fly_Brain4 runs; 0.03 in the learning-rate check and the confirmatory replication (Section 4.5).

### 3.7 Metrics (fixed before the first 20-seed run)

Greedy score = expected reward of the agent's top choice, averaged over odors, divided by the best possible (1.0 = best arm for every odor). Scored every 50 episodes.

| Metric | Definition |
|---|---|
| acq_final | Greedy score at the end of acquisition |
| acq_speed | Episodes until greedy score first reaches 0.9 (lower is faster) |
| generalize | Greedy score on the unseen noisy odors |
| rev_final | Greedy score at the end of reversal |
| rev_speed | Episodes after the flip until greedy score first reaches 0.9 |

### 3.8 Statistics

Two-sided paired sign-flip permutation test on the per-seed differences (10,000 permutations). Connectome is compared with each control on each of the 5 metrics: 10 tests per run, Bonferroni threshold **p < 0.005**. The confirmatory replication tested one comparison stated in advance, so its threshold is p < 0.05.

### 3.9 Seeds and the learning-rate protocol

| Purpose | Seeds |
|---|---|
| Fly_Brain2, Fly_Brain3, Fly_Brain4 main runs | 0–9 or 0–19 |
| Learning-rate tuning | 100–109 |
| Learning-rate test, grid 0.003/0.01/0.03 | 0–19 |
| Learning-rate test, grid 0.03/0.1/0.3 (invalid, see 4.5) | 20–39 |
| Confirmatory replication | 40–59 (never used before) |

Tuning and testing use different seeds, because choosing the best setting on the same seeds you report flatters every condition by luck.

---

## 4. Results

### 4.1 First version: a confounded design (motivation)

`Fly_Brain1.py` masked a 69 × 69 MBON→MBON layer and compared it with an ordinary network on 2-arm and 5-arm bandits.

| Task | Constrained | Unconstrained | Optimal |
|---|---|---|---|
| 2-arm bandit (p = 0.3, 0.7) | 0.46 | 0.68 | 0.70 |
| 5-arm bandit (p = 0.2 … 0.9) | 0.62 | 0.94 | 0.90 |

(Average training reward over the last 50 episodes, one run each. 0.94 is above the optimal 0.90 only because 50 random rewards are a noisy sample.)

These numbers cannot support any claim: one seed; the two networks had different shapes, so the mask was not the only difference; the scores were exploratory training rewards, not greedy evaluation; the input was always zero, so the network learned only a bias; and MBON→MBON connections are not where learning happens in the mushroom body. Every later version was built to fix one or more of these.

### 4.2 Fly_Brain2: matched controls on a contextual bandit (null)

5 one-hot cues, 5 arms, MBON→MBON mask; connectome vs a randomly permuted mask with the same density vs dense, identical otherwise. **10 seeds.** All three reached greedy scores of about 0.94–0.95 after 2,000 episodes, with overlapping curves (`figures/contextual_bandit_10seeds.png`). The task was too easy to separate the conditions, which motivated the harder odor task and the switch to KC→MBON.

### 4.3 Fly_Brain3: KC→MBON with random PN→KC input (20 seeds, lr 0.01)

Paired p-values, connectome vs each control:

| Comparison | Saved result |
|---|---|
| vs degree_shuffle | All five metrics p = 0.26 to 0.74 |
| vs dense, acq_final | p = 0.051 (sparse higher) |
| vs dense, acq_speed | p = 0.045 (sparse faster) |

Sparse (connectome) learned slightly faster than dense, but neither p-value passes the 0.005 threshold. Connectome and shuffle were indistinguishable. With random PN→KC input, every KC class receives statistically identical odor input, so a null against the shuffle was expected by design.

*(Gaps: the per-metric means, SDs and the remaining p-values were printed to the console but not saved. Rerun `python3.13 Fly_Brain3.py --seeds 20` and fill them in, or drop this table to p-values only.)* Figure: `figures/fly_brain3_randomPN_20seeds.png`.

### 4.4 Fly_Brain4: real PN→KC input (20 seeds, lr 0.01)

| | connectome | degree_shuffle | dense | p (vs shuffle) | p (vs dense) |
|---|---|---|---|---|---|
| acq_speed (episodes) | 1,040 | — | 1,390 | n.s. | **0.003** |
| acq_final | — | — | — | n.s. | 0.015 |
| generalize | 0.77 | 0.82 | — | n.s. | — |
| rev_speed | — | — | — | 0.064 | — |

Connectome vs shuffle: no metric passed (closest rev_speed, p = 0.064). Connectome vs dense: acq_speed passed the corrected threshold (p = 0.003). The sparsity effect from Fly_Brain3 appeared again, now with real input wiring.

*(Same gap as 4.3: fill the dashes from a saved rerun.)* Figure 1: `figures/fly_brain4_realPN_20seeds.png`.

![Fly_Brain4 learning curves](figures/fly_brain4_realPN_20seeds.png)

**Figure 1.** Greedy score over training, mean ± SD over 20 seeds, lr 0.01. Dashed line: reversal. Dense (green) rises more slowly during acquisition; connectome and shuffle overlap throughout.

**Why this was not yet a result:** every condition used lr 0.01. Dense has about 4× more trainable weights, so 0.01 might simply suit it worse. Section 4.5 checks this.

### 4.5 Learning-rate check (`lr_check.py`)

Each condition was tuned on seeds 100–109; the best lr was the one with the fewest mean episodes to 0.9.

**Tuning, grid 1 (mean over 10 tuning seeds; acq_speed counts "never reached 0.9" as 3,050):**

| Condition | lr 0.003 speed / final | lr 0.01 speed / final | lr 0.03 speed / final |
|---|---|---|---|
| connectome | 2,015 / 0.85 | 1,180 / 0.95 | **735** / 0.90 |
| degree_shuffle | 1,645 / 0.88 | 980 / 0.90 | **650** / 0.90 |
| dense | 1,655 / 0.85 | 1,285 / 0.91 | **1,015** / 0.92 |

All three picked 0.03, the top of the grid, so a second grid was run.

**Tuning, grid 2:**

| Condition | lr 0.03 | lr 0.1 | lr 0.3 |
|---|---|---|---|
| connectome | 735 | 730 | 2,535 (5 of 10 never reached 0.9) |
| degree_shuffle | **650** | 800 | 2,540 (6 never) |
| dense | **1,015** | 1,205 | 2,425 (5 never) |

lr 0.3 fails for everyone. lr 0.1 is no better than 0.03 for any condition. Note that the selection rule used speed only: for connectome, lr 0.01 gave a higher final score than 0.03 (0.95 vs 0.90), so "0.03 is best" means best for speed.

**Test on seeds 0–19, every condition at lr 0.03 (mean ± SD):**

| | acq_final | acq_speed | generalize | rev_final | rev_speed |
|---|---|---|---|---|---|
| connectome | 0.94 ± 0.08 | 720 ± 220 | 0.76 ± 0.11 | 0.95 ± 0.05 | 958 ± 410 |
| degree_shuffle | 0.93 ± 0.07 | 720 ± 220 | 0.76 ± 0.10 | 0.96 ± 0.04 | 1,040 ± 490 |
| dense | 0.91 ± 0.09 | 915 ± 310 | 0.72 ± 0.11 | 0.94 ± 0.07 | 980 ± 300 |
| p vs shuffle | 0.61 | 1.00 | 0.96 | 0.77 | 0.41 |
| p vs dense | 0.16 | 0.024 | 0.10 | 0.57 | 0.81 |

With every condition at its best lr, sparse was still faster than dense, but the gap shrank from about 350 to 195 episodes and p = 0.024 no longer passed the 0.005 threshold.

**A run that does not count (seeds 20–39, grid 2).** The speed-only rule picked lr 0.1 for connectome because 730 beat 735 episodes, a 5-episode difference that is pure noise. At lr 0.1 connectome looked significantly *worse* than both controls (for example acq_final 0.84 vs 0.95, p < 0.001). This was an artifact of the selection rule, not a property of the wiring. It is reported here as a lesson: a tuning rule must have a tie margin, or a tiny difference in tuning becomes a large difference in the test. The result is excluded from all conclusions.

### 4.6 Confirmatory replication (seeds 40–59, lr 0.03 for all)

Before this run, one test was stated in the project log: **connectome vs dense on acq_speed, p < 0.05**, every condition at lr 0.03, on seeds 40–59 that no earlier run had used. Everything else is exploratory.

| | acq_final | acq_speed | generalize | rev_final | rev_speed |
|---|---|---|---|---|---|
| connectome | 0.93 ± 0.08 | 788 ± 280 | 0.77 ± 0.10 | 0.94 ± 0.05 | 938 ± 430 |
| degree_shuffle | 0.92 ± 0.07 | 748 ± 250 | 0.82 ± 0.07 | 0.95 ± 0.05 | 948 ± 380 |
| dense | 0.91 ± 0.05 | 1,140 ± 470 | 0.75 ± 0.11 | 0.95 ± 0.05 | 832 ± 280 |
| p vs shuffle | 0.71 | 0.63 | 0.028 | 0.30 | 0.95 |
| p vs dense | 0.46 | **0.005** | 0.58 | 0.37 | 0.37 |

**Confirmatory result.** Connectome reached 0.9 in 788 episodes vs 1,140 for dense: a mean paired difference of 350 episodes (95% bootstrap CI 145 to 565), p = 0.005. Connectome was faster on 15 of 20 seeds. One dense seed took 2,550 episodes; dropping it leaves the result in place (difference 287 episodes, p = 0.009).

**Connectome vs shuffle.** No difference in speed (788 vs 748, p = 0.63). Across three independent runs (Fly_Brain4 at lr 0.01, seeds 0–19 and seeds 40–59 at lr 0.03), no metric separated the real wiring from the shuffle after correction.

**Exploratory.** The shuffle generalized better than the connectome (0.82 vs 0.77, p = 0.028). This was not the stated test, does not pass 0.005, and is inconsistent across runs (on seeds 0–19 both scored 0.76, p = 0.96). Treat it as a question for later, not a finding.

![Replication](figures/replication_seeds40-59.png)

**Figure 2.** Confirmatory replication, seeds 40–59. Each dot is one seed; grey lines join the same seed across conditions; black points are mean ± SD. Left: episodes to criterion. Right: generalization (exploratory).

### 4.7 What the evidence supports

| Claim | Evidence | Status |
|---|---|---|
| Sparse KC→MBON wiring learns faster than dense, in this model | Same direction in 4 runs (Fly_Brain3, Fly_Brain4, lr check, replication); passed the stated test on fresh seeds | Supported, with the confounds in Section 5 |
| The real hemibrain wiring beats a degree-matched shuffle | Null in Fly_Brain3, Fly_Brain4, lr check and replication | Not supported |
| Sparsity changes final performance, generalization or reversal | No consistent effect after correction | Not supported |
| The model learns like a fly | No fly data compared | Untested |

---

## 5. Limitations

1. **One task family.** All results come from one odor-to-arm task with fixed settings (10 odors, 50% overlap, 5 arms). The speed effect may not hold on other tasks.
2. **Gradient learning, not dopamine rules.** Weights are trained by backpropagation with Adam, including the MBON→arm readout. The fly learns at KC→MBON synapses through compartment-specific dopamine signals. The model shares the wiring, not the learning rule.
3. **Parameter count.** Dense has 3.9× more trainable KC→MBON weights than connectome or shuffle. "Sparse learns faster" cannot yet be separated from "fewer parameters learn faster". A control that is dense but has the same number of trainable weights (for example a random mask at 25.6% density without degree matching, or weight sharing) would separate them.
4. **One brain, partial coverage.** The hemibrain is one fly. Its volume cuts off parts of some neurons; MBONs with fewer than 10 KC inputs were dropped (71 → 50 neurons), and the MBON08 type does not appear in the data. The 3-synapse threshold is a choice; results were not checked at other thresholds.
5. **Learning rate chosen for speed.** The lr was tuned on the same metric that was then tested (on different seeds). A different tuning metric could pick a different lr for some conditions.
6. **Not all numbers are saved.** Fly_Brain3 and Fly_Brain4 results were read from console output; only the lr_check runs are saved as CSV files.
7. **No behavioral comparison.** Nothing here is compared with real fly learning data, so nothing here says the model is "fly-like".
8. **Small effect relative to variation.** The paired effect size is moderate (d ≈ 0.7), and seed-to-seed variation is large (SD 280 to 470 episodes).

---

## 6. Interpretation and discussion *(Shlok writes)*

Answer these in your own words. They are the questions a judge will ask.

1. **Why would sparse wiring speed up learning here?** Offer at least two possible explanations. One candidate: each MBON sees fewer KCs, so a weight update for one odor disturbs other odors less (less interference). Another: fewer parameters for Adam to fit. How could you tell these apart with one more experiment?
2. **Why might the specific wiring not matter?** Consider: KC classes receive very similar glomerular input (input similarity 0.81–0.93 between classes); every KC→MBON synapse learns with the same rule here, unlike the fly where dopamine differs by compartment; the task has no structure that maps onto MB compartments (for example appetitive vs aversive). Which of these do you find most convincing, and why?
3. **Does a null result against the shuffle mean the wiring is unimportant?** Distinguish "this model cannot detect a difference" from "there is no difference". What would a model need for the real wiring to have a chance to matter?
4. **How does this relate to Litwin-Kumar et al. (2017)?** Their theory is about the number of inputs per KC (the PN→KC side) and predicts dense wiring can win under supervised plasticity. Our manipulation is on the KC→MBON side and our training is supervised-like. Is our result consistent with, different from, or simply about a different question than theirs?
5. **What did the invalid lr run teach you about your own process?** One or two sentences is enough, and it is a strength to report it.
6. **What can you claim, in one sentence, without overstating?** Suggested test: would the sentence still be true if a judge read only Section 5?

---

## 7. Next steps *(Shlok writes; ideas below to keep, cut or reorder)*

- Parameter-matched control (Limitation 3). This is the most important next experiment, because without it the main result has a simple alternative explanation.
- Compartment-specific learning rates or a dopamine-like reward signal per MBON compartment, so that *which* KC connects to *which* MBON can matter.
- A task with structure that maps onto the mushroom body (appetitive vs aversive odors, or odors that differ in the glomeruli the KC classes prefer).
- Save every run's per-seed results to CSV.
- Choose a fly behavioral dataset (for example odor learning and reversal curves) and compare.
- Check robustness to the synapse threshold (≥ 1, 5, 10).

---

## References

Verified against PubMed.

1. Litwin-Kumar A, Harris KD, Axel R, Sompolinsky H, Abbott LF. Optimal degrees of synaptic connectivity. *Neuron.* 2017;93(5):1153–1164.e7. [doi:10.1016/j.neuron.2017.01.030](https://doi.org/10.1016/j.neuron.2017.01.030)
2. Scheffer LK, Xu CS, Januszewski M, et al. A connectome and analysis of the adult *Drosophila* central brain. *eLife.* 2020;9:e57443. [doi:10.7554/eLife.57443](https://doi.org/10.7554/eLife.57443)
3. Li F, Lindsey JW, Marin EC, et al. The connectome of the adult *Drosophila* mushroom body provides insights into function. *eLife.* 2020;9:e62576. [doi:10.7554/eLife.62576](https://doi.org/10.7554/eLife.62576)

---

## Appendix A. Reproducing the results

Requires Python 3.10+ and a neuPrint token in `NEUPRINT_APPLICATION_CREDENTIALS`.

```bash
python3.13 fetch_kc_mbon.py        # → kc_mbon_adjacency.npz
python3.13 fetch_pn_kc.py          # → pn_kc_adjacency.npz
python3.13 Fly_Brain2.py --seeds 10                 # Section 4.2
python3.13 Fly_Brain3.py --seeds 20                 # Section 4.3
python3.13 Fly_Brain4.py --seeds 20                 # Section 4.4
python3.13 lr_check.py                              # Section 4.5, grid 1 → lr_check_results.csv
python3.13 lr_check.py --lrs 0.03 0.1 0.3 --test_start 20   # invalid run → lr_check_results_test20.csv
python3.13 lr_check.py --lrs 0.03 --tune_seeds 1 --test_start 40   # Section 4.6 → lr_check_results_test40.csv
```

Note: grid 1 was run before `lr_check.py` gained the `--test_start` option, so its file is named `lr_check_results.csv` rather than `lr_check_results_test0.csv`.

| Section | Source |
|---|---|
| 4.1 | `Fly_Brain1.py`, `figures/` (2-arm and 5-arm plots) |
| 4.2 | `Fly_Brain2.py`, `figures/contextual_bandit_10seeds.png` |
| 4.3 | `Fly_Brain3.py`, `figures/fly_brain3_randomPN_20seeds.png` |
| 4.4 | `Fly_Brain4.py`, `figures/fly_brain4_realPN_20seeds.png` |
| 4.5 | `lr_check_results.csv`, `lr_check_results_test20.csv` |
| 4.6 | `lr_check_results_test40.csv`, `figures/replication_seeds40-59.png` |
