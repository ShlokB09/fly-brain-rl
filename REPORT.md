# Does the fly's real wiring help a learning agent? A proof-of-concept with the mushroom body connectome

**Shlok Bharati** · December 2026 · proof of concept

> **Who did what.** Shlok Bharati asked the research question, made the decisions at each step (which neurons to model, which experiments to run, which results to accept), and ran every experiment on his own computer. Claude (Anthropic) proposed most of the experimental design, wrote the code, and wrote this report, including the interpretation in Section 6. Every number in Section 4 can be regenerated from the scripts and CSV files listed in Appendix A.

> **Reading this as a template.** Each section ends with a collapsed note, *How this section is built*, explaining the choices behind it. Click it to open. The notes are for learning to write the next report; they can be deleted from a final version.

---

## 1. Summary

We asked whether a learning network wired like the fruit fly's mushroom body learns differently from networks that differ only in their wiring. The models take the real Kenyon cell (KC) to mushroom body output neuron (MBON) connections from electron-microscopy connectomes and compare them with controls that keep each neuron's number of connections but rewire everything else.

**Gradient-trained models (Sections 4.1–4.11).** Sparse real wiring learned an odor-choice task faster than all-to-all (dense) wiring (788 vs 1,140 episodes to criterion, p = 0.005, stated in advance). Most of that gap (76%, 95% CI 36% to 123%) came from dense output neurons being about four times as active, a modeling detail rather than a property of the fly. Neither extra trainable weights nor interference between similar odors explained it. The real wiring did no better than a degree-matched shuffle in four runs (at most about 9% faster).

**A fly-like dopamine learning rule (Sections 4.12–4.23).** With synapses that weaken only where a KC is active and its compartment's dopamine fires, and with a second, visual input channel, the real hemibrain wiring first beat the shuffle on visual cues (0.882 vs 0.841, p = 0.002), mainly by learning to avoid punished visual cues (up to +0.17). That result then came apart under checks. Giving each wiring its own best learning rates shrank the overall advantage to +0.007. Its direction depended on one neuron's reward/punishment label (MBON33). With each MBON's measured mix of reward and punishment dopamine, the tilt reversed: the real wiring became *worse* on punished visual cues. That reversed tilt replicated in both hemispheres of a second fly, the male CNS connectome (punished cues −0.080 and −0.203, p < 0.001), and survived separate tuning.

**Placebo tests (Sections 4.24–4.28), which change the answer.** The paired comparison used throughout turned out to be too lenient: about a third of 100 *random* fixed wirings also "pass" it, because any one fixed wiring differs from an average shuffle. Compared directly with those 100 random wirings, the punished-cue deficit stands out in both male CNS hemispheres (right p = 0.010; left p = 0.030 on a second, cleaner test with 60 seeds) but not in the hemibrain, under either labeling (p = 0.16 and 0.53), nor in a third fly, FlyWire (p = 0.069 and 0.70, Section 4.29). Giving the male CNS FlyWire's dopamine label for MBON33 weakens the effect by about a third: the right hemisphere still passes (p = 0.010), the left no longer does (p = 0.11, Section 4.30). The matching gain on rewarded cues is not beyond random wiring anywhere. And when the random wirings keep the cell-type pattern, shuffling only which cell within a KC type connects where, the real wiring no longer stands out (p = 0.059 and 0.33): about 80–90% of the deficit is already there at the type level.

**Bottom line.** In this model, the known routing of visual KCs onto a few output neurons (MBON27, 19, 33, 35; Li et al., 2020; Rubin & Aso, 2024), together with those neurons' measured dopamine inputs, makes punished visual cues harder to learn than a random wiring with the same degrees would, in both hemispheres of one fly (male) but not in two others (the hemibrain and FlyWire, both female). Which individual cell connects where adds nothing detectable. The deficit runs through one output neuron: removing MBON27, the reward-side neuron with the most visual-KC input, removes it in both male hemispheres (found by a search, then confirmed by a stated test on fresh seeds; Sections 4.32–4.33). The anatomy itself replicates in five hemispheres from three connectomes. This is one model, with a learning rule and output scheme chosen by us. Compared with real flies (Vogt et al., 2014; Section 4.36), it routes rewarded visual memory through γ Kenyon cells as flies do, but routes punished visual memory mainly through α/β Kenyon cells, which flies do not need. So the punished-cue result sits in the part of the model that fly behavior contradicts, unless the fly α/β line misses the KCαβp cells.

<details>
<summary><i>How this section is built</i></summary>

- Written last, and **rewritten after the placebo tests.** An earlier version narrated every result in the order it happened, in one long paragraph. By the end, a reader had to get through several claims that later failed before reaching the current answer. A summary should give the answer as it stands, and say briefly how it got there.
- One short paragraph per stage, each ending with what survived. The last paragraph is the claim.
- Every claim carries its number. "Learned faster" means nothing without "788 vs 1,140 episodes, p = 0.005".
- The results that failed stay in. A summary that only mentions what survived hides how much was tested.
- The limits are in the summary, not only in Section 5, because many readers stop here.
- "In this model" appears on purpose. It stops the reader from hearing a claim about real flies.
</details>

---

## 2. Background and question

**The mushroom body.** The mushroom body is the fly's center for learning which odors predict good or bad outcomes. Odors activate glomeruli in the antennal lobe (66 are labeled in the hemibrain data used here), and projection neurons (PNs) carry that signal to roughly 2,000 Kenyon cells (KCs) (Aso et al., 2014). Each KC listens to only a handful of glomeruli (a median of 5 to 7 in the hemibrain data), apparently chosen at random (Caron et al., 2013). An inhibitory neuron, APL, keeps only a small fraction of KCs active for any odor, which makes the codes for similar odors less alike and helps flies tell them apart (Lin et al., 2014). The KCs then contact about 21 types of mushroom body output neurons (MBONs), arranged in 15 compartments along the KC axons. Each compartment receives its own dopamine neurons, and dopamine paired with an odor weakens that odor's KC→MBON synapses in that compartment (Aso et al., 2014; Hige et al., 2015). This is where the learning happens.

**The connectome.** The hemibrain (Scheffer et al., 2020; Li et al., 2020) maps the synapses of most of one fly's central brain, so the full KC→MBON wiring can be read off directly. That makes it possible to ask whether the specific wiring, and not just its general shape, matters for learning.

**Why two controls.** A network wired like the real circuit differs from an ordinary network in at least two ways: *how many* connections each neuron has (the real wiring is sparse, about 26% of possible KC→MBON pairs), and *which* neurons are connected. A degree-preserving shuffle keeps the first and destroys the second. Dense wiring removes both. Comparing the real wiring with each control separates the two.

**Prior theory.** Litwin-Kumar et al. (2017) showed that the small number of inputs each KC receives is close to the number that makes the KC representation as rich as possible for learning. Their argument is about the input side (PN→KC). They also found that when the input synapses themselves are trained by supervised learning, dense wiring can be better. Our manipulation is on the output side (KC→MBON), so their work motivates our question but does not directly predict our answer (see Section 6.4).

**Question.** In a reinforcement-learning agent built on the mushroom body, does the real KC→MBON wiring change how fast and how well the agent learns, compared with wiring that keeps only its sparsity and with dense wiring?

<details>
<summary><i>How this section is built</i></summary>

- It gives the reader exactly what they need to understand the methods, and nothing more. Every fact here is used later: the random PN→KC wiring explains a null result in Section 6, the dopamine compartments explain a limitation, APL explains the 5% KC sparsity in the model.
- Every factual claim about biology has a citation, and every citation was checked against PubMed. Never cite a paper for a claim you have not seen it make.
- The controls are justified *before* the results. That shows they were designed to answer the question, not added afterwards to explain a result.
- The prior-theory paragraph says plainly how far the cited paper supports this work. Citing a paper as if it predicted your result, when it is about something adjacent, is a common and easily caught mistake.
- It ends with the question as one sentence, with the comparison built in.
</details>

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

Two parameter-matched dense controls were added later (`dense_control.py`, Section 4.8). Both have exactly 22,532 trainable KC→MBON weights:

| Condition | KC→MBON layer | What it tests |
|---|---|---|
| dense_tied | Every KC → every MBON. Each KC's 50 connections are split at random into as many groups as that KC has connectome connections (5 to 21); each group shares one weight. Every connection carries signal and learns. | Is dense slower only because it has more weights? |
| dense_frozen | Every KC → every MBON. The 22,532 connections at the connectome's positions learn; the other 65,418 stay frozen at their starting values. | Exploratory: does extra fixed signal hurt? |

Weight sharing ("tying") means several connections use one number, so one update moves all of them together.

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
| Parameter-matched control (Section 4.8) | 60–79 (never used before) |
| Odor-overlap sweep (Section 4.9) | 80–99 (never used before) |
| Activity-scale check (Section 4.10) | 110–129 (never used before); pilot on throwaway seeds 900–919 |
| Fly_Brain5, two signals and two channels (Section 4.11) | 130–149 (never used before); pilot on throwaway seeds 900–907 |
| Fly_Brain5 rerun (Section 4.11) | 150–189 (never used before) |
| Fly_Brain6, dopamine rule (Section 4.12) | 190–289 (never used before); settings chosen on throwaway seeds 900–905, pilot 910–915 |
| Fly_Brain6 replication and robustness (Section 4.13) | 290–389, 390–489 (overlap 0.25), 490–589 (η 0.05, ρ 0.005) |
| Fly_Brain6 without normalization (Section 4.14) | 590–689 |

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

### 4.8 Parameter-matched dense control (`dense_control.py`, seeds 60–79, lr 0.03 for all)

**Why this control, and why not the obvious one.** The earlier plan (Section 7) was to freeze all but 22,532 of the dense weights. That does not test what it was meant to. A frozen weight never changes, so each update touches exactly the same weights in the frozen network as in the connectome; the frozen weights only add a fixed signal. Both "fewer weights" and "less interference" therefore predicted that the frozen network would learn about as fast as the connectome, so it could not tell them apart. `dense_tied` keeps the weight count at 22,532 (matched KC by KC) but lets every update reach every MBON, as in dense. `dense_frozen` was kept as an exploratory condition.

**Stated before the run** (in the script and in the project thread): one test, **connectome vs dense_tied on acq_speed, paired, p < 0.05**, on seeds 60–79 that no earlier run had used. "Never reached 0.9" counts as 3,050 episodes. Everything else is exploratory. If dense_tied were as fast as the connectome, the parameter count would explain the sparse advantage; if it stayed slow, it would not. The script reproduced the earlier seed-40 results exactly for connectome and dense before the real run.

| | acq_final | acq_speed | generalize | rev_final | rev_speed | never reached 0.9 |
|---|---|---|---|---|---|---|
| connectome | 0.95 ± 0.04 | 770 ± 260 | 0.76 ± 0.09 | 0.93 ± 0.05 | 1,100 ± 470 | 0 of 20 |
| dense | 0.90 ± 0.08 | 1,140 ± 450 | 0.73 ± 0.13 | 0.92 ± 0.05 | 1,020 ± 340 | 0 of 20 |
| dense_tied | 0.93 ± 0.05 | 1,500 ± 590 | 0.74 ± 0.13 | 0.91 ± 0.07 | 1,300 ± 520 | 0 of 20 |
| dense_frozen | 0.66 ± 0.11 | 2,800 ± 510 | 0.63 ± 0.11 | 0.61 ± 0.11 | 2,820 ± 580 | 15 of 20 |

**Primary result.** Connectome reached 0.9 in 770 episodes vs 1,500 for dense_tied: a mean paired difference of 730 episodes (95% bootstrap CI 483 to 968), p < 0.001 (none of 10,000 sign flips was as extreme). Connectome was faster on 17 of 20 seeds, tied on 1, slower on 2. Giving dense wiring the connectome's number of weights did not make it faster.

**Exploratory.**

| Comparison | Mean difference in acq_speed | p (acq_speed) | Other metrics |
|---|---|---|---|
| connectome vs dense | 370 episodes faster (CI 208 to 543) | < 0.001 | acq_final p = 0.005; others n.s. |
| dense_tied vs dense | 360 episodes *slower* (CI 168 to 560) | 0.003 | rev_speed p = 0.019 (tied slower) |
| connectome vs dense_frozen | about 2,000 episodes faster | < 0.001 | all five metrics p < 0.001 |

- **The connectome vs dense gap replicated** on new seeds for the fifth time, at almost exactly the same size as Section 4.6 (370 vs 350 episodes).
- **dense_tied was slower than plain dense.** Sharing weights is a constraint the connectome does not have: when one weight serves several MBONs, an update that helps one of them can push the others the wrong way. So dense_tied is not "dense minus extra weights" but "dense with a handicap", and the 730-episode gap overstates how much sparsity itself is worth. What the result does show is the direction: removing weights from dense wiring made it slower, not faster.
- **dense_frozen failed badly**, which nobody predicted (the reasoning above said it should be about as fast as the connectome). One untested explanation: about three quarters of each MBON's input comes from frozen weights, so each MBON's activity is dominated by a large fixed signal that is similar for all odors, and the learnable part is a small change on top of it. This was not part of the question and was not followed up.
- lr 0.03 was chosen for connectome and dense (Section 4.5) and never tuned for the two new conditions. A better learning rate might speed them up.

### 4.9 Odor-overlap sweep (`overlap_sweep.py`, seeds 80–99, lr 0.03)

**Question.** After Section 4.8, two explanations for the sparse advantage remained (Section 6.1): less interference between similar odors, or a smaller effective step size. They predict different things when the odors are made more or less alike. Interference predicts that dense falls further behind as odors overlap more. Step size predicts that the gap does not depend on overlap.

**Design.** Connectome and dense only, `OVERLAP` = 0, 0.25, 0.5 and 0.75, acquisition phase only, lr 0.03. Overlap 0.9 was planned and then dropped after a pilot on throwaway seeds 900–903: some runs needed up to 2,800 episodes there, and capping "never reached 0.9" at 3,050 squeezes the dense/connectome ratio toward 1, which would bias the test against interference.

**Stated before the run.** For each seed and overlap, gap = log(dense acq_speed / connectome acq_speed). A ratio is used rather than a difference because both conditions slow down as odors become more alike, and the question is whether dense falls behind by a growing *fraction*. For each seed, the slope of gap against overlap. One test: are the 20 slopes different from 0 (two-sided sign-flip, p < 0.05)? A positive slope supports interference. The script reproduced seed 60 of Section 4.8 exactly at overlap 0.5 before the real run.

**Did the manipulation work?** Checked after the run: the share of active KCs that two odors have in common rose from 0.21 at overlap 0 to 0.29, 0.48 and 0.77. So raising `OVERLAP` did make the KC codes much more alike. Note that even at overlap 0 two odors share about a fifth of their active KCs, because the odor patterns are all positive and pass through the same glomeruli. "Overlap 0" means less interference, not none.

| Overlap | KC overlap | connectome | dense | dense / connectome | p (dense slower, exploratory) |
|---|---|---|---|---|---|
| 0 | 0.21 | 635 ± 221 | 972 ± 318 | 1.55 | < 0.001 |
| 0.25 | 0.29 | 635 ± 170 | 852 ± 347 | 1.25 | 0.050 |
| 0.5 | 0.48 | 725 ± 211 | 1,065 ± 273 | 1.48 | < 0.001 |
| 0.75 | 0.77 | 1,012 ± 343 | 1,272 ± 370 | 1.27 | 0.003 |

Episodes to 0.9, mean ± SD over 20 seeds; no run failed to reach 0.9. The ratio is the geometric mean over seeds.

**Primary result: null.** The mean slope was −0.17 per unit of overlap (95% bootstrap CI −0.50 to +0.16), p = 0.37, positive on 9 of 20 seeds. Over the whole range tested (overlap 0 to 0.75) that is a change in the dense/connectome ratio by a factor of 0.88, with a CI from 0.69 to 1.13. So in this model, a growth of the dense penalty of more than about 13% as the KC codes go from 21% to 77% shared is ruled out. If anything, the trend points the other way.

**Exploratory.** Dense was slower at every overlap level, by a factor of about 1.4 on average, which is a sixth replication of the main effect. The overlap 0.5 row repeats the conditions of Sections 4.6 and 4.8 on new seeds.

**What this does and does not show.** It counts against interference as the main reason sparse wiring is faster: nearly quadrupling how much the KC codes overlap did not widen the gap. It does not prove the step-size explanation. Section 4.5 already contains a hint against step size as well, from the tuning seeds (exploratory): if dense were slow because its updates are too big, lowering its learning rate should help, but dense got *slower* at lr 0.01 (1,285 episodes) and 0.003 (1,655) than at 0.03 (1,015). At least as tested, neither simple explanation fits well.

### 4.10 Activity-scale check (`scale_check.py`, seeds 110–129, lr 0.03)

**Where the idea came from.** After 4.8 and 4.9, the obvious next step was to measure rather than guess. One difference stood out immediately: an MBON's activity is the sum of its connected active KCs, so a dense MBON hears about 3.9 times as many active KCs and starts about 3.9 times as active (0.74 vs 0.19). The MBON→arm readout is trained at the same learning rate in every condition, so it receives inputs of very different size. A pilot on throwaway seeds 900–919 scaled MBON activity without touching the wiring, and scaling appeared to swap the two conditions. Because the idea came from looking at data, it was then tested on fresh seeds.

**Conditions** (acquisition only, everything else identical):

| Condition | Change |
|---|---|
| dense_scaled | dense, MBON activity × 0.256 (the connectome's density), so it is as active as a connectome MBON |
| connectome_scaled | connectome, MBON activity ÷ 0.256, so it is as active as a dense MBON |

**Stated before the run.** Primary: **dense_scaled vs dense on acq_speed, paired, p < 0.05**. Also stated in advance, as a descriptive number: the share of the connectome–dense gap that scaling closes, (dense − dense_scaled) / (dense − connectome), with a bootstrap CI.

| | acq_speed | acq_final |
|---|---|---|
| connectome | 760 ± 223 | 0.95 |
| dense | 1,055 ± 325 | 0.87 |
| dense_scaled | 830 ± 247 | 0.95 |
| connectome_scaled | 832 ± 304 | 0.91 |

No run failed to reach 0.9.

**Primary result.** dense_scaled reached 0.9 in 830 episodes vs 1,055 for dense, p = 0.011, faster on 15 of 20 seeds. Scaling closed **76%** of the 295-episode connectome–dense gap (95% CI 36% to 123%; above 100% would mean scaling more than closed it).

**Exploratory.**

| Comparison | Mean difference | p |
|---|---|---|
| connectome vs dense | −295 | 0.003 |
| dense_scaled vs connectome | +70 | 0.31 |
| connectome_scaled vs connectome | +72 | 0.42 |
| connectome_scaled vs dense | −222 | 0.014 |

**The two directions disagree.** Scaling dense *down* made it nearly as fast as the connectome. Scaling the connectome *up* barely slowed it (72 episodes, n.s.), and it stayed clearly faster than dense. In the pilot, scaling up cost the connectome 290 episodes; on fresh seeds it cost 72. So "activity scale explains the whole effect" is too strong. A fair summary is that large MBON activity is one clear reason dense is slow, and that lowering it removes most of dense's disadvantage, while a sparse network seems able to cope with large activity better than a dense one. Why it can is not known.

**What this does and does not show.** It shows that much of the sparse advantage in this model depends on a design choice: MBON activity is a raw sum, not normalized. A modeler could just as reasonably have divided each MBON's input by its number of connections, and then most of the advantage would disappear. It does not say anything about the fly, where MBON activity is set by many things this model leaves out.

### 4.11 Compartment-specific learning with a second input channel (`Fly_Brain5.py`, seeds 130–149, lr 0.03)

**Why.** A degree-preserving shuffle keeps how many KCs each MBON hears and changes only *which* ones. That can matter only if KCs carry different information and MBONs learn different things. Fly_Brain4 had neither, which is the most likely reason for the repeated null in Sections 4.3–4.6. This model adds both, using only the hemibrain.

**What the data showed first** (`fetch_dan_mbon.py`):
- **Dopamine labels.** Each MBON was labeled by the share of its dopamine-neuron input that comes from PAM (reward) vs PPL1 (punishment). The labels match the published map (Aso et al., 2014): γ1, γ2, α′1–3, α2 and α3 are PPL1; γ3–5, β, β′ and α1 are PAM. Of the 50 MBONs, 22 are ≥ 90% PAM, 21 are ≥ 90% PPL1 and 7 are mixed; for the model, PAM share ≥ 0.5 counts as reward (24 MBONs) and the rest as punishment (26).
- **Non-odor KCs.** The 168 KCs with no odor input (84 KCg-d, 54 KCab-p, 27 KCab-c) receive input from 130 other cell types or untyped cells. Some are accessory-medulla neurons (aMe12, aMe20, aMe26), which suggests vision for KCg-d, but most of the input is untyped or of unclear modality, so this report calls it the "non-odor channel".
- **Where they project.** Overall, non-odor KCs send output to reward and punishment MBONs in the same proportions as odor KCs (51% / 41% vs 53% / 42%). But they are *concentrated*: they make up 58% of the KC input to MBON27 (γ5d, reward), 55% to MBON33 (γ2γ3, mixed) and 45% to MBON19 (α2p3p, punishment), while 20 of the 50 MBONs get none. In a degree-preserving shuffle no MBON gets more than 19%. This is structure the shuffle destroys.

**Model.** As Fly_Brain4, with four changes:
1. All 1,927 KCs. Odor cues drive the 1,759 odor KCs through the real PN→KC wiring; non-odor cues drive the 168 non-odor KCs through their real input (synapse counts, ≥ 3). The top 5% of the KCs a cue's channel can reach are active.
2. Two value readouts: reward MBONs predict reward, punishment MBONs predict punishment, and each learns only from its own signal. The agent chooses the arm with the highest reward value minus punishment value.
3. MBON activity is divided by each MBON's number of KC inputs (Section 4.10). Connectome and shuffle have identical numbers, so this cannot favor either.
4. Task: 10 odor cues and 10 non-odor cues at random, 6,000 episodes. Each cue's 5 arms have values −0.6, −0.3, 0, 0.3, 0.6 in random order; an arm gives reward with probability 0.2 + max(value, 0) and punishment with probability 0.2 + max(−value, 0). Greedy score = (value of the chosen arm + 0.6) / 1.2.

**Stated before the run.** One test: **connectome vs degree_shuffle on speed_nonodor** (episodes until the greedy score on the non-odor cues first reaches 0.9), paired, p < 0.05. **Shlok's prediction, written before the run: the real wiring helps learning.** A pilot on throwaway seeds 900–907, run only to check the model could learn, showed the connectome slower on non-odor cues (2,650 vs 2,000); this was reported before the real run and nothing was changed after it.

| | speed_nonodor | speed_odor | final_nonodor | final_odor |
|---|---|---|---|---|
| connectome | 2,665 ± 980 | 2,040 ± 680 | 0.91 ± 0.07 | 0.90 ± 0.05 |
| degree_shuffle | 2,075 ± 1,000 | 2,120 ± 700 | 0.86 ± 0.08 | 0.90 ± 0.08 |
| p (exploratory except speed_nonodor) | **0.056** | 0.63 | 0.068 | 0.76 |

No run failed to reach 0.9.

**Primary result: not significant.** The connectome took 590 episodes *longer* to learn the non-odor cues (median 600; slower on 13 of 20 seeds, faster on 5, tied on 2), p = 0.056, which misses the stated threshold. A bootstrap CI for the difference (+45 to +1,115) excludes zero, but the stated test was the sign-flip test, and one does not switch tests after seeing the result.

**What this does and does not show.**
- The prediction that the real wiring *helps* is not supported. If anything, the data lean the other way: the pilot and the real run both had the connectome slower on non-odor cues, by similar amounts. Two leanings in the same direction are a reason to test again with more seeds, not a finding.
- For odor cues, where the wiring routes nothing special, connectome and shuffle are again the same (p = 0.63), as in every earlier run.
- This is the first experiment in the project where *which* KCs connect plausibly makes a difference, and the difference appears exactly where the wiring has structure (the non-odor channel). That fits the reasoning that motivated the model.
- A possible reason the concentrated wiring would be slower (untested): in the connectome, the non-odor signal reaches only a few MBONs strongly, so non-odor learning depends on a few weights in the readout; in the shuffle it reaches nearly every MBON weakly, giving the readout many channels to learn from. The connectome's slightly higher final score on non-odor cues (0.91 vs 0.86, p = 0.068) would fit a "slower but cleaner" trade-off, but this is exploratory.

**Rerun on 40 fresh seeds (150–189).** Stated before the run: the same single test, and this run decides on its own; it will not be pooled with seeds 130–149, because pooling after a near-miss is another way of choosing the analysis after seeing the data.

| | speed_nonodor | speed_odor | final_nonodor | final_odor |
|---|---|---|---|---|
| connectome | 2,738 ± 850 | 1,980 ± 810 | 0.84 ± 0.09 | 0.90 ± 0.08 |
| degree_shuffle | 2,370 ± 970 | 1,950 ± 700 | 0.84 ± 0.09 | 0.87 ± 0.10 |
| p | **0.057** | 0.85 | 0.89 | 0.18 |

The connectome was again slower on non-odor cues, by 368 episodes (bootstrap CI +15 to +728), slower on 23 of 40 seeds and faster on 15. p = 0.057: the stated test failed a second time. The connectome's higher final non-odor score from the first run disappeared (0.84 vs 0.84), so the "slower but cleaner" idea is not supported.

**Reading the two runs together** (descriptive, no new test). The pilot, the first run and the rerun all had the connectome slower on non-odor cues, by 650, 590 and 368 episodes, and both stated tests landed at p ≈ 0.06. The most likely situation is a real but small effect, around 15% of learning time, that 20–40 seeds cannot reliably detect at p < 0.05, but chance cannot be ruled out. By the rules set before the runs, the claim "the real wiring slows non-odor learning" is **not established**. The shrinking estimate (650 → 590 → 368) is also typical of an effect that was first noticed because it happened to look large.

### 4.12 A fly-like learning rule (`Fly_Brain6.py`, seeds 190–289)

**Why.** Every model so far learned by gradient descent with a trained readout. The fly does neither: a KC→MBON synapse changes only when its KC is active and its compartment's dopamine neurons fire, and the MBONs' effect on behavior is wired, not learned (Aso et al., 2014; Hige et al., 2015). A trained readout can also compensate for almost any wiring, which may hide wiring effects.

**Model.** Same circuit as Fly_Brain5 (all 1,927 KCs, odor and non-odor channels, 24 reward and 26 punishment MBONs, MBON activity normalized by in-degree). Changes:
- **Learning rule (three-factor).** On each trial, for every synapse from an active KC: if its MBON's compartment gets dopamine (PAM on reward, PPL1 on punishment), w ← w − η·w (depression); otherwise w ← w + ρ·(1 − w) (slow recovery). η = 0.1, ρ = 0.01, weights start at 1. Nothing else learns.
- **Fixed behavior.** Approach drive = mean activity of punishment-compartment MBONs − mean activity of reward-compartment MBONs (in the fly, MBONs of reward compartments tend to promote avoidance and vice versa; Aso et al., 2014). The fly approaches a cue if its drive is above that cue's drive before training.
- **Task: classical conditioning.** 10 odor and 10 non-odor cues; in each channel 5 "good" cues (reward 80% of trials, punishment 10%) and 5 "bad" (reward 10%, punishment 80%). Each trial presents a random cue with its outcome; 2,000 trials. Every 20 trials, score = share of cues treated correctly (approach good, avoid bad; 0.5 = chance).

**Settings chosen before the real run, on throwaway seeds 900–905, looking only at whether learning works (pooled over both conditions):**
- `OVERLAP` = 0 instead of 0.5. With a local rule there is no trained readout to separate similar cues, and at 0.5 two cues share ~55% of their active KCs; good and bad cues then depress mostly the same synapses and scores stalled near 0.7. At 0 they share ~20%. This is itself a reminder of why sparse, decorrelated KC codes matter to a fly (Lin et al., 2014).
- η and ρ: four settings gave similar results; 0.1 / 0.01 was chosen.
- The non-odor channel tops out near 0.8–0.9 (8 active KCs per cue), so "trials to 0.9" is often never reached. The primary metric is therefore **auc_nonodor, the average non-odor score over the whole run** (rewards both speed and level, no ceiling problem).
- Because runs take seconds, the real run used 100 seeds.

**Stated before the run.** One test: **connectome vs degree_shuffle on auc_nonodor, two-sided paired, p < 0.05**, seeds 190–289. **Shlok's prediction, made before the run: the real wiring beats the shuffle.** A 6-seed pilot (seeds 910–915) leaned the same way (0.94 vs 0.82, p = 0.18); this was disclosed before the run.

| | auc_nonodor | auc_odor | speed_nonodor | speed_odor | final_nonodor | final_odor | never (non-odor) |
|---|---|---|---|---|---|---|---|
| connectome | 0.882 ± 0.08 | 0.967 ± 0.03 | 162 ± 310 | 78 ± 48 | 0.86 ± 0.10 | 0.96 ± 0.05 | 2 of 100 |
| degree_shuffle | 0.841 ± 0.11 | 0.960 ± 0.04 | 362 ± 630 | 85 ± 55 | 0.81 ± 0.13 | 0.96 ± 0.07 | 12 of 100 |
| p | **0.002** | 0.090 | 0.004 | 0.12 | 0.003 | 0.54 | |

**Primary result: passed.** The real wiring scored higher on non-odor cues: +0.041 (95% CI +0.016 to +0.066), p = 0.002, better on 66 of 100 seeds. The exploratory metrics agree: it reached criterion sooner (162 vs 362 trials) and ended higher (0.86 vs 0.81), and the shuffle failed to reach 0.9 on non-odor cues six times as often (12 vs 2 seeds). On odor cues, where the wiring has no special structure, there was no clear difference (p = 0.09).

**What this does and does not show.**
- It is the first result in the project in which *which* KCs connect to which MBONs matters, and the difference is where the hemibrain wiring has structure (the concentrated non-odor channel). Shlok's prediction was right.
- **The learning rule decided the direction.** With gradient descent and a trained readout (Section 4.11), the connectome leaned *worse* on the same channel; with the fly's own rule, it is better. One reading: a trained readout can route around any wiring, and the dedicated non-odor MBONs are an advantage only to a learner that cannot re-route. This is a hypothesis, not a result.
- The effect is small: 4 percentage points of average score.
- It rests on one model with several choices (overlap 0, η, ρ, the valence readout, all PAM compartments sharing one reward signal). They were fixed before the run and did not favor either condition by design, but a different reasonable model could give a different answer.
- The mechanism was then measured (Section 4.13).

### 4.13 Mechanism, replication and robustness of 4.12

**Mechanism (`mechanism6.py`, descriptive, on the 4.12 seeds 190–289).** The first guess (a general "concentration makes each pairing count for more") was checked first and was wrong: averaged over all cues, one reward pairing moved a cue's own drive about equally in both conditions (+2%), with equal spill-over onto other cues. Splitting non-odor cues by valence showed what was going on:

| Non-odor cues | connectome | shuffle |
|---|---|---|
| Bad (punished): share correct after training | 0.99 | 0.80 |
| Good (rewarded): share correct after training | 0.74 | 0.82 |
| Bad: drive change from one punishment pairing | 0.112 | 0.091 |
| Good: drive change from one reward pairing | 0.092 | 0.093 |
| MBONs reached by a cue's KCs (reward / punishment) | 9.5 / 10.1 | 17.3 / 17.7 |

The real wiring's advantage is in learning to **avoid punished** non-odor cues. In the connectome the non-odor KCs converge onto a few small MBONs, several of them in punishment compartments (MBON19 α2p3p, 45% of its KC input; MBON35 γ2; MBON33 γ2γ3, labeled punishment at PAM share 0.42), so one punishment pairing moves the approach drive about 23% more than in the shuffle. Two caveats: part of the size of this effect comes from normalizing MBON activity by in-degree, which amplifies small MBONs, and MBON33's label rests on a 42/58 split. This analysis was done after seeing the 4.12 result, so it was used only to state the predictions below.

**Replication (seeds 290–389).** Stated in the script before the run: the same primary test, plus two predictions from the mechanism, each at p < 0.025 (0.05 split over two tests): connectome higher on bad non-odor cues, connectome *lower* on good non-odor cues.

| | auc_nonodor | auc_nonodor_bad | auc_nonodor_good | auc_odor | never 0.9 (non-odor) |
|---|---|---|---|---|---|
| connectome | 0.896 ± 0.07 | 0.984 ± 0.02 | 0.807 ± 0.15 | 0.963 | 5 of 100 |
| degree_shuffle | 0.833 ± 0.11 | 0.838 ± 0.18 | 0.828 ± 0.20 | 0.968 | 14 of 100 |
| p | **< 0.001** | **< 0.001** | 0.42 | 0.25 | |

- **Primary: replicated.** +0.063 (95% CI +0.037 to +0.089), p < 0.001, connectome better on 65 of 100 seeds; slightly larger than in 4.12 (+0.041).
- **Prediction 2 (better on punished cues): confirmed**, 0.984 vs 0.838, p < 0.001.
- **Prediction 3 (worse on rewarded cues): not confirmed**, 0.807 vs 0.828, p = 0.42. The connectome is not detectably worse at appetitive learning; the 4.13 mechanism table's 0.74 vs 0.82 did not hold up. The honest summary is "much better at aversive, about the same at appetitive".
- Odor cues: no difference again (p = 0.25).

**Robustness (descriptive).**

| Setting (seeds) | connectome | shuffle | difference (95% CI) | better on | bad cues: conn / shuffle |
|---|---|---|---|---|---|
| Overlap 0.25 (390–489) | 0.877 | 0.815 | +0.062 (+0.035 to +0.088) | 65 / 100 | 0.983 / 0.819 |
| η 0.05, ρ 0.005 (490–589) | 0.919 | 0.854 | +0.066 (+0.044 to +0.088) | 78 / 100 | 0.990 / 0.841 |

The effect has the same direction and nearly the same size under both changes, and in both it comes from the punished cues (rewarded cues: p = 0.12 and 0.43).

**What the evidence now supports.** In this model with a fly-like learning rule, the real hemibrain KC→MBON wiring makes the non-odor KC channel substantially better at aversive learning than a degree-matched shuffle (three runs of 100 fresh seeds, p < 0.001 each, two different settings), because the hemibrain routes those KCs onto a few punishment-compartment MBONs. Odor learning is unaffected. What it does not support: anything about real flies (no behavioral comparison), any claim about which sense the non-odor channel carries (inputs mostly untyped), or robustness to other learning rules or output schemes, and the dependence on in-degree normalization has not been tested. (Tested in Section 4.14: it does not depend on it.)

### 4.14 Does the result depend on normalization? (`Fly_Brain6.py --norm none`, seeds 590–689)

**Why.** Dividing each MBON's activity by its number of KC inputs amplifies small MBONs, and the aversive advantage runs through small punishment MBONs (Section 4.13). The real wiring might win only because of that modeling choice.

**Stated before the run** (in the script): MBON activity as a plain sum, everything else unchanged. Primary: connectome vs shuffle on auc_nonodor, p < 0.05. Secondary: on auc_nonodor_bad, p < 0.025. Both pass → the result does not depend on normalization; neither → normalization produced it. A check on throwaway seeds 900–905 confirmed only that learning still works.

| | auc_nonodor | auc_nonodor_bad | auc_nonodor_good | auc_odor | never 0.9 (non-odor) |
|---|---|---|---|---|---|
| connectome | 0.971 ± 0.03 | 0.965 ± 0.06 | 0.977 ± 0.03 | 0.908 ± 0.07 | 0 of 100 |
| degree_shuffle | 0.869 ± 0.09 | 0.753 ± 0.18 | 0.986 ± 0.04 | 0.893 ± 0.08 | 7 of 100 |
| p | **< 0.001** | **< 0.001** | 0.031 | 0.001 | |

- **Both stated tests passed.** Primary +0.102 (95% CI +0.086 to +0.119), better on 92 of 100 seeds; punished non-odor cues 0.965 vs 0.753. The effect is larger without normalization, not smaller, so normalization was hiding part of it rather than creating it.
- **Exploratory, new in this run.** Odor cues now also differ slightly in the connectome's favour (0.908 vs 0.893, p = 0.001), and on rewarded non-odor cues the connectome is slightly *worse* (0.977 vs 0.986, p = 0.031), the direction prediction 3 of Section 4.13 expected; neither was a stated test and neither passes a correction for the five exploratory comparisons (0.01).
- **Why raw sums help the connectome more (untested).** Without normalization, an MBON with few KC inputs contributes little to the approach drive. In the shuffle, each non-odor cue's few active KCs are spread across ~35 MBONs, many of them large MBONs where they are a tiny share of input, so dopamine changes them little; in the connectome they land on ~20 MBONs where they form a larger share.

**Status.** The aversive advantage of the real wiring on the non-odor channel has now passed four stated tests on 400 fresh seeds, under two normalizations, two overlaps and two pairs of learning rates. Within this model it is robust.

### 4.15 Corrected input labels (`Fly_Brain6.py --inputs clean`, seeds 700–799)

**Why.** The literature check (`LITREVIEW.md`) found two labeling errors in the model's inputs. (1) The non-odor channel, which the literature shows is almost entirely visual (Li et al., 2020; Vogt et al., 2016), included five octopamine neuron types (OA-VPM3, OA-VPM4, OA-ASM1, OA-VUMa2, OA-VUMa7). Octopamine neurons are neuromodulators, not sensory inputs. They supplied 204 of 9,930 synapses (2%), but OA-VPM3 alone reached 40 of the 168 non-odor KCs. (2) The odor channel included the VP glomeruli, which carry temperature and humidity (Marin et al., 2020), and two WEDPN types: 6% of PN→KC synapses.

**Fix** (`Fly_Brain5.load_data(clean_labels=True)`). The octopamine units were removed from the non-odor channel (130 → 125 input units), and the VP and WEDPN rows from the odor channel (66 → 51 glomeruli). The non-odor channel keeps the same 168 KCs and the model the same 50 MBONs. The 14 KCs whose only PN input was VP belong to neither channel: they stay wired to MBONs, but no cue drives them. Because the odor and non-odor KCs are separate, the odor fix can change only the odor scores; any change in the non-odor result comes from removing octopamine. Without `--inputs clean` the script reproduces the earlier runs exactly (checked on seeds 290–389: identical CSV).

**Stated before the run** (in the script, committed before running): everything else as in 4.12. Primary: connectome vs shuffle on auc_nonodor, two-sided paired, p < 0.05. Secondary: connectome higher on auc_nonodor_bad, p < 0.025. Both pass → the result survives the label fixes; primary fails → it depended on the mislabeled inputs.

| | auc_nonodor | auc_nonodor_bad | auc_nonodor_good | auc_odor | never 0.9 (non-odor) |
|---|---|---|---|---|---|
| connectome | 0.886 ± 0.08 | 0.990 ± 0.01 | 0.781 ± 0.16 | 0.961 ± 0.03 | 8 of 100 |
| degree_shuffle | 0.832 ± 0.10 | 0.822 ± 0.18 | 0.842 ± 0.18 | 0.957 ± 0.04 | 15 of 100 |
| p | **< 0.001** | **< 0.001** | 0.005 | 0.45 | |

- **Both stated tests passed.** Primary +0.054 (95% CI +0.032 to +0.076), connectome better on 64 of 100 seeds, in the range of the earlier runs (+0.041 to +0.066). Punished non-odor cues: 0.990 vs 0.822. The result does not depend on the mislabeled inputs.
- Odor cues: no difference (p = 0.45), as before.
- **Exploratory: a small appetitive cost.** On rewarded non-odor cues the connectome was worse (0.781 vs 0.842, p = 0.005). This was not a stated test here. But the connectome has now scored lower on rewarded non-odor cues in all five runs that recorded it (0.807/0.828, 0.771/0.812, 0.849/0.866, 0.977/0.986, 0.781/0.842; p = 0.42, 0.12, 0.43, 0.031, 0.005). Section 4.13's summary "about the same at appetitive" is therefore probably too generous: the likelier picture is a large aversive gain with a small appetitive cost. Why is not yet known: the non-odor KCs reach fewer MBONs of both kinds in the connectome (Section 4.13), so the cost must come from which reward MBONs they reach, not how many. Because this pattern was noticed after the fact, it needs its own stated test on fresh seeds before it counts.

**Still open from the literature check:** 27 KCab-c cells sit in the non-odor channel although αβc cells are normally olfactory (they may have PN input just under the 3-synapse threshold); MBON33's reward/punishment label rests on a 42/58 split; and the comparison is still one shared parameter set for both wirings (Liu, 2026).

### 4.16 Is there an appetitive cost? (`Fly_Brain6.py --inputs clean`, seeds 1000–1399)

**Why.** In all five earlier runs that recorded it, the connectome scored lower than the shuffle on rewarded non-odor cues (p = 0.42, 0.12, 0.43, 0.031, 0.005; Sections 4.13–4.15). That pattern was noticed after the fact, so it needed its own test on fresh seeds.

**Stated before the run** (in the script, committed before running): clean input labels, everything else as in 4.12. 400 seeds, because the earlier gaps (0.01 to 0.06) are small relative to seed-to-seed variation and 100 seeds would likely miss a gap of about 0.03. Primary: connectome vs shuffle on auc_nonodor_good, two-sided paired, p < 0.05, **and** connectome lower. Pass → the real wiring trades a small appetitive cost for its aversive gain; fail → no appetitive cost is established. Shlok's prediction: the real wiring lowers appetitive learning. (It was written down after the run had finished but before the output was shared, so it does not count as a prediction made in advance.)

| | auc_nonodor_good | auc_nonodor_bad | auc_nonodor | auc_odor | never 0.9 (non-odor) |
|---|---|---|---|---|---|
| connectome | 0.801 ± 0.16 | 0.985 ± 0.02 | 0.893 ± 0.08 | 0.957 ± 0.04 | 14 of 400 |
| degree_shuffle | 0.855 ± 0.16 | 0.817 ± 0.21 | 0.836 ± 0.11 | 0.959 ± 0.04 | 61 of 400 |
| p | **< 0.001** | < 0.001 | < 0.001 | 0.25 | |

- **Passed.** On rewarded non-odor cues the connectome scored 0.055 lower (95% CI −0.076 to −0.032), lower on 252 of 400 seeds and higher on 142.
- The main result also held a fifth time: overall non-odor +0.057 (95% CI +0.044 to +0.069), punished cues 0.985 vs 0.817. Odor cues: no difference.
- **The corrected picture.** The real wiring is not simply "better on the non-odor channel". It is a trade-off: a large gain in learning to avoid punished cues (+0.17) and a smaller cost in learning to approach rewarded ones (−0.05). The net is positive because the gain is about three times the cost.
- **Why** is not measured. The non-odor KCs reach fewer MBONs of both kinds in the connectome (Section 4.13), so the cost must come from *which* reward MBONs they reach, for example a small set of reward compartments whose depression moves the approach drive little. MBON27, the most visual MBON and a reward-compartment output, is the obvious place to look (`LITREVIEW.md`, Section 3).
- **For real flies** this sharpens the prediction: blocking the real routing (if that could be done) should impair aversive visual learning and, if anything, slightly improve appetitive visual learning. It is still a model prediction, not an observation.

### 4.17 Does the advantage survive separate tuning? (`tune6.py`, tuning seeds 1600–1629, test seeds 1700–1899)

**Why.** Every Fly_Brain6 run used one shared setting (η 0.1, ρ 0.01) for both wirings. It was chosen on throwaway seeds pooled over both wirings, which is fair, but a shared setting can still happen to suit one wiring better. Liu (2026) showed in a similar FlyWire model that a real-wiring advantage under one shared setting can shrink or reverse when each wiring is tuned on its own.

**Design** (stated in the script and committed before the run). Grid: η 0.03, 0.1, 0.3, 0.6 × ρ 0, 0.01, 0.03 (12 settings). On tuning seeds 1600–1629, each wiring's best setting was picked separately, by mean auc_nonodor. On fresh seeds 1700–1899, each wiring then ran at its own best. Primary: connectome vs shuffle on auc_nonodor, p < 0.05. Secondary: connectome higher on auc_nonodor_bad, p < 0.025. Clean input labels.

**Tuning** (mean auc_nonodor, connectome / shuffle, difference):

| η \ ρ | 0 | 0.01 | 0.03 |
|---|---|---|---|
| 0.03 | 0.916 / 0.865 (+0.051) | 0.932 / 0.905 (+0.027) | **0.938 / 0.927 (+0.011)** |
| 0.1 | 0.836 / 0.765 (+0.071) | 0.885 / 0.840 (+0.045) | 0.921 / 0.894 (+0.027) |
| 0.3 | 0.690 / 0.642 (+0.048) | 0.793 / 0.701 (+0.092) | 0.844 / 0.790 (+0.054) |
| 0.6 | 0.580 / 0.581 (−0.001) | 0.699 / 0.628 (+0.071) | 0.774 / 0.704 (+0.070) |

Both wirings did best at the same setting, η 0.03 and ρ 0.03, which is a **corner of the grid**. The connectome was ahead at 11 of 12 settings (tied at the 12th).

**Test** (each at η 0.03, ρ 0.03):

| | auc_nonodor | auc_nonodor_bad | auc_nonodor_good | auc_odor |
|---|---|---|---|---|
| connectome | 0.931 ± 0.05 | 0.972 ± 0.04 | 0.890 ± 0.10 | 0.970 ± 0.02 |
| degree_shuffle | 0.905 ± 0.07 | 0.901 ± 0.11 | 0.910 ± 0.12 | 0.971 ± 0.02 |
| p | **< 0.001** | **< 0.001** | 0.036 | 0.44 |

- **Both stated tests passed.** Overall non-odor +0.026 (95% CI +0.015 to +0.036), connectome better on 128 of 200 seeds, worse on 71. Punished cues +0.071. Rewarded cues −0.020 (exploratory), the same trade-off as 4.16.
- **But the advantage is about half as large** as under the shared setting (+0.026 vs +0.054 to +0.057 in 4.15–4.16, on different seeds).
- **The gap shrinks as learning gets gentler.** Across the grid, the difference is smallest where each pairing changes synapses least (low η) and they recover fastest (high ρ), which is also where both wirings score best. Part of this may be a ceiling effect: when both are near 1.0, there is little room for a difference.
- **The best setting is on the edge of the grid**, so a still gentler setting might do better for both and shrink the gap further. Whether the advantage survives at the true best setting is therefore not settled. An extended grid (lower η, higher ρ) is the obvious next test.
- Compared with Liu (2026): here the real-wiring advantage shrank under separate tuning but did not reverse.

**A check not run as a test: within-KC-type shuffle.** Liu (2026) also asked whether a real-wiring effect is about cell types or about individual cells, by shuffling connections only among KCs of the same type. In the hemibrain this shuffle is nearly the connectome itself: it keeps 93% of the real KC→MBON connections (the degree-matched shuffle keeps 41%), because within a KC type almost every KC connects to the same MBONs. So it cannot separate the two. In this data, the result is about which KC types feed which MBONs, by construction.

### 4.18 Extended tuning grid (`tune6.py`, tuning seeds 2000–2029, test seeds 2100–2299)

**Why.** In 4.17 both wirings did best at a corner of the grid, and the advantage shrank toward that corner. The grid was extended past it: η 0.003, 0.01, 0.03, 0.1 × ρ 0.01, 0.03, 0.1, 0.3, on fresh seeds. Same stated tests, committed before the run.

**Tuning** (mean auc_nonodor, connectome / shuffle):

| η \ ρ | 0.01 | 0.03 | 0.1 | 0.3 |
|---|---|---|---|---|
| 0.003 | 0.932 / 0.898 | 0.940 / 0.921 | **0.949 / 0.936** | 0.930 / 0.920 |
| 0.01 | 0.935 / 0.898 | 0.943 / 0.921 | 0.948 / 0.934 | 0.928 / 0.918 |
| 0.03 | 0.936 / 0.893 | 0.942 / 0.914 | 0.944 / 0.928 | 0.922 / 0.913 |
| 0.1 | 0.905 / 0.844 | 0.926 / 0.887 | 0.929 / 0.909 | 0.905 / 0.894 |

Both wirings again did best at the same setting, η 0.003, ρ 0.1. ρ 0.1 is inside the grid now. η 0.003 is on its lower edge, but at η 0.003, 0.01 and 0.03 the scores differ by at most 0.006, so the surface is flat there and a still lower η is unlikely to change the picture. The connectome was ahead at all 16 settings, by 0.009 to 0.061.

**Test** (both at η 0.003, ρ 0.1):

| | auc_nonodor | auc_nonodor_bad | auc_nonodor_good | auc_odor |
|---|---|---|---|---|
| connectome | 0.948 ± 0.03 | 0.970 ± 0.04 | 0.925 ± 0.06 | 0.968 ± 0.02 |
| degree_shuffle | 0.941 ± 0.04 | 0.941 ± 0.06 | 0.941 ± 0.06 | 0.968 ± 0.02 |
| p | **0.003** | **< 0.001** | < 0.001 | 0.80 |

- **Both stated tests passed, but the overall advantage is now very small:** +0.007 (95% CI +0.002 to +0.011), better on 117 of 200 seeds. Under the shared setting it was about +0.055; at the shuffle's own best setting, the shuffle catches up almost completely.
- **The valence trade-off survives at every setting tested:** punished cues +0.029 (95% CI +0.023 to +0.036), rewarded cues −0.016 (95% CI −0.025 to −0.007, exploratory).
- **What this changes.** "The real wiring learns non-odor cues better" is mostly a statement about the learning rates. With each wiring at its best, the real wiring is barely better overall. What does hold up is *how* it differs: it shifts learning toward avoiding punished cues and away from approaching rewarded ones. That redistribution, not overall superiority, is the robust result. This matches the warning in Liu (2026), though here the overall effect shrank to near zero rather than reversing.
- **Ceiling caution.** At the best setting both wirings score about 0.94–0.95 out of 1.0, so differences are compressed. A harder task (more cues, more overlap between them, or reversal) could reopen a gap, or not; that is untested.

### 4.19 Does the trade-off hinge on MBON33's label? (`Fly_Brain6.py --mbon33`, seeds 2300–2699)

**Why.** The aversive advantage runs through a few small punishment-compartment MBONs (Section 4.13). One of them, MBON33 (γ2γ3), is labeled "punishment" only because 42% of its dopamine input is from PAM, just under the 50% cutoff, and 55% of its KC inputs are visual KCs. Rubin & Aso (2024) found that activating MBON33 attracts flies.

**Stated before the run** (in the script, committed before running). Both variants used the best setting from 4.18 (η 0.003, ρ 0.1), clean labels and fresh seeds. Variant A (seeds 2300–2499): MBON33 counted as a reward MBON. Variant B (seeds 2500–2699): MBON33 removed from the circuit before shuffling. For each, the test was connectome higher on auc_nonodor_bad, p < 0.025. Pass in both → the result does not hinge on MBON33's label. **Shlok's prediction, written before the runs: it does not survive.**

| | auc_nonodor_bad (punished) | auc_nonodor_good (rewarded) | auc_nonodor |
|---|---|---|---|
| As labeled (4.18, for reference) | +0.029 | −0.016 | +0.007 |
| A: MBON33 = reward | **−0.154** (95% CI −0.169 to −0.140) | +0.036 (+0.027 to +0.045) | −0.059 |
| B: MBON33 removed | **−0.044** (95% CI −0.054 to −0.033) | +0.027 (+0.019 to +0.035) | −0.008 |

(Connectome minus shuffle; all p ≤ 0.002. Odor cues unchanged in both.)

- **Both stated tests failed, and the effect reversed.** Without MBON33 as a punishment MBON, the real wiring is *worse* than the shuffle at learning to avoid punished non-odor cues, and better at learning to approach rewarded ones. Shlok's prediction was right.
- **What this means.** The aversive advantage of Sections 4.12–4.18 comes from essentially one neuron type: MBON33 receives a large share of the visual KCs, and the model counts it as a punishment-compartment output. The rest of the real wiring, with MBON33 removed, leans the other way, toward appetitive learning, which fits the visual KCs' strong input to the reward-compartment MBON27 (γ5d).
- **So the robust result is narrower than 4.18 stated.** The real wiring concentrates visual KCs onto a few MBONs, so the *valence of those few MBONs* decides which kind of visual learning the real wiring favors. The direction of the trade-off is not a property of the wiring alone; it depends on MBON33's compartment.
- **Which label is right is a biological question.** The hemibrain data (58% of MBON33's dopamine input from PPL1) support "punishment compartment". So does Rubin & Aso's finding under the model's own valence logic, in which punishment-compartment MBONs promote approach (Aso et al., 2014), and activating MBON33 drew flies toward it. But MBON33 gets substantial input from both dopamine clusters, and the model's all-or-nothing labels cannot represent a mixed compartment. Until the γ2γ3 compartment's dopamine signal is measured, the model cannot say which way the trade-off goes in a real fly.
- **The concrete prediction that remains:** in the model, silencing MBON33 flips visual learning from aversive-favoring to appetitive-favoring. That is testable with the Rubin & Aso (2024) MBON33 line in a visual conditioning task (Vogt et al., 2014, 2016).

### 4.20 Graded dopamine labels (`Fly_Brain6.py --labels graded`, seeds 2700–2899)

**Why.** Section 4.19 showed that the direction of the trade-off hinges on forcing each MBON to be all-reward or all-punishment at a 50% cutoff we chose. The hemibrain gives each MBON's actual share of PAM (reward) dopamine input, *p*. This run uses it directly.

**Model change.** On each trial an MBON's synapses from active KCs get dopamine of strength g = *p* × reward + (1 − *p*) × punishment, and change by w ← w − η·g·w + ρ·(1 − g)·(1 − w). The approach drive is the mean MBON activity weighted by (1 − *p*), minus the mean weighted by *p*. For MBONs with *p* = 0 or 1 this is identical to the binary model (checked on one seed: same scores). Seven MBONs are mixed: MBON33 0.42, MBON11 0.75, MBON10 0.88, MBON30 0.21, MBON20 0.16, MBON15 0.13, MBON34 0.11.

**Stated before the run** (in the script, committed before running): settings from 4.18 (η 0.003, ρ 0.1), clean labels, fresh seeds. Primary: connectome vs shuffle on auc_nonodor_bad, two-sided, p < 0.05; the direction decides whether data-based labels favor aversive (connectome higher) or appetitive (lower) visual learning. No prediction was written down.

| Connectome minus shuffle | punished cues | rewarded cues | all non-odor |
|---|---|---|---|
| graded labels | **−0.046** (95% CI −0.055 to −0.036), p < 0.001 | +0.014 (+0.005 to +0.024), p = 0.002 | −0.016 (−0.021 to −0.011), p < 0.001 |

- **Primary: significant, connectome lower.** With labels taken from the data instead of a cutoff, the real wiring makes the model *worse* at learning to avoid punished visual cues and slightly *better* at learning to approach rewarded ones. Overall it is slightly worse than the shuffle (−0.016).
- **Across label schemes**, the punished-cue difference was +0.029 (MBON33 forced to punishment, 4.18), −0.154 (forced to reward), −0.044 (removed) and −0.046 (graded). Three of four schemes, including the only one that uses the measured dopamine shares, tilt toward appetitive. The aversive result of 4.12–4.18 was produced by rounding MBON33's 42% reward share down to 0.
- **The finding that survives every scheme** is structural: the real wiring concentrates visual KCs onto a few MBONs, so the visual channel's learning is lopsided by valence, while odor learning is unaffected. Which way it tips is set by those MBONs' dopamine input; with the hemibrain's measured shares it tips toward reward.
- **Caveats.** (1) Graded labels assume an MBON's dopamine signal is proportional to its synapse counts from each cluster; real compartments may be dominated by one dopamine type regardless of counts. (2) The model's output logic (reward-compartment MBONs push away) is applied in proportion to *p*, which is a modeling choice. (3) MBON11 (γ1pedc) has *p* = 0.75 here although γ1pedc is classically a PPL1 (punishment) compartment (Aso et al., 2014); this MBON11 instance is on the left side, where the hemibrain is incomplete, so its label may be wrong. (4) FlyWire, with complete DAN→MBON wiring in both hemispheres, can check these shares. **First FlyWire numbers (added after this run):** MBON11 has a PAM share of 0.04 (left) and 0.08 (right), so the hemibrain's 0.75 is very likely an artifact, and the run above used it. MBON33 is 0.43 / 0.42 by the hemibrain method (matching 0.42), but 0.30 / 0.27 when only synapses inside the mushroom body are counted. Both corrections push toward "punishment", so the direction found here might not hold. A stated rerun with the FlyWire values (Section 4.21) found that it does, with a smaller effect.

### 4.21 Graded labels with FlyWire-corrected dopamine shares (seeds 2900–3299)

**Why.** First FlyWire numbers (from the FlyWire replication, `flywire_vs_hemibrain.txt`) put MBON11's PAM share at 0.04 / 0.08 (left / right), not the hemibrain's 0.75, and MBON33's at 0.30 / 0.27 when only synapses inside the mushroom body are counted (0.43 / 0.42 counted the hemibrain way). Both corrections move toward "punishment", so the direction found in 4.20 could have flipped.

**Stated before the run** (in the script, committed before running): graded labels, settings from 4.18, clean inputs. A (seeds 2900–3099): MBON11 = 0.06. B (seeds 3100–3299): MBON11 = 0.06 and MBON33 = 0.285 (means of FlyWire left and right). For each, the test was connectome vs shuffle on auc_nonodor_bad, p < 0.025, with the direction deciding. No prediction was written down.

| Connectome minus shuffle (95% CI) | punished cues | rewarded cues | all non-odor |
|---|---|---|---|
| 4.20: hemibrain shares | −0.046 (−0.055 to −0.036) | +0.014 | −0.016 |
| A: MBON11 corrected | **−0.058** (−0.068 to −0.047), p < 0.001 | +0.023 (+0.013 to +0.033) | −0.017 |
| B: MBON11 and MBON33 corrected | **−0.020** (−0.028 to −0.013), p < 0.001 | +0.010 (+0.001 to +0.018) | −0.005 |

- **Both significant, connectome lower in both.** With the FlyWire-corrected shares the real wiring still tilts visual learning toward approaching rewarded cues and away from avoiding punished ones. The direction found in 4.20 survives.
- **The size depends on MBON33.** Correcting MBON11 alone made the tilt slightly larger. Also correcting MBON33 to its mushroom-body-only share cut it by about two thirds. Overall, the real wiring is slightly worse than the shuffle on non-odor cues in every graded run (−0.005 to −0.017).
- **Where this leaves the claim.** With every data-based way of labeling the output neurons tried so far (hemibrain shares, FlyWire-corrected shares), the real wiring tilts visual learning toward reward. Only the all-or-nothing label that rounds MBON33 down to "punishment" gives the opposite (4.12–4.18). The tilt is small at the most careful labels (2 points on punished cues).
- **Still open.** The values are FlyWire numbers patched into a hemibrain model; the full FlyWire replication will use FlyWire's own wiring and shares throughout. FlyWire turned out to have too few KC→MBON synapses for the model (Section 4.22), so the replication used the male CNS connectome instead, with its own wiring and dopamine shares; the tilt replicated there.

### 4.22 Replication in a second and third fly: FlyWire and the male CNS (`fetch_flywire.py`, `fetch_malecns.py`, `fetch_malecns2.py`, `Fly_Brain7_malecns.py`, seeds 4000–4399)

**Why.** Every result so far came from one hemisphere of one fly (hemibrain). Two newer whole-brain connectomes give four more hemispheres: FlyWire v783 (female; Dorkenwald et al., 2024; Schlegel et al., 2024) and the male CNS v1.0 (male; Janelia, on neuPrint).

**Data checks (descriptive).**
- *MBON side.* Several MBONs (MBON03, 04, 05, 06, 25, 34) have their cell body on the opposite side from their dendrites. The hemibrain shows this too: MBON05(γ4>γ1γ2)_L gets all 21,280 of its KC synapses from the right mushroom body. MBONs were therefore assigned to the hemisphere whose KCs give them the most synapses. A first version grouped MBONs by soma side and wrongly made these MBONs look empty.
- *FlyWire is incomplete for this purpose.* It has about 45–49 KC→MBON synapses per KC, against the hemibrain's 165. MBON01 and MBON02 have about a fifth of their hemibrain input. FlyWire was used only for anatomy and dopamine labels, not for the learning model.
- *The male CNS is usable.* It has about 105 synapses per KC. Density at ≥3 synapses is 20–21% (hemibrain 17.8%). Most MBON types have 50–100% of their hemibrain input. 64–65 glomeruli, 99% of PN→KC synapses uniglomerular. 145 non-odor KCs per side, almost all KCγd and KCαβp, with the same visual inputs (aMe12, PLP095, aMe20/26). Gap: the right side has no MBON02, because both MBON02 neurons draw on the left mushroom body.
- *Visual-KC routing replicates in four new hemispheres.* Share of each MBON's KC input that comes from visual KCs:

| MBON | Hemibrain | FlyWire L / R | Male CNS L / R |
|---|---|---|---|
| MBON27 | 82% | 66 / 62% | 80 / 88% |
| MBON19 | 49% | 57 / 49% | 53 / 37% |
| MBON33 | 56% | 38 / 43% | 52 / 57% |
| MBON35 | 37% | 26 / 21% | 36 / 33% |

- *Dopamine labels (PAM share, synapses inside the mushroom body only).* MBON33: FlyWire 0.30 / 0.27, male CNS 0.39 / 0.34 (hemibrain 0.42, all synapses). MBON11: FlyWire 0.04 / 0.07, male CNS 0.12 / 0.10. The hemibrain's 0.75 for MBON11 came from MBON11_L, a fragment cut off by the hemibrain volume (395 KC synapses, against 22,647 for MBON11_R). MBON09_L, MBON29_L and MBON30_L in the hemibrain model are partial copies of the same kind, so their labels and wiring rest on fragments too.

**Stated before the run** (in `Fly_Brain7_malecns.py`, commit d394494, before any real run). Fly_Brain6 unchanged, settings from 4.18–4.21 and **not re-tuned**: η 0.003, ρ 0.1, overlap 0, clean inputs, graded labels from each hemisphere's own mushroom-body-only PAM shares. 200 fresh seeds per hemisphere. Primary, for each hemisphere: connectome lower than the degree-matched shuffle on auc_nonodor_bad, p < 0.025. Replicated only if lower in both. Secondary: connectome higher on auc_nonodor_good. Shlok did not post a prediction before the run.

*(The "PRIMARY TEST" lines that Fly_Brain6 prints are its own built-in test from 4.12, not this one.)*

| Male CNS | auc_nonodor_bad (punished) | auc_nonodor_good (rewarded) | auc_nonodor | auc_odor |
|---|---|---|---|---|
| Left (seeds 4000–4199) | 0.854 vs 0.933, **−0.080**, p < 0.001 | 0.973 vs 0.934, **+0.039**, p < 0.001 | −0.020 (CI −0.026 to −0.014) | 0.970 vs 0.977, p < 0.001 |
| Right (seeds 4200–4399) | 0.696 vs 0.899, **−0.203**, p < 0.001 | 0.983 vs 0.903, **+0.080**, p < 0.001 | −0.061 (CI −0.071 to −0.051) | 0.973 vs 0.974, p = 0.65 |

(Connectome vs shuffle; differences are connectome minus shuffle.)

- **The stated test passed in both hemispheres, and so did the secondary test.** In a different fly, of the other sex, with its own dopamine labels, the real wiring again tilts visual learning toward reward: worse than the shuffle at avoiding punished visual cues, better at approaching rewarded ones.
- **The tilt is larger here than in the hemibrain** (−0.08 and −0.20 against −0.020 at the hemibrain's most careful labels). The two male hemispheres also differ from each other by a factor of 2.5. The right side lacks MBON02, a reward MBON, which may contribute; not tested.
- **Overall, the real wiring is worse on visual learning in this fly** (auc_nonodor −0.020 and −0.061). The early "real wiring helps" result (4.12) does not carry over. What carries over is the direction of the valence tilt.
- **Main caveat: settings were not re-tuned for this connectome.** In the hemibrain, tuning each wiring separately shrank the overall effect from +0.041 to +0.007 (4.17–4.18). The same check is needed here before the size of the tilt means much.

*Data: `flywire_vs_hemibrain.txt`, `malecns_fetch_log.txt`, `malecns_fetch2_log.txt`, `fly_brain7_malecns_left_pammb_seeds4000-4199_ov0.0_eta0.003_rho0.1_clean_graded.csv`, `fly_brain7_malecns_right_pammb_seeds4200-4399_ov0.0_eta0.003_rho0.1_clean_graded.csv`.*

### 4.23 Does the male CNS tilt survive separate tuning? (`tune7_malecns.py`, tuning seeds 5000–5029 / 5100–5129, test seeds 5200–5599)

**Why.** Section 4.22 used the hemibrain's settings for both wirings. In the hemibrain, giving each wiring its own best learning rates shrank the overall advantage from +0.041 to +0.007 (4.17–4.18), so the male CNS result needed the same check.

**Stated before the run** (in the script, commit 20ccf84, before running). For each hemisphere: 16 settings (η 0.003, 0.01, 0.03, 0.1 × ρ 0.01, 0.03, 0.1, 0.3), 30 tuning seeds, each wiring's best chosen separately by mean auc_nonodor (the tune6 criterion). Then 200 fresh test seeds with each wiring at its own best. Graded labels from mushroom-body-only PAM shares, clean inputs. Primary, per hemisphere: connectome lower on auc_nonodor_bad, p < 0.025; survives only if lower in both. Secondary: connectome higher on auc_nonodor_good. No prediction was written down.

| Each wiring at its own best (connectome minus shuffle, 95% CI) | Best setting (connectome / shuffle) | punished cues | rewarded cues | all non-odor | odor |
|---|---|---|---|---|---|
| Left (test seeds 5200–5399) | η 0.003, ρ 0.1 / η 0.003, ρ 0.1 | **−0.070** (−0.082 to −0.057) | **+0.026** (+0.017 to +0.036) | −0.022 | −0.006 |
| Right (test seeds 5400–5599) | η 0.003, ρ 0.3 / η 0.003, ρ 0.1 | **−0.186** (−0.201 to −0.170) | **+0.075** (+0.063 to +0.087) | −0.055 | −0.019 |
| 4.22, shared setting (for reference) | η 0.003, ρ 0.1 | −0.080 / −0.203 | +0.039 / +0.080 | −0.020 / −0.061 | |

(All p < 0.001. Connectome lower on punished cues in 164 of 200 test seeds on the left and 192 of 200 on the right.)

- **The stated test passed in both hemispheres, and so did the secondary.** With each wiring at its own best setting, the male CNS wiring is still worse than the shuffle at learning to avoid punished visual cues and better at approaching rewarded ones. Tuning shrank the effect only a little (by about 10%), unlike in the hemibrain.
- **This is not a learning-rate effect.** On the tuning seeds the connectome's mean score was below the shuffle's at every one of the 16 settings, on both sides. No setting in the grid makes the real wiring catch up overall.
- **Edge of the grid.** Both wirings' best η was the smallest tried (0.003), and the right connectome's best ρ was the largest (0.3). Scores change little near those edges (left connectome: 0.913 at η 0.003 vs 0.908 at η 0.01), so a setting outside the grid is unlikely to change the picture much, but this is "the best setting found".
- **New: odor learning is slightly worse with the real wiring here** (−0.006 and −0.019). The effect is small, but "odor learning is unaffected" (4.12–4.21) does not hold exactly in the male CNS.
- **Still open:** a shuffle-vs-shuffle placebo (how big a "difference" the method finds with no real wiring in it), and the right-side MBON02 gap.

### 4.24 Placebo: is the male CNS wiring special, or just one fixed wiring? (`placebo7_malecns.py`, seeds 6000–6119)

**Why.** Every connectome-vs-shuffle test in this report compared *one fixed* wiring (the connectome) with a *new* shuffle on each seed. The seeds vary the task and the shuffle but never the "real" wiring, so a small p-value only shows that this one wiring differs from an average shuffle. Any fixed random wiring has quirks of its own and might differ just as much. Liu (2026) calls the check for this a placebo null.

**Design.** For each hemisphere, 100 fixed degree-preserving shuffles of the male CNS wiring ("placebo wirings", drawn with seeds 900000–900099) were each treated exactly like the connectome: run against fresh shuffles on the same 20 task seeds, recording the mean difference. The real connectome was run on the same 20 seeds. Settings as in 4.22.

**Stated before the run** (in the script, commit 835d438). Primary, per hemisphere: empirical two-sided p = (1 + placebos with |difference| ≥ |connectome difference|) / 101 on auc_nonodor_bad, p < 0.05, connectome lower. Special only if this holds in both hemispheres. Secondary: the same on auc_nonodor_good. **Shlok's prediction, posted before the run: the real wiring will stand out.**

| auc_nonodor_bad (punished), wiring minus fresh shuffle, 20 seeds | Left | Right |
|---|---|---|
| Real connectome | −0.048 | **−0.252** |
| Placebo wirings: SD (2.5th to 97.5th percentile) | 0.041 (−0.098 to +0.056) | 0.053 (−0.133 to +0.075) |
| Empirical p (placebos as extreme) | 0.208 (20 of 100) | **0.010 (0 of 100)** |
| Placebos that "pass" the usual paired test at p < 0.025 | 34 of 100 | 33 of 100 |

Secondary (rewarded cues): left +0.061, p = 0.129; right +0.056, p = 0.297. All non-odor cues (no test): left +0.007, p = 0.56; right −0.098, p = 0.010 (0 of 100).

- **The stated test failed.** The right hemisphere's punished-cue deficit is larger than all 100 placebos. The left hemisphere's is within the placebo range (20 of 100 placebos were as extreme). The rewarded-cue advantage did not stand out on either side. Shlok's prediction held for the right hemisphere only.
- **The usual paired test is far too lenient for "is this wiring special?".** About a third of the random fixed wirings "passed" it on just 20 seeds. Splitting the placebo spread into seed noise and wiring-to-wiring variation (descriptive, after the fact): a single random fixed wiring differs from the average shuffle by about 0.037 (left) to 0.049 (right) on punished cues, even with infinitely many seeds. More seeds shrink the seed noise, not this.
- **What this means for earlier sections.** The p-values in 4.12–4.23 answer "does this wiring differ from an average shuffle?", not "does it differ more than a random wiring would?". Effects of a few points (the hemibrain's −0.020 to −0.046 in 4.20–4.21, the +0.007 to +0.041 overall advantages in 4.12–4.18) are within the range a random fixed wiring shows here, so they should not be read as properties of the real wiring until the same placebo is run on the hemibrain. Larger effects can still clear it, as the right male CNS hemisphere does.
- **Left hemisphere, exploratory.** On the 200 seeds of 4.22 the left deficit was −0.080, about 2.2 wiring-level SDs from zero; on these 20 seeds it was −0.048. With 20 seeds per wiring the test had limited power for an effect of that size. This is an after-the-fact reading and does not change the stated result.
- **Where the claim stands.** One of three hemispheres tested so far (male CNS right) shows a valence tilt clearly beyond random wiring. That hemisphere also lacks MBON02. A placebo with more seeds per wiring, and the same placebo on the hemibrain, are needed before "the real wiring tilts visual learning toward reward" can be claimed for flies in general.

*Data: `placebo7_malecns_left_seeds6000-6019.csv`, `placebo7_malecns_right_seeds6100-6119.csv`.*

### 4.25 Placebo on the hemibrain (`placebo7_malecns.py --dataset hemibrain`, seeds 6200–6219)

**Why.** Sections 4.12–4.21 all rest on the hemibrain connectome-vs-shuffle paired test, which Section 4.24 showed is too lenient for claims about the wiring.

**Stated before the run** (in the script, commit 90feb83). Same placebo as 4.24 (100 fixed random wirings, seeds 900000–900099, 20 task seeds), with the most careful hemibrain labels (4.21 B: graded, MBON11 = 0.06, MBON33 = 0.285, η 0.003, ρ 0.1, clean inputs). Primary: empirical two-sided p < 0.05 on auc_nonodor_bad, connectome lower. **Shlok's prediction, posted before the run: the deficit will stand out. Claude's: it will not (the 4.21 B effect, −0.020, is about half the typical spread of a random wiring).**

| Hemibrain, wiring minus fresh shuffle, 20 seeds | Real connectome | Placebo wirings: SD (2.5th to 97.5th percentile) | Empirical p |
|---|---|---|---|
| Punished cues (primary) | −0.030 | 0.022 (−0.046 to +0.032) | **0.158** (15 of 100 as extreme) |
| Rewarded cues | +0.015 | 0.039 (−0.048 to +0.038) | 0.485 |
| All non-odor cues | −0.007 | 0.017 (−0.022 to +0.018) | 0.465 |

23 of the 100 random wirings "passed" the usual paired test on punished cues at p < 0.025.

- **The stated test failed.** At the most careful hemibrain labels, the real wiring's tilt is within what a random fixed wiring with the same degrees shows. The graded-label results of 4.20–4.21, and the small overall differences of 4.17–4.18, are not evidence about the real hemibrain wiring.
- **Not tested here: the large binary-label effects of 4.12–4.16** (punished cues +0.14 to +0.17 with MBON33 counted as punishment). Those are several times the placebo spread, so they would probably clear this test, but they depend on a label that the dopamine data do not support (4.19–4.21).
- **Where the project stands.** Across three hemispheres with data-based labels, only one (male CNS right, 4.24) shows a valence tilt beyond random wiring. The anatomy is consistent across all five hemispheres examined (visual KCs concentrate on MBON27, 19, 33 and 35), but in this model that concentration produces a learning effect larger than random wiring in only one of them. The honest conclusion is that this model does not show that the real KC→MBON wiring changes visual learning in a way a random wiring of the same degrees would not.

*Data: `placebo7_hemibrain_seeds6200-6219.csv`.*

### 4.26 Placebo on the original binary-label hemibrain effect (`placebo7_malecns.py --dataset hemibrain --labels binary`, seeds 6300–6319)

**Why.** Section 4.25 tested the hemibrain only at its most careful labels. The project's largest effect, +0.14 to +0.17 on punished visual cues (4.12–4.16), uses binary labels with MBON33 counted as punishment, and was never compared with random fixed wirings.

**Stated before the run** (in the script, commit b584ebb). Same 100 random fixed wirings as 4.24–4.25, 20 fresh task seeds, with the 4.15 setup: binary labels, η 0.1, ρ 0.01, clean inputs. Primary: empirical two-sided p < 0.05 on auc_nonodor_bad (wiring minus fresh shuffle), connectome higher. Secondary: auc_nonodor_good, connectome lower. **Shlok's prediction, posted before the run: the aversive effect will beat the 100 random wirings. Claude's: the same (pass), with the caveat that random wirings might scatter more at η 0.1.**

| Hemibrain, binary labels, wiring minus fresh shuffle, 20 seeds | Real connectome | Placebo wirings: SD (2.5th to 97.5th percentile) | Empirical p |
|---|---|---|---|
| Punished cues (primary) | +0.079 | 0.133 (−0.252 to +0.160) | **0.525** (52 of 100 as extreme) |
| Rewarded cues | −0.026 | 0.128 (−0.253 to +0.182) | 0.842 |
| All non-odor cues | +0.027 | 0.060 (−0.141 to +0.096) | 0.653 |

32 of the 100 random wirings "passed" the usual paired test on punished cues at p < 0.025.

- **The stated test failed, and both predictions were wrong.** At η 0.1, random fixed wirings differ from each other about three to six times as much as at η 0.003 (SD 0.133 against 0.022–0.049). An effect of +0.17 that looked large against seed noise is ordinary against wiring-to-wiring variation at this learning rate.
- **The real wiring did reach the ceiling here, as before** (punished cues 0.983, against 0.990 in 4.15). The difference was smaller than in 4.15 (+0.079 against +0.168) because the fresh shuffles happened to score higher on these 20 seeds (0.904 against 0.822).
- **A flaw in the placebo statistic, found after the run.** Each wiring is compared with fresh shuffles *of itself*, so every wiring gets a different set of fresh shuffles, and their seed-to-seed noise (SD 0.18 per seed at η 0.1) is added to every placebo value. Ranking wirings by their own score removes that noise. *Exploratory, not the stated test:* by own score on punished cues, the real hemibrain wiring (0.983) is beaten by 2 of 100 random wirings (12 of 100 reach 0.95); two-sided p around the placebo median = 0.198, one-sided p = 0.030. Re-ranked the same way, the earlier placebos give: hemibrain graded 0.356; male CNS left 0.050 (4 of 100 wirings lower); male CNS right 0.010 (none lower). So the conclusions of 4.24–4.25 do not change, but the male CNS left hemisphere is at the edge rather than clearly null. Future placebo tests should use the wiring's own score as the statistic.
- **Across random wirings, better punished learning goes with worse rewarded learning** (correlation −0.57 over the 100 placebos). The valence trade-off of 4.15–4.16 is therefore a general property of how a fixed wiring is drawn, not something special to the real one.
- **Where the project stands.** No hemibrain result, under any label scheme, has beaten random wiring on a stated test. Only the male CNS right hemisphere has.

*Data: `placebo7_hemibrain_binary_eta0.1_rho0.01_seeds6300-6319.csv`.*

### 4.27 Male CNS left hemisphere, more seeds and a cleaner statistic (`placebo7_malecns.py --stat own`, seeds 6400–6459)

**Why.** In 4.24 the left hemisphere failed the placebo test (p = 0.21, 20 seeds). Section 4.26 then found that the "wiring minus fresh shuffle" statistic adds noise, and an exploratory re-rank by each wiring's own score put the left hemisphere at p = 0.050. That re-rank was a look at data already seen, so it needed a new test on fresh seeds.

**Stated before the run** (in the script, commit d308cd6). Same 100 random fixed wirings, 4.22 settings (graded mushroom-body-only labels, η 0.003, ρ 0.1, clean inputs), 60 fresh task seeds, with no fresh shuffles: every wiring runs exactly the same 60 tasks. Statistic: each wiring's own mean score. Primary: auc_nonodor_bad, connectome below the placebo median, empirical two-sided p < 0.05 (distance from the median). Secondary: auc_nonodor_good, connectome above the median. **No prediction was posted before the run.** Shlok wrote "the left CNS will lose" after seeing the output, so it is not counted.

| Male CNS left, each wiring's mean over 60 seeds | Real connectome | Placebo wirings: median, SD (2.5th to 97.5th percentile) | Placebos lower / higher | Empirical p |
|---|---|---|---|---|
| Punished cues (primary) | 0.829 | 0.928, 0.038 (0.838 to 0.974) | 2 / 98 | **0.030** |
| Rewarded cues | 0.962 | 0.941, 0.035 (0.851 to 0.979) | 84 / 16 | 0.465 |
| All non-odor cues (no test) | 0.896 | 0.928, 0.010 (0.905 to 0.943) | 1 / 99 | 0.020 |

- **The stated test passed.** On fresh seeds, with the cleaner statistic, the left hemisphere's real wiring is worse at avoiding punished visual cues than 98 of 100 random wirings with the same degrees. Together with the right hemisphere (4.24, p = 0.010), the punished-cue deficit is beyond random wiring in **both male CNS hemispheres**.
- **The reward side is not special.** On rewarded cues the real wiring is above the median but inside the random range (p = 0.47). In both male hemispheres the robust finding is a *deficit on punished visual cues*, not a gain on rewarded ones. The "tilt toward reward" wording of 4.22–4.23 should be narrowed to that.
- **Overall visual learning is also worse than almost any random wiring** (1 of 100 lower, no test).
- **Caveats.** (1) The left hemisphere has now had two stated tests: one failed with the noisier statistic (4.24), one passed with the cleaner one. The second was chosen after an exploratory look, though on fresh seeds and stated in advance. (2) The right hemisphere has not been re-run with this statistic; its 4.24 result already passed with the noisier one. (3) The hemibrain still fails under every label scheme (4.25–4.26), so this is one fly, two hemispheres, not a general result. (4) p = 0.030 is close to the threshold; with 100 placebos the smallest possible p is 0.010.

*Data: `placebo7_malecns_left_100x60_own_seeds6400-6459.csv`.*

### 4.28 Is it the cell-type pattern or the individual cells? Cell-type-preserving placebo (`placebo7_malecns.py --placebo celltype --stat own`, seeds 6500–6659)

**Why.** Sections 4.24 and 4.27 compared the male CNS wiring with random wirings that keep only each neuron's number of connections. Those random wirings also destroy the known cell-type pattern: visual KCs (mostly KCγd and KCαβp) send most of their output to MBON27, 19, 33 and 35 (Li et al., 2020; Rubin & Aso, 2024). This test asks whether the punished-cue deficit needs anything beyond that pattern.

**Stated before the run** (in the script, commit d402a0e). 100 placebo wirings (seeds 910000–910099) made by the same pairwise swaps, but only between connections whose KCs are in the same group (KC type × visual/odor channel; 20 groups left, 18 right). Every KC keeps its number of connections, and every group keeps exactly how many connections it sends to each MBON. These placebos keep 87–88% of the real connections (degree-only random wirings keep 38–40%). 60 fresh task seeds per hemisphere; statistic and test as in 4.27. Primary, per hemisphere: auc_nonodor_bad, two-sided p < 0.05. **Claude's prediction, before the run: fail in both hemispheres. Shlok did not post a prediction.**

| Male CNS, each wiring's mean over 60 seeds | Real connectome | Cell-type placebos: median, SD (2.5th to 97.5th) | Placebos lower / higher | Empirical p |
|---|---|---|---|---|
| Left, punished cues (primary) | 0.834 | 0.852, 0.010 (0.833 to 0.869) | 4 / 96 | **0.059** |
| Right, punished cues (primary) | 0.681 | 0.707, 0.025 (0.659 to 0.755) | 14 / 86 | **0.327** |
| Left, rewarded cues | 0.967 | 0.964, 0.006 | 69 / 31 | 0.574 |
| Right, rewarded cues | 0.978 | 0.970, 0.006 | 93 / 7 | 0.178 |
| Left, all non-odor (no test) | 0.900 | 0.907, 0.003 | 1 / 99 | 0.030 |
| Right, all non-odor (no test) | 0.830 | 0.838, 0.011 | 20 / 80 | 0.386 |

- **The stated test failed in both hemispheres, as predicted.** Once the cell-type pattern is kept, the real wiring is not clearly different from shuffles inside each type. The left hemisphere is close (p = 0.059, real below 96 of 100), the right is not (p = 0.33).
- **Most of the deficit is explained by the type-level pattern.** Compare the medians on punished cues. Left: degree-only random wirings 0.928 (4.27), cell-type placebos 0.852, real 0.834. About 80% of the gap between random wiring and the real wiring is already there once the types keep their MBON targets. Right: degree-only random wirings about 0.93 (4.24, 20 seeds), cell-type placebos 0.707, real 0.681 (0.665 in 4.24): about 90%.
- **What the project can claim, then.** The finding is type-level: the known routing of visual KCs onto a few MBONs, combined with those MBONs' dopamine inputs, makes punished visual cues harder to learn in this model, in both male CNS hemispheres. It is not evidence that the specific cell-to-cell wiring matters. A small remainder below the type level (left p = 0.059) is possible but not shown.
- **Caveat.** The groups use the dataset's KC type labels plus the visual/odor split. A finer grouping (for example by which visual input each KC receives) would keep even more of the real wiring and would need its own test.

*Data: `placebo7_malecns_left_100x60_own_celltype_seeds6500-6559.csv`, `placebo7_malecns_right_100x60_own_celltype_seeds6600-6659.csv`.*

### 4.29 A third fly: FlyWire (`placebo7_malecns.py --dataset flywire --min_syn 2`, seeds 6700–6859)

**Why.** The male CNS shows a punished-cue deficit beyond random wiring (4.24, 4.27); the hemibrain does not (4.25, 4.26). FlyWire (female, like the hemibrain) asks which way a third fly goes.

**Stated before the run** (in the script, commit ecca28d). FlyWire has about 45–49 KC→MBON synapses per KC against the hemibrain's 165 (4.22). At the usual ≥ 3 synapses the model drops MBON19 and MBON33 on both sides, the neurons the effect runs through. The rule, fixed before any model run on FlyWire: use the threshold whose KC→MBON density is closest to the hemibrain's 17.8%, which is ≥ 2 synapses (18.6% left, 17.6% right in the model), for every connection type. Graded labels from each side's own mushroom-body-only PAM shares (MBON33 0.30 left, 0.27 right). Otherwise as 4.27: 100 degree-preserving random wirings, 60 fresh seeds per side, own-score statistic. Primary, per hemisphere: auc_nonodor_bad, connectome below the placebo median, two-sided p < 0.05. **Claude's prediction, before the run: fail in both, because FlyWire's MBON33 share is close to the hemibrain's and below the male CNS's. Shlok did not post a prediction.**

| FlyWire, each wiring's mean over 60 seeds | Real connectome | Placebo wirings: median, SD (2.5th to 97.5th) | Placebos lower / higher | Empirical p |
|---|---|---|---|---|
| Left, punished cues (primary) | 0.819 | 0.940, 0.057 (0.780 to 0.981) | 6 / 94 | **0.069** |
| Right, punished cues (primary) | 0.924 | 0.937, 0.032 (0.854 to 0.978) | 35 / 65 | **0.703** |
| Left, rewarded cues | 0.983 | 0.923, 0.050 | 97 / 3 | 0.228 |
| Right, rewarded cues | 0.956 | 0.942, 0.043 | 72 / 28 | 0.673 |
| Left, all non-odor (no test) | 0.901 | 0.919, 0.021 | 21 / 79 | 0.307 |
| Right, all non-odor (no test) | 0.940 | 0.933, 0.016 | 73 / 27 | 0.535 |

- **The stated test failed in both hemispheres, as predicted.** The left side points the same way as the male CNS and is close (real below 94 of 100, p = 0.069); the right side is near the middle of the random range.
- **The cell-type secondary was not run**, as stated (it was to run only on a hemisphere that passed).
- **Tally across the project's placebo tests on punished visual cues:** beyond random wiring in 2 of 5 hemispheres (male CNS left and right); within the random range in the hemibrain and both FlyWire hemispheres, with FlyWire left and the cell-type test on the male CNS left both near the threshold (p = 0.069, 0.059).
- **What separates the flies is not settled.** Both females fail and the male passes, and the male also has higher MBON33 dopamine shares, so sex and labels are confounded. FlyWire also needed a lower threshold, and its random wirings spread more widely (SD 0.057 and 0.032 against 0.038 in the male CNS left), which makes any effect harder to detect.
- **Implication for the claim.** The type-level deficit of 4.24–4.28 holds in one fly, not across flies. It should be stated as a property of the male CNS wiring in this model, with two female connectomes not showing it beyond random wiring.

*Data: `placebo7_flywire_left_syn2_100x60_own_seeds6700-6759.csv`, `placebo7_flywire_right_syn2_100x60_own_seeds6800-6859.csv`.*

### 4.30 Is it the male wiring or the male dopamine label? MBON33 label swap (`placebo7_malecns.py --mbon33_share`, seeds 7100–7259)

**Why.** The punished-cue deficit beats random wiring in both male CNS hemispheres (4.24, 4.27) but in neither female connectome (4.25, 4.26, 4.29). The male CNS also gives MBON33 a larger share of reward (PAM) dopamine (0.39 left, 0.34 right) than FlyWire (0.30, 0.27) or the corrected hemibrain (0.285), so male wiring and male labels were confounded.

**Stated before the run** (in the script, commit 87f23c8). Male CNS wiring and every other label unchanged; only MBON33's PAM share set to FlyWire's value for the same side (0.30 left, 0.27 right), in the real wiring and all 100 random wirings. 60 fresh seeds per side, 4.27 settings and statistic. Primary, per hemisphere: auc_nonodor_bad below the placebo median, two-sided p < 0.05. **Shlok's prediction, posted before the test was written: survives, "since there must be a difference between male MBON33 neurons compared to females". Claude's: mixed (left fails, right survives).**

| Male CNS, MBON33 at FlyWire's share | Real connectome | Placebo wirings: median, SD | Placebos lower / higher | Empirical p | Before the swap (4.27 / 4.24 re-ranked) |
|---|---|---|---|---|---|
| Left, punished cues (primary) | 0.875 | 0.934, 0.035 | 10 / 90 | **0.109** | 0.829 vs 0.928, p = 0.030 |
| Right, punished cues (primary) | 0.737 | 0.921, 0.052 | 0 / 100 | **0.010** | 0.665 vs 0.928, p = 0.010 |
| Left, rewarded cues | 0.963 | 0.936, 0.033 | 85 / 15 | 0.366 | |
| Right, rewarded cues | 0.983 | 0.920, 0.049 | 100 / 0 | 0.139 | |
| Left / right, all non-odor (no test) | 0.919 / 0.860 | 0.930 / 0.915 | 17 / 4 lower | 0.248 / 0.050 | |

- **Mixed, as Claude predicted; Shlok's "survives" held for the right hemisphere only.** On the right, the real wiring is still worse on punished cues than all 100 random wirings with the female-like label. On the left, the gap to the random median shrank from about 0.10 to 0.06 and is no longer beyond the random range.
- **The label explains part of the effect, not all of it.** The gap to the random median shrank by roughly 40% on the left and 30% on the right. So the male CNS's higher MBON33 dopamine share is one reason it differs from the female connectomes, but the right hemisphere's wiring carries a deficit of its own.
- **That leaves the right hemisphere as the one robust case.** It passes every placebo test with degree-preserving random wirings, with either MBON33 label. It is also the hemisphere with no MBON02 (4.22), which is still untested as a reason.
- **Caveats.** Only MBON33 was swapped; MBON11 also differs (male 0.12 / 0.10, FlyWire 0.04 / 0.07). The cell-type placebo was not repeated with the swapped label. Sex and dataset (lab, reconstruction method) remain confounded: there is one male fly.

*Data: `placebo7_malecns_left_mbon33-0.3_100x60_own_seeds7100-7159.csv`, `placebo7_malecns_right_mbon33-0.27_100x60_own_seeds7200-7259.csv`.*

### 4.31 Does the missing MBON02 explain the right hemisphere? (`placebo7_malecns.py --drop_mbon MBON02`, seeds 7300–7359)

**Why.** The male CNS right hemisphere is the one case that beats random wiring under every test so far (4.24, 4.30). It is also the only hemisphere with no MBON02: both MBON02 neurons (reward compartment β2β′2a, PAM share 1.0) draw on the left mushroom body (4.22).

**Stated before the run** (in the script, commit 14c6fdc). Remove both MBON02 neurons from the left hemisphere, so it matches the right, and repeat the 4.27 test (left's own labels; 100 random wirings drawn from the left wiring without MBON02; 60 fresh seeds). Primary: punished cues below the random median with two-sided p < 0.05, **and** at least 0.15 below the median (the left with MBON02 was 0.099 below in 4.27; the right 0.18–0.26). Both → MBON02's absence can explain the right; p < 0.05 but less than 0.15 below → MBON02 is not the main reason. **No prediction was posted before the run.**

| Male CNS left, without MBON02 | Real connectome | Placebo wirings: median, SD | Placebos lower / higher | Empirical p | Distance below median |
|---|---|---|---|---|---|
| Punished cues (primary) | 0.806 | 0.938, 0.040 | 1 / 99 | **0.020** | **0.132** |
| Rewarded cues | 0.974 | 0.936, 0.037 | 97 / 3 | 0.228 | |
| All non-odor (no test) | 0.890 | 0.930, 0.013 | 3 / 97 | 0.040 | |

- **Outcome by the stated rule: MBON02 is not the main reason.** Without MBON02 the left's deficit is beyond random wiring (p = 0.020) and larger than with it (0.132 below the median against 0.099), but short of the 0.15 bar and of the right hemisphere's 0.18–0.26.
- **Roughly how much MBON02 accounts for.** The left–right difference in distance below the median was about 0.16 (0.099 against 0.263, both with each side's own labels). Removing MBON02 closed about 0.03 of it, roughly a fifth. This comparison uses different task seeds (6400–6459 against 7300–7359), so part of the 0.03 may be seed variation.
- **Where the right hemisphere's extra deficit comes from is still open.** Remaining candidates: its lower MBON33 dopamine share is not it (the right is lower than the left, 0.34 against 0.39, yet the swap in 4.30 left it standing), so the likelier source is how its visual KCs are distributed over the punishment MBONs. That would need a per-MBON analysis, not another placebo.

*Data: `placebo7_malecns_left_noMBON02_100x60_own_seeds7300-7359.csv`.*

### 4.32 Which output neuron carries the right hemisphere's deficit? (exploratory: `leverage_malecns.py`, `lesion7_malecns.py`, seeds 7400–7419)

**Both analyses here are exploratory.** Neither was a stated test.

**A first-order estimate does not explain it** (`leverage_malecns.txt`). For each wiring, we estimated how much a punished visual trial lowers approach drive, from how many visual KCs reach each MBON (relative to its in-degree) and that MBON's dopamine share. Across the 100 random wirings this estimate barely predicts the punished-cue score (r = 0.21–0.31). It also predicts that the real wirings should do *well*: the left's estimate is higher than all 100 random wirings'. The real wirings instead score 0.15 (left) and 0.16–0.24 (right) below what the estimate predicts. So the deficit does not come from where visual input goes on a single trial. It must build up over learning.

**A lesion search points to one neuron.** In the right hemisphere, each of the 35 MBON types was removed in turn (all its neurons, from the real wiring and from 10 random wirings rebuilt without it; 20 seeds). The gap between the random median and the real wiring on punished cues was 0.238 with nothing removed.

| Removed | Real, punished cues | Gap to random median | Share of gap closed |
|---|---|---|---|
| nothing | 0.690 | 0.238 | — |
| **MBON27** (γ5d, reward, PAM 1.0) | **0.881** | **0.028** | **88%** |
| MBON13 / MBON14 / MBON15 | 0.71–0.73 | 0.18 | 23–26% |
| MBON33 | 0.640 | 0.306 | −29% (wider) |
| MBON35 / MBON10 | 0.54–0.56 | 0.33 | −40% (wider) |

- **Removing MBON27 removes almost all of the deficit; no other single type comes close.** MBON27 gets about 73% of its KC input from visual KCs (78% on the left), the highest share of any MBON.
- **A candidate mechanism, untested.** MBON27 is a hub where most visual KCs converge. Rewarded visual cues depress those synapses, and because visual cues share KCs, that also raises approach to the punished visual cues. Random wirings spread visual KCs over more MBONs, so less spills over. This would also explain why the real wiring does *better* on rewarded cues.
- **Caveats.** This is a search over 35 conditions with 10 random wirings and 20 seeds each, so the 88% is noisy and selected as the largest. It is confirmed only if it holds on fresh seeds with 100 random wirings (stated test in `placebo7_malecns.py`, seeds 7500–7659). Removing a neuron is not the same as showing it causes the effect in the intact circuit.
- **Shlok's guess (MBON33, "since it connects to the LAL") was posted after the results, so it is not counted.** It also points to a structure outside the model: the model has no downstream circuit such as the lateral accessory lobe (LAL), so a connection there cannot affect these results.

*Data: `leverage_malecns.txt`, `lesion7_malecns_right_summary.csv` and the 36 `placebo7_malecns_right_*10x20_own_seeds7400-7419.csv` files.*

### 4.33 Confirmation: removing MBON27 removes the male CNS deficit (`placebo7_malecns.py --drop_mbon MBON27`, seeds 7500–7659)

**Stated before the run** (in the script, commit f639b4a, after the exploratory search of 4.32). Remove MBON27 from the real wiring and from all 100 random wirings; 60 fresh seeds per side; 4.27 settings and statistic. Primary (right): with MBON27 removed the real wiring is **not** beyond the random range on punished cues (p ≥ 0.05) **and** sits less than 0.10 below the random median (intact: 0.18–0.26 below). Secondary: the same for the left (intact: 0.099 below). **No prediction was posted before the run.**

| Male CNS, MBON27 removed | Real connectome | Random median, SD | Random lower / higher | Empirical p | Distance below median (intact) |
|---|---|---|---|---|---|
| Right, punished cues (primary) | 0.878 | 0.934, 0.055 | 20 / 80 | **0.208** | **0.056** (0.18–0.26) |
| Left, punished cues (secondary) | 0.979 | 0.933, 0.041 | 93 / 7 | **0.198** | **−0.046, above** (0.099) |
| Right, rewarded cues | 0.959 | 0.900 | 95 / 5 | 0.307 | |
| Left, rewarded cues | 0.897 | 0.949 | 12 / 88 | 0.129 | |
| Right / left, all non-odor (no test) | 0.919 / 0.938 | 0.903 / 0.937 | | 0.465 / 0.901 | |

- **Confirmed in both hemispheres.** Without MBON27, the real wiring is within the random range on punished cues on both sides. On the right the gap fell from about 0.24 to 0.056; on the left it reversed sign (the real wiring is now slightly *better* than the random median on punished cues and worse on rewarded ones, neither beyond random).
- **So, in this model, the male CNS punished-cue deficit runs through one output neuron, MBON27** (compartment γ5d, reward dopamine only, the MBON with the largest share of visual-KC input: 73% right, 78% left). The left's flip suggests MBON27 also masks an opposite, smaller tilt in the rest of the wiring.
- **What this does not show.** The candidate mechanism in 4.32 (rewarded-cue depression at the MBON27 hub spilling onto punished cues) is consistent with this but was not tested directly. Removing a neuron shows the effect needs it, not how it works. MBON27 is also present in the hemibrain and FlyWire, where no deficit beyond random wiring was found (4.25, 4.26, 4.29), so MBON27 alone is not enough; something about how the male CNS wires it, or labels its neighbours, is also needed. In real flies, MBON27 is reported to receive visual KC input (Li et al., 2020), but no behavioral role in visual aversive learning is established, and this model has not been compared with behavior.

*Data: `placebo7_malecns_right_noMBON27_100x60_own_seeds7500-7559.csv`, `placebo7_malecns_left_noMBON27_100x60_own_seeds7600-7659.csv`.*

### 4.34 Why does MBON27 matter only in the male CNS? (descriptive, no simulation)

**Correction.** Sections 4.32–4.33 first described MBON27 as compartment α′3. It is **γ5d** (the hemibrain names it MBON27(γ5d)), a reward compartment at the tip of the γ lobe. All numbers are unchanged.

MBON27 is present in all five hemispheres, gets reward dopamine only (PAM share 0.92–1.00), and receives almost all its visual input from KCγd. What differs is **how much of its input is visual**, as the model sees it (KC→MBON connections above the model's synapse threshold):

| MBON27 | Synapse-weighted visual share (all synapses) | Model connections: visual / odor KCs | Visual share of model connections | Deficit beyond random wiring? |
|---|---|---|---|---|
| Male CNS left (≥ 3) | 82% | 97 / 27 | **78%** | yes (4.27) |
| Male CNS right (≥ 3) | 81% | 93 / 35 | **73%** | yes (4.24) |
| Hemibrain (≥ 3) | 73% | 84 / 60 | 58% | no (4.25–4.26) |
| FlyWire left (≥ 2) | 67% | 120 / 84 | 59% | no (4.29, p = 0.069) |
| FlyWire right (≥ 2) | 60% | 116 / 98 | 54% | no (4.29) |

- **The ordering matches the outcomes.** The deficit appears only where MBON27's model input is at least about 73% visual; the three hemispheres at 54–59% do not show it. In the male CNS, MBON27 has far fewer odor-KC connections (27–35, against 60–98). This fits the hub idea of 4.32: the more MBON27 is a visual-only neuron, the more learning on rewarded visual cues at MBON27 spills onto punished visual cues, and the less odor input dilutes it.
- **Part of this is a modeling choice, not anatomy.** The synapse-weighted shares differ less (81–82% against 60–73%) than the thresholded ones, and the share depends strongly on the threshold: at ≥ 3 synapses FlyWire's MBON27 would be 74–85% visual, and at ≥ 5 the hemibrain's would be 73%. FlyWire was run at ≥ 2 because ≥ 3 dropped MBON19 and MBON33 (4.29). So "the male MBON27 is more visual" holds in the raw synapse counts, but the size of the gap the model sees is partly set by the threshold.
- **Five hemispheres, one variable, chosen after seeing the results.** This is a pattern, not a test. *(The causal test in Section 4.35 then showed it is not the mechanism.)* A causal test in the model: change only MBON27's odor-KC connections (remove them in the hemibrain, or add them in the male CNS) and see whether the deficit appears or disappears against random wirings.

### 4.35 Causal test: is MBON27's share of visual input what matters? (`placebo7_malecns.py --mbon27_min_syn`, seeds 7700–7859)

**Stated before the run** (in the script, commit 0e2d990). Only MBON27's KC inputs get a separate synapse threshold; every other connection is unchanged. A: hemibrain (4.21 B labels), MBON27 at ≥ 5 synapses, 84 visual / 31 odor KCs (73% visual, male-like); the deficit should **appear** (p < 0.05). B: male CNS right, MBON27 at ≥ 2, 94 visual / 71 odor KCs (57% visual, hemibrain-like); the deficit should **disappear** (p ≥ 0.05 and less than 0.10 below the random median). Both → the visual share is causal in this model. **Predictions before the run: Claude, B passes and A fails. Shlok, A passes ("the hemibrain's labels strengthen the effect").**

| Punished visual cues | MBON27 visual share | Real | Random median, SD | Random lower / higher | Empirical p | Below median |
|---|---|---|---|---|---|---|
| A. Hemibrain, MBON27 ≥ 5 | 73% | 0.901 | 0.944, 0.031 | 9 / 91 | **0.109** | 0.043 |
| B. Male CNS right, MBON27 ≥ 2 | 57% | 0.747 | 0.931, 0.053 | 2 / 98 | **0.030** | **0.184** |

For comparison, intact: hemibrain 0.019 below the median (4.25 re-ranked, 20 seeds); male CNS right 0.18–0.26 below (4.24, 4.30).

- **Neither part passed, so the visual share is not the cause, and both predictions were wrong.** Diluting the male MBON27 with odor inputs down to the hemibrain's share left the deficit intact (0.184 below the median, beyond 98 of 100 random wirings). Making the hemibrain's MBON27 male-like roughly doubled its gap (0.019 → 0.043) but kept it within the random range.
- **What survives from 4.32–4.34.** The male deficit still needs MBON27 (removing it removes the deficit, 4.33), but not because MBON27's input is mostly visual. The pattern in 4.34 was a correlation across five hemispheres chosen after the fact, and this test shows it is not the mechanism. What remains is *which* visual KCs MBON27 shares with other MBONs, and how strongly: removing MBON27 removes its overlap with every other visual-input MBON, which diluting its odor input does not change. That is the next thing to look at, and it is untested.
- **On the hemibrain.** Even with a male-like MBON27, the hemibrain does not show the deficit beyond random wiring. Whatever separates the male CNS lies elsewhere in its wiring or labels.

*Data: `placebo7_hemibrain_mbon27syn5_100x60_own_seeds7700-7759.csv`, `placebo7_malecns_right_mbon27syn2_100x60_own_seeds7800-7859.csv`.*

### 4.36 Comparison with fly behavior: silencing Kenyon cell groups (`silence7_vogt.py`, seeds 8000–8499)

**The fly data.** Vogt et al. (2014) trained flies to link a color (blue or green) with sugar or with shock, then blocked the output of Kenyon cell groups with *shibire*. Silencing γ KCs (MB009B) impaired both sugar and shock color memory. Silencing α/β KCs (MB008B) did not significantly impair either, "although MB008B-GAL4/UAS-shi^ts1^ flies showed a tendency toward impairment". Silencing α′/β′ KCs (MB186B) did not impair color memory, but did impair shock odor memory (with c305a; their Fig 6B). The flies were mixed males and females.

**Stated before the run** (in the script, commit c3516cb). The model is trained as in 4.27 (real wiring, graded mushroom-body-only labels, eta 0.003, rho 0.1, 2,000 trials). One KC group is then silenced at test: those KCs send nothing to the MBONs, with the same divisor as before, so the rest is not rescaled. Memory strength for a cue is the change in approach drive from before to after training, signed so that learning in the right direction is positive, with the same KCs silenced before and after. Retained = silenced / intact, averaged over 100 seeds. Impaired = retained ≤ 0.50; spared ≥ 0.75; in between = unclear (counts as a failure). PRIMARY, male CNS, both hemispheres, rewarded and punished visual cues (12 checks): γ impaired, α/β spared, α′/β′ spared. The model matches only if all 12 pass. Hemibrain and FlyWire are secondary. Sugar memory is not compared with shock memory: their strength in flies depends on the sugar dose and shock voltage, which the model has no counterpart for. **Prediction before the run: Shlok, "silencing α/β will hurt visual learning" (α/β visual KCs help interpret visual input). Claude made no clean prediction: a 3-seed smoke test had already hinted that punished visual memory sits in KCαβp.**

| Retained (95% CI) | Male L | Male R | Hemibrain | FlyWire L | FlyWire R | Flies |
|---|---|---|---|---|---|---|
| γ silenced, rewarded visual | 0.09 | 0.04 | 0.14 | 0.07 | 0.14 | impaired |
| γ silenced, punished visual | **0.67** (0.61–0.72) | **0.75** (0.67–0.83) | **0.55** | **0.64** | **0.63** | impaired |
| α/β silenced, rewarded visual | 0.91 | 0.96 | 0.86 | 0.93 | 0.90 | spared |
| α/β silenced, punished visual | **0.33** (0.28–0.39) | **0.25** (0.17–0.33) | **0.45** | **0.37** | **0.37** | spared |
| α′/β′ silenced, rewarded / punished visual | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.96 / 0.99 | spared |
| α′/β′ silenced, punished odor (secondary) | 0.70 | 0.77 | 0.92 | 0.99 | 0.98 | impaired |
| Visual checks matching flies | 4 / 6 | 4 / 6 | 4 / 6 | 4 / 6 | 4 / 6 | |

Bold = mismatch with flies. All silenced-all-KCs controls gave 0.00, as they must.

- **The stated test failed, in the same way in all five hemispheres.** Rewarded visual memory matches the flies: it lives almost entirely in γ KCs (KCγd), and silencing α/β or α′/β′ leaves it intact. **Punished visual memory does not match**: in the model it leans on the α/β visual KCs (KCαβp, about a third of the visual KCs). Silencing them removes 55–75% of it, and silencing γ removes only 25–45%. Flies show the opposite pattern: γ needed, α/β not.
- **Shlok's prediction was right for punished cues and wrong for rewarded cues.** His stated reason (α/β KCs read visual input) fits the model's inputs, which give KCαβp visual drive (Li et al., 2020), but has not been checked against the male CNS input data.
- **Why it matters for the main claim.** The deficit that beats random wiring (4.27, 4.33) is on *punished* visual cues, and punished visual memory is exactly where the model departs from fly behavior. So the main result rests on the part of the model that the one available behavioral test contradicts.
- **Caveats on the comparison.** (1) It is not clear that MB008B labels KCαβp. Montague & Baker (2016; ref 17) describe it as "expressed throughout the α/β lobes", and the αβp-specific line is MB371 (Li et al., 2020). Croset et al. (2018, ref 18) used MB008B to label "the αβ subset" of KCs, but their image is a frontal view of the lobes and their cell clusters are not split by αβ subtype, so it does not show whether KCαβp are included. Aso et al. (2014, ref 4) list MB371B, not MB008B, as the αβp line. If MB008B misses KCαβp, the fly result says nothing about them and the mismatch could disappear. This needs the MB008B expression data (dorsal accessory calyx). (2) MB008B showed a trend toward impairment, so "spared" in flies is "not significantly impaired" in about 10–23 groups. (3) The cut-offs 0.50 and 0.75 are ours; the flies' γ block did not abolish memory either. (4) The flies' colors are not the model's random visual cues, and the flies were mixed sexes.
- **What it does not test.** No fly has random wiring, so behavior cannot test "real wiring vs random wiring". This checks whether the model routes visual memory the way flies do.

*Data: `silence7_vogt_malecns_left_seeds8000-8099.csv`, `silence7_vogt_malecns_right_seeds8100-8199.csv`, `silence7_vogt_hemibrain_seeds8200-8299.csv`, `silence7_vogt_flywire_left_seeds8300-8399.csv`, `silence7_vogt_flywire_right_seeds8400-8499.csv`.*

### 4.7 What the evidence supports

| Claim | Evidence | Status |
|---|---|---|
| Sparse KC→MBON wiring learns faster than dense, in this model | Same direction in 6 runs (Fly_Brain3, Fly_Brain4, lr check, replication, Sections 4.8 and 4.9), at every odor-overlap level tested; passed the stated test on fresh seeds | Supported, with the confounds in Section 5 |
| The sparse advantage is only because dense has more trainable weights | A dense network with the same 22,532 weights (shared) was slower, not faster; passed the stated test on fresh seeds (Section 4.8) | Not supported (but weight sharing adds its own handicap) |
| Much of the sparse advantage comes from dense MBONs being ~4× more active | Scaling dense activity down made it faster (p = 0.011) and closed 76% of the gap (CI 36–123%); but scaling the connectome up barely slowed it (Section 4.10) | Partly supported |
| The sparse advantage comes from less interference between similar odors | The gap did not grow as KC codes went from 21% to 77% shared; growth above ~13% ruled out (Section 4.9) | Not supported |
| The real hemibrain wiring beats a degree-matched shuffle | Null in Fly_Brain3, Fly_Brain4, lr check and replication; with two signals and a non-odor channel, the connectome was if anything *slower* on non-odor cues (p = 0.056, Section 4.11) | Not supported |
| With a fly-like dopamine rule, the real wiring beats a degree-matched shuffle on the non-odor channel | +0.041 average score, p = 0.002, 100 fresh seeds, stated in advance; prediction made beforehand (Section 4.12) | Replicated under a shared setting, without normalization, and with corrected labels (Sections 4.13–4.15). With each wiring tuned separately it halved (+0.026, Section 4.17) and, on a wider grid, shrank to +0.007 (p = 0.003, Section 4.18). **Overall advantage: statistically present but very small once each wiring is tuned; mostly a learning-rate effect** |
| ...specifically for aversive learning | Punished non-odor cues: 0.98 vs 0.84 (p < 0.001, stated in advance), and 0.99 vs 0.82 with corrected labels (Section 4.15). Rewarded cues: connectome lower in all five earlier runs, then a stated test on 400 fresh seeds: 0.801 vs 0.855, p < 0.001 (Section 4.16) | Holds with MBON33 labeled punishment, including with each wiring at its own best setting (Section 4.18), **but is within the range of 100 random fixed wirings (p = 0.53, Section 4.26)**. **Reverses when MBON33 is relabeled reward or removed (Section 4.19), and with graded labels from the measured dopamine shares (−0.046 on punished cues, Section 4.20)**: the direction depends on the labels, and data-based labels tilt it toward appetitive, including with FlyWire-corrected shares for MBON11 and MBON33 (−0.058 and −0.020, Section 4.21) |
| With data-based dopamine labels, the real wiring tilts visual learning toward reward, in another fly | Male CNS (male, Janelia), each hemisphere's own wiring and mushroom-body-only dopamine shares, settings not re-tuned, stated in advance, 200 fresh seeds per side: punished cues −0.080 and −0.203, rewarded +0.039 and +0.080, all p < 0.001 (Section 4.22). Visual-KC routing onto MBON27/19/33/35 also replicates in FlyWire (both hemispheres) | **Replicated in 2 of 2 new hemispheres, and survives separate tuning of each wiring** (punished −0.070 / −0.186, rewarded +0.026 / +0.075, Section 4.23). **But a placebo with 100 random fixed wirings (Section 4.24) failed the stated test: the right hemisphere stands out (p = 0.010), the left does not (p = 0.21).** The hemibrain placebo also failed, at data-based labels (p = 0.16, Section 4.25) and at the original binary labels (p = 0.53, Section 4.26). With more seeds and each wiring's own score as the statistic, the male CNS left hemisphere also passes on punished cues (p = 0.030), but not on rewarded cues (p = 0.47) (Section 4.27). A placebo that keeps the cell-type pattern (shuffling only within KC types) is not beaten in either hemisphere (p = 0.059 left, 0.33 right, Section 4.28). FlyWire (a third fly, at ≥ 2 synapses) fails in both hemispheres (p = 0.069, 0.70; Section 4.29). With MBON33 given FlyWire's dopamine share, the male CNS right still passes (p = 0.010) but the left does not (p = 0.11; Section 4.30). Removing MBON02 from the left (the right has none) enlarges its deficit only modestly (0.099 → 0.132 below the random median; Section 4.31). Removing MBON27 instead removes the deficit in both hemispheres (search 4.32, stated confirmation 4.33). Status: **a punished-cue deficit beyond random wiring in both male CNS hemispheres only (2 of 5 hemispheres), explained by the known cell-type routing rather than cell-level wiring; not in the hemibrain; the rewarded-cue gain is not beyond random wiring anywhere** |
| Which KCs connect makes any difference, when KCs differ (gradient descent) | Connectome slower on non-odor cues in pilot and two stated runs (by 650, 590 and 368 episodes); both stated tests p ≈ 0.06 (Section 4.11) | Suggestive, not established |
| Sparsity changes final performance, generalization or reversal | No consistent effect after correction | Not supported |
| The model learns like a fly | Silencing KC groups after training (Section 4.36) vs Vogt et al. (2014): rewarded visual memory needs γ KCs and not α/β or α′/β′, as in flies; punished visual memory leans on α/β (KCαβp) and only partly on γ, the opposite of flies. 4 of 6 checks in all five hemispheres | **Partly: matches for rewarded visual cues, not for punished visual cues** (the cues where the main result lies). Depends on whether the fly α/β line covers KCαβp |

---

## 5. Limitations

1. **One task family.** All results come from one odor-to-arm task with fixed settings (10 odors, 50% overlap, 5 arms). The speed effect may not hold on other tasks.
2. **Gradient learning, not dopamine rules.** Weights are trained by backpropagation with Adam, including the MBON→arm readout. The fly learns at KC→MBON synapses through compartment-specific dopamine signals. The model shares the wiring, not the learning rule.
3. **Parameter count, partly resolved.** Dense has 3.9× more trainable KC→MBON weights than connectome or shuffle. A dense network with the same number of weights, shared between connections, was slower still (Section 4.8), so the extra weights alone do not explain the result. But no dense network can have 22,532 weights without some extra constraint (sharing, freezing, or fewer neurons), and the sharing used here slowed learning on its own (dense_tied vs dense, 360 episodes). The size of the "pure sparsity" effect is therefore not known.
4. **One brain, partial coverage.** The hemibrain is one fly. Its volume cuts off parts of some neurons; MBONs with fewer than 10 KC inputs were dropped (71 → 50 neurons), and the MBON08 type does not appear in the data. The 3-synapse threshold is a choice; results were not checked at other thresholds.
5. **Learning rate chosen for speed.** The lr was tuned on the same metric that was then tested (on different seeds). A different tuning metric could pick a different lr for some conditions.
6. **Not all numbers are saved.** Fly_Brain3 and Fly_Brain4 results were read from console output; only the lr_check runs are saved as CSV files.
7. **One behavioral comparison, partly failed.** The only comparison with fly behavior (Section 4.36, Vogt et al., 2014) matches for rewarded visual memory and fails for punished visual memory.
8. **Small effect relative to variation.** The paired effect size is moderate (d ≈ 0.7), and seed-to-seed variation is large (SD 280 to 470 episodes).
9. **Unnormalized MBON activity.** MBON activity is a raw sum over connected KCs, so denser wiring means more active MBONs. Most of the sparse advantage depends on this choice (Section 4.10). The later connectome-vs-shuffle result (Sections 4.12–4.14) does not.

---

## 6. Interpretation and discussion

### 6.1 Why sparse wiring might learn faster

Three explanations fit the data, and this study cannot choose between them.

1. **Fewer trainable weights.** Dense wiring has 87,950 KC→MBON weights to fit; sparse wiring has 22,532. With the same data and the same learning rate, a smaller set of weights can settle sooner. If this is the whole story, the effect is about parameter count and has nothing to do with biology. **Tested in Section 4.8: not the whole story.** A dense network with the same number of weights was slower, not faster.
2. **Less interference between odors.** About 87 KCs are active for each odor, and the odors overlap by design. In dense wiring every active KC changes every MBON, so learning about one odor also moves the MBON responses to every similar odor, and later learning has to undo it. In sparse wiring each MBON sees only about a quarter of the active KCs, so different MBONs end up responding to different parts of each odor, and an update for one odor disturbs the others less. This is the same idea as the reason sparse KC activity helps flies tell similar odors apart (Lin et al., 2014), applied one layer later.
3. **Different effective step size.** With Adam, every weight moves by about the same amount per update. Because MBON activity is a sum over its connected active KCs, one update moves a dense MBON's output roughly four times as much as a sparse MBON's. The two conditions may therefore effectively be learning at different rates, even at the same nominal learning rate. The learning-rate check (Section 4.5) makes this less likely to be the whole story, because dense at its own best rate was still slower than sparse at its best rate. It does not rule it out: at the lowest rate tested (0.003), dense was actually faster than the connectome (1,655 vs 2,015 episodes), so the comparison clearly depends on step size.

**Experiments that separate them.** Explanation 1 predicts that a dense network with only 22,532 trainable weights learns as fast as the connectome; explanations 2 and 3 predict it stays slow. An earlier draft of this section proposed freezing all but 22,532 dense weights and said explanation 2 predicts that network stays slow "because every connection still carries signal". That was wrong: a frozen weight never changes, so the frozen network's updates touch the same weights as the connectome's, and explanation 2 predicts it learns about as fast. The test actually used shares weights instead (Section 4.8). It ruled out explanation 1 as the whole story but cannot separate 2 from 3, because the shared-weight network both interferes like dense and takes dense-sized steps. The overlap test was then run (Section 4.9): the gap did not grow with overlap, which counts against explanation 2. Explanation 3 is not confirmed either: lowering dense's learning rate made it slower, not faster (Section 4.5), which a simple "dense steps are too big" story does not predict. Measurement then pointed to a fourth explanation that was not on this list: dense MBONs are about four times as active, because each sums four times as many active KCs. Scaling dense activity down removed most of its disadvantage (Section 4.10). This is related to explanation 3 but is not the same thing: it concerns the size of the input the readout learns from, not the size of each KC→MBON update. It does not explain everything, because a connectome network scaled up to dense activity stayed faster than dense. Explanation 2 also predicts that the sparse advantage grows as odors overlap more (raise `OVERLAP`) and disappears when odors do not overlap at all. Explanation 3 can be checked directly by measuring how much each MBON's output changes per update in each condition.

### 6.2 Why the specific wiring did not matter here

The degree-preserving shuffle keeps how many MBONs each KC contacts and how many KCs each MBON hears. What it destroys is the block structure: in the real fly, KCs of each class (γ, α′β′, αβ) contact the MBONs of particular compartments. For that structure to matter, the blocks would have to carry different information or learn differently. In this model neither is true:

- **The KC classes hear nearly the same odors.** In the hemibrain data, the glomerular input of the three classes is 81–93% similar, consistent with the random PN→KC convergence found by Caron et al. (2013). If every class sees roughly the same odor information, it should not matter much which class feeds which MBON.
- **Every synapse learns by the same rule.** In the fly, each compartment has its own dopamine neurons, learns at its own speed and stores different kinds of memory. Here all KC→MBON weights are trained by one gradient with one learning rate, so a compartment has nothing that makes it special.
- **The readout can undo any assignment.** The MBON→arm layer is learned and dense. Whatever mix of KCs an MBON happens to receive, the readout can learn how to use it.

Our best guess is that the second matters most. The real circuit's block structure exists to route different reward signals to different compartments, and this model has only one reward signal.

**Update after Section 4.11.** Adding separate reward and punishment signals was not enough on its own; the hemibrain shows that odor KCs of every class reach reward and punishment MBONs in similar proportions. What the shuffle does destroy is the concentration of the non-odor KCs onto a few MBONs, and adding a non-odor input channel produced the first hint that *which* KCs connect matters: in the opposite direction from the prediction.

**Update after Sections 4.24–4.28.** The dopamine model did make the wiring matter, but at the level this subsection anticipated: which KC *types* feed which compartments. Shuffling cells within each type leaves the effect intact (Section 6.6).

### 6.3 What the null result does and does not show

A null result is not proof that the wiring has no effect; it is a statement about how large an effect could have been missed. Pooling the two runs that used the same settings (seeds 0–19 and 40–59, learning rate 0.03), the real wiring took on average 20 episodes *longer* than the shuffle to reach criterion, with a 95% confidence interval from 70 episodes faster to 113 episodes slower. So in this model the real wiring is at most about 70 episodes (9%) faster than a shuffle with the same degrees. A larger advantage is ruled out; a small one is not. (This pooled analysis was done after the fact and is descriptive.)

What the null does *not* show is that the real wiring is unimportant in the fly. It shows that this model gives the wiring no reason to matter. A model in which it could matter would need at least one of: compartment-specific learning (different dopamine signals or learning rates per compartment), KC classes that receive different input, or a task with several kinds of reward, such as appetitive and aversive outcomes.

### 6.4 Relation to prior theory

Litwin-Kumar et al. (2017) studied the input side of the KCs and found that sparse input connectivity gives the richest KC representation, while dense input connectivity can win when those input synapses are themselves trained by supervised learning. This study kept the input side fixed and real, and changed the output side, which is trained by a supervised-like gradient. The two results are therefore about different layers and do not test each other. If anything, their finding that supervised training favors dense wiring makes our result a little surprising, which was a reason to take explanation 1 (parameter count) seriously before claiming anything about sparsity itself. Section 4.8 tested it, and parameter count alone did not explain the result.

The closest prior model, Liu (2026), used FlyWire's olfactory wiring and found that real-wiring advantages can shrink or reverse when each wiring is tuned separately. The path of this project matches that warning: the hemibrain's overall advantage shrank from +0.041 to +0.007 under separate tuning (Section 4.18), and every hemibrain effect fell within the range of random wirings (Sections 4.25–4.26). The anatomy behind the surviving male CNS result, visual KCs converging on MBON27, 19, 33 and 35, was described by Li et al. (2020) and Rubin & Aso (2024). What this project adds is a model test that this type-level routing, with measured dopamine inputs, changes learning beyond what random wiring does, in one of the two flies that could be modeled.

### 6.5 What went wrong in the process, and what it taught

One run (Section 4.5, seeds 20–39) appeared to show that the real wiring learns *worse* than both controls. It was an artifact: the rule for choosing each condition's learning rate picked 0.1 for the connectome over 0.03 because of a 5-episode difference, which is noise. Two lessons follow. A tuning rule needs a tie margin, so that a meaningless difference cannot change the setting. And a surprising result should be checked against the settings that produced it before it is believed. The confirmatory test was designed after this mistake: one comparison, one fixed learning rate, fresh seeds, a threshold stated in advance.

A second mistake was in the reasoning, not the code. The control first proposed for parameter count (freeze the extra dense weights) could not have answered the question, and the report said it could. It was caught by asking, before running anything, "what does each explanation predict *this exact network* will do?" When two explanations predict the same outcome, the experiment cannot tell them apart, however carefully it is run. Even after that, the frozen network's behavior was predicted wrongly (it was much slower, not about as fast). A prediction written down in advance is useful precisely because it can turn out wrong.

The largest mistake was in the statistics, and it lasted twelve sections. The connectome-vs-shuffle paired test passed again and again at p < 0.001, and each pass felt like more evidence. It was not, because every repeat made the same lenient comparison (Section 6.6). The lesson: before trusting a test, ask what a *placebo* would score on it. Here, a random fixed wiring run through the identical test would have revealed the problem at Section 4.12. A smaller version of the same mistake followed: the first placebo statistic subtracted each wiring's own fresh shuffles, which added noise, and was found only after three placebo runs (Section 4.26).

### 6.6 What the placebo tests changed

**Why the paired test misled.** From Section 4.12 to 4.23, every comparison put *one* fixed wiring (the connectome) against a *new* shuffle on each seed. Many seeds make the p-value small, but they only vary the task and the shuffle, never the real wiring. So "p < 0.001" meant "this wiring differs from an average shuffle", and any single fixed wiring does: about a third of 100 random fixed wirings passed the same test (Sections 4.24–4.26). Repeating the test on more seeds, or in another connectome, could not fix this, because every repeat made the same comparison. The right question was always "is the real wiring unusual *among* wirings like it?", which needs many wirings, not many seeds.

**How much a fixed wiring varies depends on the settings.** At the gentle learning rate of Sections 4.18–4.28 (η 0.003), random wirings spread by about 0.02–0.05 on punished cues. At the fast rate of Sections 4.12–4.16 (η 0.1), they spread by 0.13. That is why the project's largest effect, +0.17, was ordinary (Section 4.26): it was large against seed noise, not against wiring noise.

**A ladder of controls.** Each placebo asks a narrower question. Random wirings with the same degrees ask whether the real wiring is unusual at all; the male CNS passes, the hemibrain does not. Shuffles within each KC type ask whether it is unusual *beyond its cell types*; the male CNS does not pass (Section 4.28). So the claim sits on the rung between them: the type-level routing matters in this model, the cell-level detail does not. In the hemibrain, a within-type shuffle keeps 93% of the real connections (Section 4.17), so there was little room for a cell-level effect there either.

**Why the male CNS differs from the hemibrain and FlyWire is not known.** FlyWire also fails (Section 4.29), so the male is the odd one out. Part of it is the dopamine label: with FlyWire's MBON33 share, the male deficit shrinks by about a third and the left hemisphere no longer passes, while the right still does (Section 4.30). Other candidate reasons, untested: different dopamine shares (MBON33 0.285 in the corrected hemibrain labels against 0.39 and 0.34 in the male CNS), fewer visual KCs in the male CNS (145 against 168 per side), sex, and the hemibrain's truncated neurons (Section 4.21). The male CNS right hemisphere, which shows the largest effect, also has no MBON02 (Section 4.22).

**The valence trade-off is generic.** Across random wirings, better learning on punished cues goes with worse learning on rewarded ones (correlation −0.57, Section 4.26). A trade-off alone is therefore not a sign of anything special about the real wiring; only its size, compared with random wirings, is.

### 6.7 The claim, in one sentence

In a model of the fly mushroom body with a dopamine-gated learning rule, the known routing of visual Kenyon cells onto a few output neurons, together with those neurons' measured dopamine inputs, made punished visual cues harder to learn than 100 random wirings with the same degrees did, in both hemispheres of the male CNS connectome but not in the hemibrain or FlyWire, and the effect survived shuffling individual cells within each Kenyon cell type, so it lies in the cell-type pattern, not in cell-level wiring; earlier gradient-trained versions showed only that sparse wiring learns faster than dense, mostly because dense output neurons are more active.

<details>
<summary><i>How this section is built</i></summary>

- **Each subsection answers one question** the results leave open. The discussion is not a second results section; it explains the results and says how sure we are.
- **Several explanations, not one.** 6.1 gives three explanations and, for each, a prediction that would tell it apart from the others. An explanation that predicts nothing new cannot be checked, so it is only a story.
- **Use the data you have.** 6.2 uses a number from your own fetch script (the 81–93% similarity) instead of a general argument. Specific evidence beats plausible reasoning.
- **Quantify a null.** 6.3 turns "no significant difference" into "at most 9% faster", using a confidence interval. "Not significant" alone does not tell anyone whether the effect is absent or the experiment was too small to see it.
- **Say when an analysis was done after the fact.** The pooled interval is labeled descriptive because it was not planned. The planned test is the one that counts.
- **Report the mistake.** 6.5 tells the reader about the invalid run and what changed because of it. This makes the confirmatory result more believable, not less.
- **End with one sentence that survives the limitations.** Check it by reading Section 5 and asking whether any limitation makes the sentence false. If one does, reword the sentence.
</details>

---

## 7. Next steps

In order of priority:

0. **Placebo-based tests (added after Sections 4.24–4.25).** The paired seed test is too lenient for wiring claims; use the placebo p-value as the primary statistic from now on. Done: male CNS (right passes, left fails) and hemibrain at graded labels (fails). Open: (a) done in Section 4.27: with 60 seeds and the own-score statistic, the male CNS left passes on punished cues (p = 0.030); still open: re-run the right hemisphere with the same statistic; (b) done in Section 4.26: the binary-label hemibrain effect fails too (p = 0.53); (d) rank wirings by their own score, not by the difference from fresh shuffles of themselves (Section 4.26); (c) why only the male right hemisphere stands out (it lacks MBON02).
1. **Bridge to biology.** Normalization is ruled out (Section 4.14). The remaining questions are about flies, not the model: (a) what the non-odor KCs actually sense (the hemibrain inputs are mostly untyped; check the FlyWire whole-brain connectome, which traces their upstream neurons further); (b) whether flies are known to use the γ2 / α2p3p / γ2γ3 compartments for non-olfactory aversive learning (visual or thermal punishment), which would turn the model's result into a testable prediction. A useful model-side check: replace the fixed valence readout with one weighted by each MBON's real output connectivity.
2. **Vary odor overlap.** Done (Section 4.9): the advantage did not depend on overlap.
3. **Compartment-specific learning.** Give each MBON compartment its own learning rate or its own reward signal, including an aversive one. This gives the real wiring a reason to matter and is the most direct test of the original question.
4. **Save everything.** Write every run's per-seed results to CSV, so that Sections 4.3 and 4.4 can be completed and nothing depends on console output.
5. **Check the synapse threshold.** Repeat the confirmatory comparison with connections defined at ≥ 1, 5 and 10 synapses.
6. **Compare with flies.** Find published odor-learning and reversal curves from real flies and compare their shape with the model's.

<details>
<summary><i>How this section is built</i></summary>

- Ordered by what most changes the conclusions, not by what is easiest or most interesting.
- Each step says what it tests and how its result would be read. A next step without a predicted outcome is a wish, not a plan.
- Every step traces back to a specific limitation (Section 5) or open question (Section 6). If a next step does not connect to anything earlier in the report, ask why it is there.
</details>

---

## References

Verified against PubMed.

1. Litwin-Kumar A, Harris KD, Axel R, Sompolinsky H, Abbott LF. Optimal degrees of synaptic connectivity. *Neuron.* 2017;93(5):1153–1164.e7. [doi:10.1016/j.neuron.2017.01.030](https://doi.org/10.1016/j.neuron.2017.01.030)
2. Scheffer LK, Xu CS, Januszewski M, et al. A connectome and analysis of the adult *Drosophila* central brain. *eLife.* 2020;9:e57443. [doi:10.7554/eLife.57443](https://doi.org/10.7554/eLife.57443)
3. Li F, Lindsey JW, Marin EC, et al. The connectome of the adult *Drosophila* mushroom body provides insights into function. *eLife.* 2020;9:e62576. [doi:10.7554/eLife.62576](https://doi.org/10.7554/eLife.62576)
4. Aso Y, Hattori D, Yu Y, et al. The neuronal architecture of the mushroom body provides a logic for associative learning. *eLife.* 2014;3:e04577. [doi:10.7554/eLife.04577](https://doi.org/10.7554/eLife.04577)
5. Caron SJC, Ruta V, Abbott LF, Axel R. Random convergence of olfactory inputs in the *Drosophila* mushroom body. *Nature.* 2013;497(7447):113–117. [doi:10.1038/nature12063](https://doi.org/10.1038/nature12063)
6. Lin AC, Bygrave AM, de Calignon A, Lee T, Miesenböck G. Sparse, decorrelated odor coding in the mushroom body enhances learned odor discrimination. *Nat Neurosci.* 2014;17(4):559–568. [doi:10.1038/nn.3660](https://doi.org/10.1038/nn.3660)
7. Hige T, Aso Y, Modi MN, Rubin GM, Turner GC. Heterosynaptic plasticity underlies aversive olfactory learning in *Drosophila*. *Neuron.* 2015;88(5):985–998. [doi:10.1016/j.neuron.2015.11.003](https://doi.org/10.1016/j.neuron.2015.11.003)
8. Vogt K, Aso Y, Hige T, et al. Direct neural pathways convey distinct visual information to *Drosophila* mushroom bodies. *eLife.* 2016;5:e14009. [doi:10.7554/eLife.14009](https://doi.org/10.7554/eLife.14009)
9. Marin EC, Büld L, Theiss M, et al. Connectomics analysis reveals first-, second-, and third-order thermosensory and hygrosensory neurons in the adult *Drosophila* brain. *Curr Biol.* 2020;30(16):3167–3182. [doi:10.1016/j.cub.2020.06.028](https://doi.org/10.1016/j.cub.2020.06.028)
10. Liu Y. When does the real wiring win? Testing connectome structure–function claims against unmeasured physiology. arXiv:2611.14508, 2026 (preprint, not peer reviewed). [arxiv.org/abs/2611.14508](https://arxiv.org/abs/2611.14508)

11. Rubin GM, Aso Y. New genetic tools for mushroom body output neurons in *Drosophila*. *eLife.* 2024;13:RP90523. [doi:10.7554/eLife.90523](https://doi.org/10.7554/eLife.90523)
12. Vogt K, Schnaitmann C, Dylla KV, et al. Shared mushroom body circuits underlie visual and olfactory memories in *Drosophila*. *eLife.* 2014;3:e02395. [doi:10.7554/eLife.02395](https://doi.org/10.7554/eLife.02395)

13. Dorkenwald S, Matsliah A, Sterling AR, et al. Neuronal wiring diagram of an adult brain. *Nature.* 2024;634(8032):124–138. [doi:10.1038/s41586-024-07558-y](https://doi.org/10.1038/s41586-024-07558-y). Data: FlyWire v783, Zenodo 10.5281/zenodo.10676866 (CC BY 4.0).
14. Schlegel P, Yin Y, Bates AS, et al. Whole-brain annotation and multi-connectome cell typing of *Drosophila*. *Nature.* 2024;634(8032):139–152. [doi:10.1038/s41586-024-07686-5](https://doi.org/10.1038/s41586-024-07686-5). Data: github.com/flyconnectome/flywire_annotations.
15. Berg S, Beckett IR, Costa M, Schlegel P, et al. Sexual dimorphism in the complete connectome of the *Drosophila* male central nervous system. *bioRxiv* [preprint, **not peer-reviewed**]. Posted 2025 Oct 30. [doi:10.1101/2025.10.09.680999](https://doi.org/10.1101/2025.10.09.680999). PubMed 41279223. Data: male CNS v1.0, Janelia (neuPrint dataset male-cns:v1.0).
16. Vogt K, Schnaitmann C, Dylla KV, Knapek S, Aso Y, Rubin GM, Tanimoto H. Shared mushroom body circuits underlie visual and olfactory memories in *Drosophila*. *eLife.* 2014;3:e02395. [doi:10.7554/eLife.02395](https://doi.org/10.7554/eLife.02395).
17. Montague SA, Baker BS. Memory elicited by courtship conditioning requires mushroom body neuronal subsets similar to those utilized in appetitive memory. *PLoS One.* 2016;11(10):e0164516. [doi:10.1371/journal.pone.0164516](https://doi.org/10.1371/journal.pone.0164516).
18. Croset V, Treiber CD, Waddell S. Cellular diversity in the *Drosophila* midbrain revealed by single-cell transcriptomics. *eLife.* 2018;7:e34550. [doi:10.7554/eLife.34550](https://doi.org/10.7554/eLife.34550).

References 8–12 are taken from `LITREVIEW.md`, which has the full list. References 13–15 were added with Section 4.22 and have not yet been checked in full against PubMed (authors and page ranges to confirm).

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
python3.13 dense_control.py                                         # Section 4.8 → dense_control_seeds60-79.csv
python3.13 overlap_sweep.py                                         # Section 4.9 → overlap_sweep_seeds80-99.csv
python3.13 scale_check.py                                           # Section 4.10 → scale_check_seeds110-129.csv
python3.13 fetch_dan_mbon.py       # → dan_mbon.npz, kc_other_input.csv (Section 4.11)
python3.13 Fly_Brain5.py                                            # Section 4.11 → fly_brain5_seeds130-149.csv
python3.13 Fly_Brain5.py --seed_start 150 --seeds 40               # Section 4.11 rerun → fly_brain5_seeds150-189.csv
python3.13 Fly_Brain6.py                                            # Section 4.12 → fly_brain6_seeds190-289.csv
python3.13 mechanism6.py                                            # Section 4.13 mechanism (descriptive)
python3.13 Fly_Brain6.py --seed_start 290 --seeds 100               # Section 4.13 replication
python3.13 Fly_Brain6.py --seed_start 390 --seeds 100 --overlap 0.25
python3.13 Fly_Brain6.py --seed_start 490 --seeds 100 --eta 0.05 --rho 0.005
python3.13 Fly_Brain6.py --seed_start 590 --seeds 100 --norm none   # Section 4.14
python3.13 Fly_Brain6.py --seed_start 700 --seeds 100 --inputs clean  # Section 4.15
python3.13 Fly_Brain6.py --seed_start 1000 --seeds 400 --inputs clean # Section 4.16
python3.13 tune6.py                                                 # Section 4.17
python3.13 tune6.py --etas 0.003 0.01 0.03 0.1 --rhos 0.01 0.03 0.1 0.3 --tune_start 2000 --test_start 2100   # Section 4.18
python3.13 Fly_Brain6.py --seed_start 2300 --seeds 200 --inputs clean --eta 0.003 --rho 0.1 --mbon33 reward   # Section 4.19
python3.13 Fly_Brain6.py --seed_start 2500 --seeds 200 --inputs clean --eta 0.003 --rho 0.1 --mbon33 drop
python3.13 Fly_Brain6.py --seed_start 2700 --seeds 200 --inputs clean --eta 0.003 --rho 0.1 --labels graded   # Section 4.20
python3.13 Fly_Brain6.py --seed_start 2900 --seeds 200 --inputs clean --eta 0.003 --rho 0.1 --labels graded --pam_override MBON11=0.06   # Section 4.21
python3.13 Fly_Brain6.py --seed_start 3100 --seeds 200 --inputs clean --eta 0.003 --rho 0.1 --labels graded --pam_override MBON11=0.06 MBON33=0.285
# Section 4.22: FlyWire (download proofread_connections_783.feather from Zenodo 10676866 and the
# flywire_annotations TSV into flywire/data/ first) and the male CNS (neuPrint, same token)
python3.13 fetch_flywire.py && python3.13 flywire_vs_hemibrain.py
python3.13 fetch_malecns.py && python3.13 fetch_malecns2.py
python3.13 Fly_Brain7_malecns.py --side left  --pam mb --seed_start 4000 --seeds 200 --inputs clean --eta 0.003 --rho 0.1 --labels graded
python3.13 Fly_Brain7_malecns.py --side right --pam mb --seed_start 4200 --seeds 200 --inputs clean --eta 0.003 --rho 0.1 --labels graded
python3.13 tune7_malecns.py --side left  --tune_start 5000 --test_start 5200   # Section 4.23
python3.13 tune7_malecns.py --side right --tune_start 5100 --test_start 5400
python3.13 placebo7_malecns.py --side left  --seed_start 6000                # Section 4.24
python3.13 placebo7_malecns.py --side right --seed_start 6100
python3.13 placebo7_malecns.py --dataset hemibrain --seed_start 6200     # Section 4.25
python3.13 placebo7_malecns.py --dataset hemibrain --labels binary --eta 0.1 --rho 0.01 --seed_start 6300     # Section 4.26
python3.13 placebo7_malecns.py --side left --stat own --n_seeds 60 --seed_start 6400     # Section 4.27
python3.13 placebo7_malecns.py --side left  --stat own --placebo celltype --n_seeds 60 --seed_start 6500     # Section 4.28
python3.13 placebo7_malecns.py --side right --stat own --placebo celltype --n_seeds 60 --seed_start 6600     # Section 4.28
python3.13 placebo7_malecns.py --dataset flywire --side left  --min_syn 2 --stat own --n_seeds 60 --seed_start 6700     # Section 4.29
python3.13 placebo7_malecns.py --dataset flywire --side right --min_syn 2 --stat own --n_seeds 60 --seed_start 6800     # Section 4.29
python3.13 placebo7_malecns.py --side left  --mbon33_share 0.30 --stat own --n_seeds 60 --seed_start 7100     # Section 4.30
python3.13 placebo7_malecns.py --side right --mbon33_share 0.27 --stat own --n_seeds 60 --seed_start 7200     # Section 4.30
python3.13 placebo7_malecns.py --side left --drop_mbon MBON02 --stat own --n_seeds 60 --seed_start 7300     # Section 4.31
python3.13 leverage_malecns.py left; python3.13 leverage_malecns.py right     # Section 4.32
python3.13 lesion7_malecns.py --side right --seed_start 7400     # Section 4.32 (exploratory)
python3.13 placebo7_malecns.py --side right --drop_mbon MBON27 --stat own --n_seeds 60 --seed_start 7500     # Section 4.33
python3.13 placebo7_malecns.py --side left  --drop_mbon MBON27 --stat own --n_seeds 60 --seed_start 7600     # Section 4.33
python3.13 placebo7_malecns.py --dataset hemibrain --mbon27_min_syn 5 --stat own --n_seeds 60 --seed_start 7700     # Section 4.35
python3.13 placebo7_malecns.py --side right --mbon27_min_syn 2 --stat own --n_seeds 60 --seed_start 7800     # Section 4.35
python3.13 silence7_vogt.py --dataset malecns --side left --seed_start 8000     # Section 4.36
python3.13 silence7_vogt.py --dataset malecns --side right --seed_start 8100     # Section 4.36
python3.13 silence7_vogt.py --dataset hemibrain --seed_start 8200     # Section 4.36
python3.13 silence7_vogt.py --dataset flywire --side left --seed_start 8300     # Section 4.36
python3.13 silence7_vogt.py --dataset flywire --side right --seed_start 8400     # Section 4.36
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
| 4.8 | `dense_control_seeds60-79.csv` |
| 4.9 | `overlap_sweep_seeds80-99.csv` (KC overlap computed afterwards from the same seeds) |
| 4.10 | `scale_check_seeds110-129.csv` (pilot on seeds 900–919 not saved) |
| 4.11 | `dan_mbon.npz`, `kc_other_input.csv`, `fly_brain5_seeds130-149.csv`, `fly_brain5_seeds150-189.csv` (pilot on seeds 900–907 not saved) |
| 4.12 | `fly_brain6_seeds190-289.csv` (settings and pilot runs on seeds 900–915 not saved) |
| 4.13 | `mechanism6.py` output, `fly_brain6_seeds290-389.csv`, `fly_brain6_seeds390-489_ov0.25_eta0.1_rho0.01.csv`, `fly_brain6_seeds490-589_ov0.0_eta0.05_rho0.005.csv` |
| 4.14 | `fly_brain6_seeds590-689_normnone.csv` |
| 4.15 | `fly_brain6_seeds700-799_clean.csv` |
| 4.16 | `fly_brain6_seeds1000-1399_clean.csv` |
| 4.17 | `tune6_tuning_seeds1600-1629.csv`, `tune6_test_seeds1700-1899.csv` |
| 4.18 | `tune6_tuning_seeds2000-2029.csv`, `tune6_test_seeds2100-2299.csv` |
| 4.19 | `fly_brain6_seeds2300-2499_ov0.0_eta0.003_rho0.1_clean_mbon33reward.csv`, `fly_brain6_seeds2500-2699_ov0.0_eta0.003_rho0.1_clean_mbon33drop.csv` |
| 4.20 | `fly_brain6_seeds2700-2899_ov0.0_eta0.003_rho0.1_clean_graded.csv` |
| 4.21 | `fly_brain6_seeds2900-3099_..._graded_pamMBON110.06.csv`, `fly_brain6_seeds3100-3299_..._graded_pamMBON110.06_MBON330.285.csv` |
