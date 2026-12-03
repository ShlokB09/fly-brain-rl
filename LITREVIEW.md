# Literature review: does real-fly evidence support the Fly_Brain6 prediction?

*Written 3 December 2026 for the Fly Brain RL project. Sources were checked on PubMed, eLife, Nature, bioRxiv and arXiv. Where a claim rests on a page I could only partly read, it says so.*

---

## Verdict (read this first)

**The prediction is partly supported and mostly untested. Nothing found contradicts it directly.**

| Part of the model result | Status in the literature |
|---|---|
| The non-odor KCs carry vision | **Supported, strongly.** Your 168 non-odor KCs are the fly's visual Kenyon cells (KCγd and KCαβp), and their inputs in your data (aMe12, PLP095, aMe20/26, LT types, MC62) are the same cell types FlyWire tracers named. |
| Those KCs concentrate onto a few small MBONs (MBON19, MBON33, MBON35) | **Supported, and already known.** Li et al. 2020 reported that MBON19, MBON27 and MBON33 get most of their input from visual KCs. Rubin & Aso 2024 repeated it. This is not a new finding of your model. |
| That routing makes *aversive* learning about non-odor cues easier | **Untested.** No experiment has silenced MBON19, MBON33 or MBON35 during visual aversive learning. Indirect evidence points the right way (below). |
| Odor learning is unaffected by the specific wiring | Consistent with everything found, but also untested in this form. |

**Closest supporting evidence (indirect):**
1. Aversive color learning (color + shock) needs the mushroom body, the γ lobe, the visual KCγd cells, and a PPL1 dopamine set that includes the γ1pedc, γ2α'1, α'2α2 and α3 neurons (Vogt et al. 2014, 2016).
2. MBON-α2p3p (your MBON19) is needed for aversive *taste* learning, together with the PPL1 neurons for α2 and α3 (Masek et al. 2015). That is a non-odor cue learned through exactly the compartment your model points to, though the cue is taste, not vision.

**Evidence that limits the claim (not a contradiction):** many kinds of visual and heat learning do not need the mushroom body at all: flight-simulator pattern learning, place learning and heat-box learning (Wolf et al. 1998; Liu et al. 2006; Ofstad et al. 2011; Putz & Heisenberg 2002). The model's prediction only applies to *classical* visual conditioning that runs through the mushroom body, like Vogt's color-shock task.

**Two findings work against parts of the mechanism, and need answering:**
- MBON33 behaves like an *appetitive* output in flies. Activating it is rewarding and draws flies toward it, and it connects to reward dopamine neurons (Rubin & Aso 2024). Your model labels it "punishment" on a 42/58 split.
- MBON27 (γ5d, a reward compartment) is the single most visual MBON (about 80 to 82% of its KC input). If concentration helps aversive learning through MBON19, it should help appetitive learning through MBON27. Your model found no appetitive advantage. Either the model or the explanation is missing something.

**Novelty: modest but real.** A November 2026 preprint (Liu, arXiv:2611.14508) uses almost the same setup on FlyWire: dopamine-gated KC→MBON depression, degree-preserving and identity shuffles. It is olfactory only and does not look at visual KCs. Its main point is a warning that applies directly to you: a real-wiring advantage measured under one shared set of parameters can shrink or reverse when each wiring gets its own best parameters, or when parameters are constrained by data. What your project adds that I could not find anywhere else: (a) the functional consequence of the known visual-KC routing, under a fly-like learning rule, and (b) the specific, testable prediction that the real routing helps aversive but not appetitive visual learning. The anatomy itself is not new.

---

## Terms used below

- **Kenyon cell (KC):** the mushroom body's main neurons, about 2,000 per side. Each responds sparsely to a stimulus.
- **KC types:** γ, α/β and α'/β' cells, split further into layers: γd ("dorsal"), αβp ("posterior"), αβc ("core"), αβs ("surface"). The letter after the type is the layer.
- **Calyx / accessory calyx:** where KC dendrites receive sensory input. The main calyx is olfactory. Three small *accessory* calyces get other senses: ventral (vACA, the γd cells), dorsal (dACA, the αβp cells) and lateral (lACA, temperature and humidity).
- **MBON (mushroom body output neuron):** reads out one compartment of the KC axons. Names like MBON19(α2p3p) give the compartment(s) its dendrites sample. "α2p3p" is read as the posterior (p) layer of α2 and α3, which is where the αβp KC axons run. That reading fits the layer naming in Li et al. 2020, but I did not find it spelled out in the text I could read.
- **PPL1 / PAM:** two clusters of dopamine neurons. PPL1 neurons mostly signal punishment and innervate γ1, γ2, α2, α3 and the α' lobe. PAM neurons mostly signal reward and innervate everything else.
- **Classical vs operant conditioning:** in classical conditioning a cue is paired with an outcome regardless of what the fly does (your Fly_Brain6 task). In operant conditioning the outcome depends on the fly's own action (e.g. heat when it turns one way).
- **Split-GAL4 line:** a genetic tool that targets one or a few cell types, so they can be silenced or activated.

---

## 1. What senses feed the non-odor KCs, and who traced them?

**Vision, almost entirely.**

- **Li et al. 2020 (hemibrain, eLife):** about 8% of KCs get mostly visual input. γd dendrites form the ventral accessory calyx and αβp dendrites the dorsal one. The visual projection neuron aMe12 carries optic lobe signals to the vACA. A small α'β' subset (α'β'ap1) and some γ "s" subtypes form the lateral accessory calyx, which gets temperature and humidity input. *From the model-extracted part of the page (verify):* αβp, γd and γs1 KCs get over 90% of their input from visual neurons.
- **Vogt et al. 2016 (eLife):** γd KCs respond to light but not odor. Two visual projection neurons (VPN-MB1, VPN-MB2) run from the medulla to the vACA. Blocking VPN-MB1 impaired color memory and blocking VPN-MB2 impaired brightness memory. Blocking γd KCs impaired aversive color learning without affecting odor memory.
- **Li J et al. 2020 (Cell Reports):** a second pathway from the lobula and posterior lateral protocerebrum to the dACA (the αβp cells).
- **Ganguly et al. 2024 (FlyWire, Nat Commun):** the most complete tracing. FlyWire has 147/148 KCγd and 67/61 KCαβp per side. aMe12 is the top input to γd. Inputs come from the medulla (44% of synapses), lobula (26%) and accessory medulla (30%), mostly large-field cells with no retinotopy. aMe12 gets UV/blue photoreceptor input, so γd cells are probably tuned to UV/blue light. Each visual KC samples inputs roughly at random, like olfactory KCs.
- **Temperature and humidity:** Marin et al. 2020 (Curr Biol) and Liu WW et al. 2015 (Nature) show thermo- and hygrosensory projection neurons from the "VP" glomeruli reaching the mushroom body, mainly the lACA.
- **Taste:** Kirkhart & Scott 2015 imaged taste responses in the main calyx and the dorsal accessory calyx, but silencing the dorsal accessory calyx did not affect taste learning. The route from taste neurons to the mushroom body is still not clear.

**What this means for your data (checked on your Mac, `kc_other_input.csv`):** the largest named inputs to your non-odor KCs are LHPV3c1, SLP360, PLP095, SLP371, aMe12, CL258, CL063, aMe26, aMe20, then LT75, LT67, MC62. PLP095, aMe12/20/26, LT75, LT67 and MC62 are exactly the visual inputs Ganguly et al. list. So the "non-odor channel" can honestly be called the **visual channel**, with two corrections:

1. It also contains octopamine neurons (OA-VPM3, OA-VPM4, OA-ASM1). Those are neuromodulators, not sensory inputs, and should be removed from the cue channel.
2. Your "odor" channel is not pure odor. `fetch_pn_kc.py` includes the VP glomeruli (VP1d to VP5: temperature and humidity) and two WEDPN types. Either drop them or call the channel "antennal lobe PN input".

Also check the 27 KCαβc cells counted as non-odor. αβc cells are normally olfactory, so they probably have PN input just under your 3-synapse threshold, not real visual input.

## 2. Do the PPL1 compartments in your mechanism take part in non-odor aversive learning?

**Visual aversive learning: yes at the level of the dopamine set, untested at the level of single MBONs.**

- **Vogt et al. 2014 (eLife):** freely moving flies learned blue vs green with shock or sugar. Aversive color memory needed PPL1 dopamine neurons: the split line MB504B, which labels MB-MP1 (γ1pedc), MB-MV1 (γ2α'1), MB-V1 (α'2α2) and the α3 neuron, was needed, and activating it could replace the shock. Appetitive color memory needed PAM. Color memory needed the γ lobe; α'β' cells were not needed. No MBON was tested. Because MB504B labels four neuron types together, this cannot tell which compartment matters.
- **Vogt et al. 2016:** KCγd cells are needed for aversive color learning, confirming the visual KCs take part.

**Taste aversive learning: yes, and it points to MBON19's compartment.**

- **Masek et al. 2015 (Curr Biol):** pairing sugar with bitter quinine teaches a fly to stop extending its proboscis to sugar. This needed PPL1-α'2α2 together with PPL1-α3 (both innervate the α lobe), and activating them replaced the quinine. It also needed α2 output neurons: MBON-α2sc, and a third line (MB542B) labeling **MBON-α2p3p**, your MBON19. The γ1pedc and γ2α'1 lines did *not* affect taste memory. This is the most direct real-fly evidence that MBON19's compartment carries non-odor aversive learning. Two cautions: the cue was taste, not vision, and Kirkhart & Scott 2015 (another lab, same type of task) found the γ lobe rather than α/β cells was required, so the two studies disagree on which KCs matter.

**What is known about the γ2 and α2/α3 compartments in general (from odor learning):**
- PPL1-γ2α'1 forms short-term aversive odor memories in MBON-γ2α'1, and the same dopamine neuron can erase them (Berry et al. 2018; Aso & Rubin 2016).
- PPL1-α3 forms memories slowly and keeps them for days (Aso & Rubin 2016).
- PPL1-γ1pedc and PPL1-γ2α'1 respond to shock in proportion to its strength (Perisse lab, bioRxiv 2022).
- Note: your MBON35 and MBON32 are γ2 output neurons distinct from the well-studied MBON-γ2α'1 (MBON12). They share the γ2 dopamine input, but I found no behavioral study of MBON32 or MBON35.

**The specific MBONs in your mechanism:**
- Rubin & Aso 2024 (eLife) made genetic lines for MBON19, MBON33 and MBON35 (MBON35 with some off-target expression) and none for MBON27 or MBON32. They state that MBON19 is the main output of KCαβp and MBON33 a main output of KCγd, and that these lines "should facilitate studies of the behavioral roles of the two streams of visual information." In other words, the authors flagged the experiment your model predicts as open and doable.
- Their one behavioral result for these cells: activating MBON33 acted as a *reward* and drew flies toward it, and MBON33 connects preferentially to reward dopamine neurons and octopamine neurons. See the caveat in the verdict.

## 3. Evidence that contradicts or limits the prediction

1. **A lot of visual learning bypasses the mushroom body.** Flies without mushroom bodies learned nine visual tasks, using heat, shaking, visual oscillation or sugar as reinforcers (Wolf et al. 1998). Visual pattern memory lives in the fan-shaped body (Liu et al. 2006). Visual place learning with heat needs the ellipsoid body, not the mushroom body (Ofstad et al. 2011). Heat-box learning is mushroom body-independent (Putz & Heisenberg 2002). **Effect on the claim:** it does not contradict it, because those are operant tasks in tethered or single flies, while Vogt's classical color-shock task does need the mushroom body. But it means the model says nothing about most of visual learning, and a paper must say so.
2. **The mushroom body does visual jobs your model does not include**, such as generalizing across contexts (Liu et al. 1999) and reversal learning.
3. **MBON33's valence.** Your model's approach drive treats MBON33 as a punishment-compartment output that promotes approach when active. Rubin & Aso found that activating it is appetitive. These may be compatible (in the fly logic, outputs of punishment compartments do promote approach), but the 42/58 label is fragile. Run Fly_Brain6 with MBON33 labeled reward and with it removed.
4. **The missing appetitive advantage.** MBON27 is the most visual MBON and sits in a PAM (reward) compartment. Your model found no appetitive advantage. Before publishing, find out why: e.g. MBON27's share of the approach drive, or the fact that 24 reward MBONs dilute it.
5. **A retracted paper to avoid.** Okray et al. 2023 (Nature), on visual and olfactory KCs binding during multisensory learning, was retracted in April 2026. Do not cite it as evidence.

## 4. Prior computational work (novelty check)

| Work | Connectome and rule | Real vs shuffled? | Visual KCs? | Relation to your project |
|---|---|---|---|---|
| **Liu 2026, arXiv:2611.14508**, "When does the real wiring win?" | FlyWire MB rate model, dopamine-gated KC→MBON depression, PAM/PPL1 valence | Yes: identity shuffles, degree-preserving KC→MBON rewiring, within-type shuffles, placebo nulls | No | Closest work. Olfactory only. Finds the real KC→MBON wiring beats a cross-type shuffle by 0.09 when parameters are tuned to make the real wiring work, but **loses by 0.09 when parameters are constrained by imaging data**. A within-type shuffle made little difference: "the KC → MBON result is therefore a claim about subtype-level output organisation, not about individual KC wiring." Separating reward and punishment dopamine helps under every protocol. |
| Asis 2026, arXiv:2611.09930 | FlyWire whole-brain spiking model, PPL1 depression of KC→MBON | Only a random-KC control | No | Odor learning in a whole-brain model; single author, five seeds. |
| Lazar, Turkcan & Zhou 2022, bioRxiv | Hemibrain KC→MBON, binary depression rule | Compares PN→KC wiring models | No | Odor coding/sparsity, not visual. |
| Huang et al. 2024, Nature | Connectome-constrained model of PPL1 compartments plus voltage imaging | Not established (page could not be read) | No | Short- vs long-term memory in γ1pedc, γ2α'1, α'2α2, α3. |
| Xie & Ocker 2025, arXiv:2509.19351 | Larval MB, perceptron | Partial | No | MBONs with few KC inputs learned *worse*. Your small MBONs help, but the setups differ. |
| Pleijzier et al. 2026, bioRxiv | Hemibrain, FlyWire, male CNS (anatomy only) | Yes, 10,000 shuffles | No | Structured food-odor routing; no learning model. |

I found no paper that (a) models visual KCs under a dopamine rule, or (b) predicts an aversive-specific advantage for the visual channel. Within the limits of these searches, that part is new.

**What Liu 2026 means for your result:** your settings were picked on throwaway seeds by pooling both conditions, which is better than tuning on the real wiring alone. But both wirings still share one set of parameters, which Liu calls the "P1" protocol and shows can carry a positive bias even when there is no true effect. The robustness checks in 4.13 and 4.14 (overlap, learning rates, normalization) partly answer this. What is still missing is each wiring tuned on its own, a placebo shuffle-vs-shuffle comparison, and a within-KC-type shuffle (see section 5).

## 5. What a publishable version minimally needs, and where to send it

**Minimum additions, most important first:**
1. **Replicate on FlyWire** (both hemispheres), ideally also the male CNS connectome. Hemibrain is one hemisphere of one fly, and FlyWire has about 1.5 times as many γd cells. If the aversive advantage holds in three or more hemispheres, the result is much stronger.
2. **Within-KC-type shuffle.** Shuffle KC→MBON connections only among KCs of the same type. If the advantage survives, the claim is "type-level routing of visual KCs matters" (which fits the known anatomy). If it disappears, the claim is about individual-cell wiring, which would be more surprising and would need more evidence.
3. **Placebo null** (one shuffle against another) to measure how much the protocol itself favors whichever wiring is called "real".
4. **Separate tuning for each wiring** (e.g. best of a small grid of η, ρ and active visual KCs per cue, chosen on training seeds for each wiring separately), reported next to the shared-parameter result.
5. **Fix the channel labels:** remove octopamine units from the visual channel, move VP/WEDPN glomeruli out of "odor", recheck the 27 αβc cells, and test MBON33 as reward or excluded.
6. **Explain the missing appetitive advantage** through MBON27.
7. **In-model lesions that become an experiment:** silence MBON19, MBON33 or MBON35 in the model and report which one removes the aversive visual advantage. That turns into a concrete experiment: silence the same neurons with the Rubin & Aso 2024 lines during Vogt's color-shock task, and compare with color-sugar learning. A computational paper that ends with a specific, doable experiment is far easier to publish.
8. Release the code and data (already planned).

**Candidate journals** (check current scope and fees yourself, I did not verify them):
- *PLOS Computational Biology*: the natural home, but the bar is high. It would need items 1 to 7.
- *eNeuro*: accepts careful computational work and values rigor over flashiness.
- *Biological Cybernetics* or *Frontiers in Computational Neuroscience*: realistic for a focused modeling result.
- *Journal of Emerging Investigators*: you have published there; this would fit, but it would undersell the work if items 1 to 4 hold up.
- In every case, post a bioRxiv preprint first. That fixes your priority date, which matters now that close work (Liu 2026) is appearing.

**An honest sentence for the paper:** "In a hemibrain-constrained model with a dopamine three-factor rule, the real KC→MBON wiring makes aversive classical conditioning to visual-KC cues faster than degree-matched shuffles, because visual KCs converge on a few punishment-compartment MBONs; this predicts that silencing MBON19 or the γ2 MBONs should impair aversive, but not appetitive, color conditioning."

---

## References

Verified on PubMed unless marked as a preprint.

1. Li F, Lindsey JW, Marin EC, et al. The connectome of the adult *Drosophila* mushroom body provides insights into function. *eLife* 2020;9:e62576. [doi:10.7554/eLife.62576](https://doi.org/10.7554/eLife.62576)
2. Ganguly I, Heckman EL, Litwin-Kumar A, Clowney EJ, Behnia R. Diversity of visual inputs to Kenyon cells of the *Drosophila* mushroom body. *Nat Commun* 2024;15:5698. [doi:10.1038/s41467-024-49616-z](https://doi.org/10.1038/s41467-024-49616-z)
3. Vogt K, Aso Y, Hige T, et al. Direct neural pathways convey distinct visual information to *Drosophila* mushroom bodies. *eLife* 2016;5:e14009. [doi:10.7554/eLife.14009](https://doi.org/10.7554/eLife.14009)
4. Vogt K, Schnaitmann C, Dylla KV, et al. Shared mushroom body circuits underlie visual and olfactory memories in *Drosophila*. *eLife* 2014;3:e02395. [doi:10.7554/eLife.02395](https://doi.org/10.7554/eLife.02395)
5. Li J, Mahoney BD, Jacob MS, Caron SJC. Visual input into the *Drosophila melanogaster* mushroom body. *Cell Rep* 2020;32(11):108138. [doi:10.1016/j.celrep.2020.108138](https://doi.org/10.1016/j.celrep.2020.108138)
6. Marin EC, Büld L, Theiss M, et al. Connectomics analysis reveals first-, second-, and third-order thermosensory and hygrosensory neurons in the adult *Drosophila* brain. *Curr Biol* 2020;30(16):3167–3182. [doi:10.1016/j.cub.2020.06.028](https://doi.org/10.1016/j.cub.2020.06.028)
7. Liu WW, Mazor O, Wilson RI. Thermosensory processing in the *Drosophila* brain. *Nature* 2015;519:353–357. [doi:10.1038/nature14170](https://doi.org/10.1038/nature14170)
8. Masek P, Worden K, Aso Y, Rubin GM, Keene AC. A dopamine-modulated neural circuit regulating aversive taste memory in *Drosophila*. *Curr Biol* 2015;25(11):1535–1541. [doi:10.1016/j.cub.2015.04.027](https://doi.org/10.1016/j.cub.2015.04.027)
9. Kirkhart C, Scott K. Gustatory learning and processing in the *Drosophila* mushroom bodies. *J Neurosci* 2015;35(15):5950–5958. [doi:10.1523/JNEUROSCI.3930-14.2015](https://doi.org/10.1523/JNEUROSCI.3930-14.2015)
10. Rubin GM, Aso Y. New genetic tools for mushroom body output neurons in *Drosophila*. *eLife* 2024;13:RP90523. [doi:10.7554/eLife.90523](https://doi.org/10.7554/eLife.90523)
11. Aso Y, Sitaraman D, Ichinose T, et al. Mushroom body output neurons encode valence and guide memory-based action selection in *Drosophila*. *eLife* 2014;3:e04580. [doi:10.7554/eLife.04580](https://doi.org/10.7554/eLife.04580)
12. Aso Y, Rubin GM. Dopaminergic neurons write and update memories with cell-type-specific rules. *eLife* 2016;5:e16135. [doi:10.7554/eLife.16135](https://doi.org/10.7554/eLife.16135)
13. Berry JA, Phan A, Davis RL. Dopamine neurons mediate learning and forgetting through bidirectional modulation of a memory trace. *Cell Rep* 2018;25(3):651–662. [doi:10.1016/j.celrep.2018.09.051](https://doi.org/10.1016/j.celrep.2018.09.051)
14. Huang C, Luo J, Woo SJ, et al. Dopamine-mediated interactions between short- and long-term memory dynamics. *Nature* 2024;634:1141–1149. [doi:10.1038/s41586-024-07819-w](https://doi.org/10.1038/s41586-024-07819-w)
15. Different dopaminergic neurons signal absolute and relative aversive value in the *Drosophila* mushroom body. bioRxiv preprint 2022 (Perisse lab; author list not verified). [doi:10.1101/2022.02.02.478814](https://doi.org/10.1101/2022.02.02.478814)
16. Wolf R, Wittig T, Liu L, et al. *Drosophila* mushroom bodies are dispensable for visual, tactile, and motor learning. *Learn Mem* 1998;5(1–2):166–178. [PubMed 10454381](https://pubmed.ncbi.nlm.nih.gov/10454381/)
17. Liu L, Wolf R, Ernst R, Heisenberg M. Context generalization in *Drosophila* visual learning requires the mushroom bodies. *Nature* 1999;400:753–756. [doi:10.1038/23456](https://doi.org/10.1038/23456)
18. Liu G, Seiler H, Wen A, et al. Distinct memory traces for two visual features in the *Drosophila* brain. *Nature* 2006;439:551–556. [doi:10.1038/nature04381](https://doi.org/10.1038/nature04381)
19. Ofstad TA, Zuker CS, Reiser MB. Visual place learning in *Drosophila melanogaster*. *Nature* 2011;474:204–207. [doi:10.1038/nature10131](https://doi.org/10.1038/nature10131)
20. Putz G, Heisenberg M. Memories in *Drosophila* heat-box learning. *Learn Mem* 2002;9(5):349–359. [doi:10.1101/lm.50402](https://doi.org/10.1101/lm.50402)
21. Okray Z, Jacob PF, Stern C, et al. Multisensory learning binds neurons into a cross-modal memory engram. *Nature* 2023;617:777–784. **Retracted** (Retraction Note, *Nature* 2026;652:526, [doi:10.1038/s41586-026-10355-4](https://doi.org/10.1038/s41586-026-10355-4)). Listed only so it is not cited by mistake.
22. Liu Y. When does the real wiring win? Testing connectome structure–function claims against unmeasured physiology. arXiv:2611.14508, 2026 (preprint). [arxiv.org/abs/2611.14508](https://arxiv.org/abs/2611.14508)
23. Asis D. Specific, cumulative and reversible odour learning in a whole-brain connectome model of *Drosophila*. arXiv:2611.09930, 2026 (preprint). [arxiv.org/abs/2611.09930](https://arxiv.org/abs/2611.09930)
24. Lazar AA, Turkcan MK, Zhou Y. A programmable model for exploring the functional logic of the *Drosophila* mushroom body. bioRxiv 2022 (preprint). [doi:10.1101/2022.09.10.506218](https://doi.org/10.1101/2022.09.10.506218)
25. Xie K, Ocker GK. The impact of structural changes on learning capacity in the fly olfactory neural circuit. arXiv:2509.19351, 2025 (preprint). [arxiv.org/abs/2509.19351](https://arxiv.org/abs/2509.19351)
26. Pleijzier MW, Schlegel P, Serratosa Capdevila L, Longden KD, Jefferis GSXE. Structured connectivity across multiple *Drosophila* mushroom bodies. bioRxiv 2026 (preprint). [doi:10.64898/2026.09.06.749654](https://doi.org/10.64898/2026.09.06.749654)

### Notes on how this was checked
- Several pages (Li et al. 2020, Ganguly et al. 2024, Liu 2026) could only be read in part. MBON-level numbers from Li et al. 2020 (e.g. MBON27 "80% visual") came from the unread part, so I checked them against your own hemibrain data instead: share of each MBON's KC synapses that come from non-odor KCs is MBON27 82%, MBON19 68%, MBON33 60%, MBON35 36%, MBON32 20%.
- The Huang et al. 2024 and Cell Reports 2026 ("Biased connectivity shapes food odor categorization") pages could not be loaded, so their model details are not described here.
- "Scour every trace of the internet" is not literally possible. Searches covered PubMed, bioRxiv, arXiv and general web search for each question. A paper outside those, or in press, could still have been missed.
