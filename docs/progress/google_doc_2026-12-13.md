<!-- Snapshot of the Google Doc "FUSE on Human Annotators" as it stood on 13 December 2026, after it was
     reorganised into tabs (Updates, Detector, Experiments, Older updates). The Google Doc is the canonical
     version: https://docs.google.com/document/d/1Zsr_Y5Iax8SfreIJF5TE5SUnH0ADE3DeWreIkypeWz0/edit
     Taken from the Drive text export. The tab "24 Nov report (old format)" is left out: it is the
     document that docs/progress/progress_update.md mirrors. -->

# Tab: Updates

## Running updates
Yaniv & Ohad · MLDS M.Sc. project · Mentor: Dr. Regev Cohen
Newest update first. The other tabs: Detector (how it works and how it compares with Jaffe et al. 2016), Experiments (everything we ran, one short section each), Older updates (30 and 24 November), and the 24 November report in its old format, kept for your comments. Code and results: github.com/yanivt16/hertz\_tourgi\_project.
### 9 December 2026
#### In short
  - **The column order.** We checked again, and it isn't a bug in our code. Equation 4, as printed in the paper, gives a different number when the columns are reordered. We'd like your help to find out what the authors' code does.
  - **Data we didn't build.** We ran everything on three public datasets. On none of them do FUSE or the detector clearly beat the simple methods.
  - **What we see instead.** Each simple method breaks somewhere. Dawid–Skene breaks when weak raters make the same mistakes. A plain average breaks when weak raters are just noise. FUSE and the detector hold up in both cases, but they're never the best.
  - **The thesis.** We suggest a more modest question (at the end), and we'd like to agree on it with you.
#### Every experiment in one table
One row per experiment, in the order we ran them. The Experiments tab has the details, with the same four fields for each one. The numbers are AUC or accuracy, in percent.
|  |  |  |  |
| :- | :- | :- | :- |
| **Experiment** | **Data** | **Result** | **What went wrong** |
| Reproducing the paper | The paper's own data: 12 settings, LLM answers scored by 7–32 automatic verifiers | Within 1.5 points on the 70B settings | MATH500-8B doesn't reproduce (66 against 83.9). Part of the gap is the column order |
| DICES: one crowd | 350 chatbot conversations, 123 crowd raters, expert labels | FUSE gives the same as majority vote (65.1%) | The crowd itself caps every method at about 72% |
| Missing ratings | Four crowd benchmarks with up to 98% of the ratings missing, and DICES | After our fix FUSE ties Dawid–Skene (RTE: 92.0 against 93.0) | The paper fills a missing rating with zero, which counts as a vote (RTE: 69.1). Our fix still fails with 3–5 labels per item |
| Continuous scores | Simulated scores, radiology scores, DICES group averages | With weak raters that share errors FUSE holds (93.4), but the plain mean does as well (94.1) | Scores are not where FUSE wins. Our first comparison used a weaker Dawid–Skene |
| Radiology: VIPER | About 715 mammography cases, 43 radiologists, cancer at follow-up as gold | All methods tie | 67% of the reads are missing, and which readers read a case already predicts cancer |
| Humans plus local LLMs | DICES and RTE, plus 3 local LLMs with two prompts each | On DICES the LLMs hurt Dawid–Skene (71.0 → 64.1) more than FUSE (72.0 → 70.3) | The LLMs were too weak on DICES to help any method. No confidence intervals |
| Claude raters | DICES, plus Claude Sonnet and Haiku | With weak LLMs in the panel FUSE beats Dawid–Skene (75.0 against 71.1). With only Claude, no difference | With 3 humans per item FUSE doesn't benefit from Claude. Claude may have seen DICES |
| Order of the raters | Simulation, DICES, RTE, with 8 random column orders | AUC moves 1–3 points on DICES, 5–7 on small RTE panels, up to 14 in simulation | All our earlier FUSE numbers used one lucky order. One simulated win disappeared |
| Order-free FUSE | The paper's data (10 of 12 settings) and our mixed panels | Same answer in any order, as accurate as the original on the paper's data | Not always better than the paper's version (RTE: 88.5 against 90.5). Slower |
| Simulation map | Simulated raters, one thing changed at a time | FUSE wins only when weak raters share errors (+4 to +15 over Dawid–Skene) | An early +8.9 win was noise from too few seeds |
| Real crowds of non-experts | Deepfake videos (54 videos, 304 people) and news fact-checking (189 articles, 1,128 people) | Every method within noise of the plain crowd mean (about 90) | FUSE can't run on individuals, so raters are demographic groups. A first run had a mistake that we fixed |
| A correlated group on real labels | RTE: 10 human columns plus tiny Qwen models | 10 humans + 4 tiny LLMs: FUSE 96.7, Dawid–Skene 91.1 | Uses the humans-first order. No method gains from adding the LLMs |
| The detector | 27 settings: simulations, RTE, fact-checking, VIPER | Never costs more than a point there, adds up to 35 (RTE: 85.0 → 93.7) | The idea is Jaffe et al. 2016. Our first version merged the accurate raters. The threshold is hand-picked |
| Order check (December) | Simulation and real LLM scores for RTE | Our code matches equation 4 as printed. The equation itself depends on the order | The order-free version is stable but not the best order (83 against 76 to 99) |
| SummEval | 1,600 summaries, 6 large LLMs, expert gold | All methods within about a point (77.4 to 78.1) | A first look only, no confidence intervals |
| LLMJudge | 4,423 query and passage pairs, 33 LLM judges from 7 teams, NIST labels | Dawid–Skene lowest (78.7), FUSE 80.6, plain mean 80.4 | FUSE and the detector repair Dawid–Skene but don't beat the plain mean |
| Törnberg | 493 senator tweets, 6 human columns, 8 local LLMs with two prompts each | With tiny LLMs the plain mean falls to 84.1. Dawid–Skene 94.4, FUSE 92.9 | The detector collapsed with 3 humans (58 against 88) |
| Why the detector collapsed (10 December) | Törnberg: 3 humans + tiny LLMs, 20 draws | It merged all the humans in 14 of 20 draws, because they were a minority | A warning sign exists, but it's tested on one dataset only |

#### The column order
You said the order of the raters shouldn't change the result. We agree it shouldn't, so we went back and checked our code piece by piece.
Equation 4 sums over j1 \< j2 \< j3. So each rater is only checked against pairs of raters that come before it in the column order, and raters 1 and 2 are never checked at all. When the raters really are independent, every term is zero and the order doesn't matter. When they aren't, the order decides which terms are in the sum, so a new order gives a new number.
What we checked:
1.  We wrote equation 4 a second time, in the most direct way, separately from our FUSE code. The two agree to 10 decimal places.
2.  We kept the thresholds fixed and only shuffled the columns. With a group of raters that share errors, the paper's statistic moved between 0.02 and 0.22. When every rater is checked against all pairs, it's one number in every order.
3.  Everything FUSE does after choosing the thresholds gives exactly the same result in any order.
4.  On a small panel we tried every possible combination of thresholds, so the search can't be the cause. Twelve column orders still gave 7 different best answers.
Does it change the final result? With independent raters, no: the AUC was the same in all 30 orders. With 5 independent raters and 4 that share errors, the AUC went from 76 to 99 depending on the order. Our order-free version gives 83 in every order. So it's stable, but it isn't the best order.
What we can't check is the authors' code. The paper only says “coordinate descent”, and footnote 2 mentions gradient descent with a sigmoid. Maybe the code uses all triples and not only j1 \< j2 \< j3. **Could you ask the first author how the code computes equation 4, and whether they ever shuffled the columns?**
The numbers are in the Experiments tab.
#### Three public datasets
Until now, every panel where FUSE won was one we put together ourselves: we chose which LLMs to add. So we looked for public data with many raters and a gold label that doesn't come from the raters. We found no dataset that has crowd workers, LLMs from several families and an independent gold label together, so we used three that have part of this.
  - **SummEval.** How good is a summary? Rated by 6 large LLMs (GPT-4o, Gemini, Llama, Mistral). The gold label comes from experts.
  - **LLMJudge.** Is a passage relevant to a search query? 33 LLM judges submitted by 7 teams, on 4,423 items. The gold label comes from NIST assessors. Several teams submitted a few versions of the same system, so groups of similar raters come naturally.
  - **Törnberg.** Was a tweet written by a Democrat or a Republican senator? 493 tweets, with 6 human columns from MTurk. The gold label is the senator's real party. We added 8 local LLMs with two prompts each: 4 strong ones (7B to 12B) and 4 tiny ones (0.5B to 1.7B).
The numbers are AUC: 50 is guessing, 100 is perfect.
|  |  |  |  |  |  |
| :- | :- | :- | :- | :- | :- |
| **Panel** | **Weak raters** | **Mean z-score** | **Dawid–Skene** | **Detector + Dawid–Skene** | **Order-free FUSE** |
| LLMJudge, 33 LLM judges | Share errors | 80.4 | 78.7 | 79.9 | 80.6 |
| Törnberg, 6 humans + tiny LLMs | Noise | 84.1 | 94.4 | 94.5 | 92.9 |
| Törnberg, 6 humans + strong LLMs | None | 95.1 | 95.7 | 95.5 | 95.4 |
| SummEval, 6 large LLMs | Almost none | 78.1 | 77.4 | 77.4 | 78.0 |

**When raters share errors, Dawid–Skene is the one that breaks.** On LLMJudge it's the lowest (78.7). The detector finds the groups without labels (all six submissions of one team end up in one group) and brings Dawid–Skene up to 79.9. FUSE gets 80.6. But a plain average already gets 80.4, and the gap between FUSE and the plain average is inside the noise.
**When weak raters are noise, the plain average is the one that breaks.** On Törnberg the tiny models are at coin-flip level or worse, and they don't agree with each other. The plain average gives them the same weight as everyone else and drops to 84.1, well below the humans alone (93.0). Dawid–Skene works out that they're useless and ignores them (94.4). FUSE is in between (92.9).
**When almost all the raters are good, the method doesn't matter.** Every method lands within about a point of the others. Adding good LLMs to the humans does help: from 93 to about 95.5 on Törnberg.
#### Where our methods failed
With only 3 humans next to the tiny models, the detector followed by Dawid–Skene collapsed to 58, while Dawid–Skene alone got 88. Added on 10 December: we found the reason. When the good raters are a minority next to many weak ones, the detector takes their agreement for a shared mistake and merges them into one rater. The details are in the Experiments tab. On the 27 settings in the Detector tab it had never cost more than a point.
In two of the three mixed Törnberg panels, the detector merged all the humans into one group. The humans do share mistakes there, because some tweets mislead everyone. Merging them cost up to 0.7 points.
#### What we think this means
Without labels you don't know which case you're in: shared errors, noise, or neither. Each simple method is fine in one case and breaks in the other. FUSE and the detector are never the best, but so far they lose the least in the worst case.
We took six panels (LLMJudge, three from Törnberg, one from RTE, one from DICES) and looked at how far each method is from the best method on that panel. The worst gap was 10.4 points for the plain average, 8.8 for Dawid–Skene, 5.1 for order-free FUSE, and 0.7 for the detector followed by Dawid–Skene. But the detector did badly on two small panels that aren't in this list (DICES with 5 humans, Törnberg with 3), and we picked the six after seeing the results. So this is a hypothesis to test, not a result.
#### What we suggest
We'd stop looking for a panel where FUSE wins. After three outside datasets, we don't think the evidence supports “FUSE or the detector is better than simple aggregation”.
The question the evidence does support: **when a panel mixes humans and LLMs and there are no labels, which aggregation method is safe to use?** The thesis would have three parts:
1.  The order problem in equation 4, and the order-free version.
2.  A map, on real data, of when each method breaks: shared errors against noise.
3.  The detector as a check you can run without labels. It says whether a panel has groups that share errors, and repairs Dawid–Skene when it does. It still needs fixing for small panels.
#### Questions for you
1.  Can you find out how the authors' code computes equation 4?
2.  Is “which method is safe” enough for the thesis, or do you expect a method that wins?
3.  Should we test one more dataset before writing the proposal? ForecastBench has forecasters, many LLMs and real outcomes, but we haven't looked at it closely.

# Tab: Detector

## The detector
How it works, how it compares with Jaffe et al. 2016, and what it doesn't do yet. Code: residual\_groups in src/fuse/clustering.py.
### The problem
Some raters agree because they are good. Others agree because they make the same mistakes, like two prompts of the same LLM, or two LLMs trained on similar data. Dawid–Skene assumes the second case doesn't happen. When it does, it counts the same mistake several times and takes it as signal.
On RTE, Dawid–Skene gets 92.1 AUC with 5 humans. Add 4 tiny LLMs that share mistakes, and it drops to 84.8.
### The idea
If raters make independent mistakes, the correlation between two raters is the product of how strongly each one follows the true label: corr(i, j) ≈ u\_i × u\_j. So all the correlations together follow one pattern, with one number per rater (a rank-one matrix).
A pair that shares mistakes breaks this pattern: the two raters correlate more than u\_i × u\_j. So we fit the pattern and look at what's left.
### Step by step
1.  Compute the rank correlation (Spearman) between every pair of raters. This works for yes/no votes and for scores.
2.  Find u, one number per rater, so that u\_i × u\_j is as close as possible to the correlations. We ignore the 30% of pairs that fit worst (least trimmed squares) and try several starting points. Without the trimming, a big enough group of copycats pulls the fit toward itself.
3.  For each pair, compute what's left after the fit, as a partial correlation: (C\_ij − u\_i u\_j) / √((1 − u\_i²)(1 − u\_j²)). This is how much the two raters agree beyond what the true label explains.
4.  Cluster the raters on this leftover (average linkage) and cut at 0.4. Raters whose leftover with each other is above 0.4 form a group.
5.  Replace each group with one rater: the mean of its members' z-scores. Raters outside any group stay as they are.
6.  Run any aggregation method on the smaller panel.
When there is no group, no pair passes the threshold and the panel stays as it is. On RTE with 5 humans and 4 tiny Qwen columns (two models, two prompts each), it finds exactly the four Qwen columns and nothing else, without being told which columns are LLMs. Dawid–Skene followed by the logistic step goes from 85.0 to 93.7.
### Compared with Jaffe et al. 2016
Jaffe, Fetaya, Nadler, Jiang and Kluger (AISTATS 2016) use the same model: raters fall into groups, and each group depends on the label only through its own hidden variable. They find the groups without labels and then combine the raters in two stages. We implemented their algorithm from the paper (their code wasn't used). On their own synthetic setup it finds the planted group of size 2, 4 and 6 in all 3 seeds and of size 8 in 2 of 3, in line with what they report.
The model is the same. The search is different:
|  |  |  |
| :- | :- | :- |
|  | **Jaffe et al. 2016** | **Ours** |
| Input | Yes/no predictions | Rank correlations, so scores or votes |
| How pairs are scored | 2×2 minors of the covariance matrix | Leftover after a trimmed rank-one fit |
| How groups are formed | Spectral clustering | Average linkage, cut at 0.4 |
| Number of groups | Chosen by best fit, at least 2 | Not set in advance, can be zero |
| When there is no group | Still merges something | Merges nothing |

Results, with the same step after each detector (collapse, then Dawid–Skene and the logistic step), AUC:
|  |  |  |  |
| :- | :- | :- | :- |
| **Setting** | **No merging** | **Ours** | **Jaffe et al. 2016** |
| Simulation, 40% weak group | 59.9 | 95.6 | 94.2 |
| Simulation, 40% weak group, weaker shared noise (ρ = 0.3) | 76.5 | 76.5 | 95.4 |
| Simulation, 20 near-random raters + 2 experts | 91.8 | 91.8 | 70.2 |
| RTE, 5 humans + 4 tiny LLMs | 85.0 | 93.7 | 81.2 |
| RTE, 10 humans + 8 small Qwen | 94.8 | 97.4 | 94.9 |
| Fact-checking, political groups | 90.6 | 90.6 | 90.7 |
| Mean over all 27 settings | 86.7 | 89.3 | 88.2 |
| Settings more than 1 point below no merging |  | 0 | 2 |

What this shows:
  - Ours is better on average and never costs more than a point.
  - Jaffe's is better when the shared errors are weak (ρ = 0.3). Ours misses that group at 0.4.
  - Jaffe's always forms a group, so it sometimes merges raters that aren't related. With 20 near-random raters and 2 experts it loses 21.5 points.
  - On RTE it merged only the two prompts of one Qwen model, not all four tiny columns, and ends below no merging.
  - Giving Jaffe rank correlations instead of yes/no barely changes it (88.7 against 88.2). The difference is in the search.
### Other related work
Traganitis and Giannakis (Asilomar 2022) do the same for crowdsourcing: multiclass, robust PCA, and the number of groups is given. We haven't tested it yet. In weak supervision, Bach et al. (ICML 2017) and Varma et al. (ICML 2019) learn which labeling functions depend on each other. CARE (Zhao et al., arXiv 2026) handles LLM judges with shared confounders through a factor model, without forming groups.
### Limits and open questions
  - The threshold (0.4) and the trim share (30%) are hand-picked. At 0.3 it catches weaker groups but can merge the only two experts in a panel of near-random raters. We need a way to choose it without labels.
  - No confidence intervals yet: 6 seeds in simulation, 10 shuffles on RTE.
  - Some cases can't be solved without labels. When only two raters are good, their agreement looks exactly like a shared mistake.
  - We haven't compared it with merging raters by known model family.
  - On Törnberg with 3 humans and 8 tiny LLM columns, the detector followed by Dawid–Skene collapsed to 58 AUC (Dawid–Skene alone: 88). The reason: the humans were a minority next to 8 weak columns, so the detector took their agreement for a shared mistake and merged them. See the last section of the Experiments tab.
  - It can merge the humans. On Törnberg the humans share mistakes, and in mixed panels the detector put all of them in one group. This cost up to 0.7 points.

# Tab: Experiments

## Experiments
One short section per experiment, in the order we ran them. Each one starts with the same four lines: the data, what we did, the result, and what went wrong. AUC and accuracy are in percent. Full tables, scripts and notes are in the repo (results/ and docs/).
### The datasets
Thirteen real datasets, in the order we first used them. We also ran simulations. On DICES and RTE we added LLM raters ourselves. The last three are outside data that we used as it is, except that the LLMs on Törnberg are ours.
|  |  |  |  |
| :- | :- | :- | :- |
| **Dataset** | **What it is** | **Raters** | **Gold label** |
| The paper's Best-of-N data | LLM answers to benchmark questions, in 12 settings | 7–32 automatic verifiers | Whether the answer is correct |
| DICES-350 | 350 chatbot conversations: safe or unsafe? | 123 crowd raters | Experts |
| DICES-990 | 990 chatbot conversations, with 58% of the ratings missing | 172 crowd raters | A label we built with an LLM |
| RTE | 800 sentence pairs: does one follow from the other? | 164 crowd workers, 10 per pair | Comes with the benchmark |
| D\_PosSent | 1,000 tweets about companies: is the sentiment positive? | 85 crowd workers, 20 per tweet | Comes with the benchmark |
| D\_Product | 8,315 pairs of products: are they the same product? | 176 crowd workers, 3 per pair | Comes with the benchmark |
| Bluebird | 108 bird images with a yes/no question | 39 crowd workers, all on every image | Comes with the benchmark |
| VIPER | About 715 mammography cases per imaging type | 43 radiologists | Cancer at follow-up |
| Deepfakes (Groh et al. 2022) | 54 videos: real or fake? | 304 people | Known by construction |
| Fact-checking (Allen et al. 2021) | 189 news articles: true or not? | 1,128 laypeople | 3 professional fact-checkers |
| SummEval | 1,600 summaries: how good is the summary? | 6 LLMs | Experts |
| LLMJudge | 4,423 pairs of a search query and a passage: relevant or not? | 33 LLM systems from 7 teams | NIST assessors |
| Törnberg | 493 tweets by US senators: Democrat or Republican? | 6 human columns, plus 8 local LLMs that we added | The senator's real party |

### Reproducing the paper
**Data.** The Best-of-N data released with the paper: 12 settings, each with a few hundred questions, 50–100 candidate answers per question, and 7–32 automatic verifiers that score each answer. The gold label is whether the answer is correct.
**What we did.** Wrote FUSE from the paper, since the authors released no code, and compared our numbers with theirs.
**Result.** Within 1.5 points on the 70B settings. GPQA-Diamond-70B matches exactly (64.4).
**What went wrong.** MATH500-8B doesn't reproduce (66.0 against 83.9), and part of that gap is the column order. The paper doesn't say which mode produced each table, so no single configuration of ours matches everywhere.
The authors didn't release code, so we wrote FUSE from the paper and ran it on their released Best-of-N data. Pass@1, Pass@k and the best single verifier match the paper, so the data and the evaluation are right. On the 70B settings we're within 1.5 points of their FUSE numbers, and GPQA-Diamond-70B matches exactly (64.4).
MATH500-8B doesn't reproduce: our best is 66.0, the paper has 83.9. There, 9 of the 16 reward models are close to random but correlated with each other, and the fit locks onto them. Part of the gap is the column order: over 30 random orders, the paper's version scores anywhere from 52 to 80. None reaches 83.9.
### DICES: one crowd, many raters
**Data.** DICES-350: 350 chatbot conversations, each rated safe or unsafe by 123 crowd raters, with one expert label per conversation. DICES-990: 990 conversations, 172 raters, 58% of the ratings missing, no expert label.
**What we did.** Used every rater as a column and compared FUSE with majority vote and Dawid–Skene.
**Result.** FUSE gives the same as majority vote (65.1%). On dense blocks of DICES-990 it beats majority vote by 5 points and ties Dawid–Skene.
**What went wrong.** The crowd caps every method at about 72%. For DICES-990 we had to build the gold label with an LLM, and it agrees with the experts only 70% of the time. And “same as majority vote” came partly from the paper's last step, which averages over triples of raters. A different last step gives 68.0.
DICES (Google, 2023) has safety ratings of chatbot conversations by 123 raters, with expert labels on 350 conversations. Per rater, FUSE gives exactly the same result as majority vote (65.1%). With 123 similar raters there's little to weight.
The crowd also sets a ceiling. Raters call 23–33% of the conversations unsafe, the experts 50%. 31 unsafe conversations are missed by every method, including the ones that use labels.
The larger DICES-990 has no expert label, so we built one with an LLM and a written policy (70% agreement with the experts on held-out DICES-350). It's 58% missing. FUSE, filling missing ratings with zeros as in the paper, ends level with majority vote and 6 points behind Dawid–Skene. On dense blocks of the same data, FUSE beats majority vote by 5 points and ties Dawid–Skene.
### Missing ratings
**Data.** Four crowdsourcing benchmarks (RTE, D\_PosSent, D\_Product, Bluebird: 108 to 8,315 items, up to 98% of the ratings missing) and the two DICES sets.
**What we did.** Changed FUSE to use only the ratings that exist, instead of filling the holes with zero as the paper does.
**Result.** FUSE now ties Dawid–Skene (RTE: 92.0 against 93.0) but doesn't beat it.
**What went wrong.** Filling with zero counts a missing rating as a vote, and it cost 23 points on RTE (69.1). Our fix needs at least 20 shared items for every pair of raters. With 3–5 labels per item it drops to 55–59%.
Filling a missing rating with zero counts it as a vote. We changed FUSE to use only observed ratings, both when estimating rater quality and when labelling an item. Accuracy:
|  |  |  |  |  |
| :- | :- | :- | :- | :- |
| **Dataset** | **Majority vote** | **Dawid–Skene** | **FUSE, missing = 0 (paper)** | **FUSE, observed only** |
| RTE | 90.1 | 93.0 | 69.1 | 92.0 |
| D\_PosSent | 93.3 | 95.9 | 84.0 | 95.6 |
| D\_Product | 89.7 | 93.8 | 87.8 | 92.6 |
| Bluebird | 75.9 | 88.9 | 86.1 | 88.9 |
| DICES-350 (expert label) | 65.4 | 68.6 | 65.1 | 68.0 |
| DICES-990 (LLM label) | 71.8 | 77.5 | 70.9 | 77.7 |

This closes the gap: FUSE now ties Dawid–Skene but doesn't beat it. It needs at least 20 shared items for each pair of raters. With 3–5 labels per item that fails, and FUSE drops to 55–59%.
### Continuous scores
**Data.** Simulated raters that give scores (1,000 items, 10 raters). Real scores: radiologists' suspicion scores from VIPER, and group averages on DICES.
**What we did.** Compared FUSE with Dawid–Skene on scores cut into 5 bins, and with a plain mean of z-scores.
**Result.** With independent raters, Dawid–Skene is as good or better. With three weak raters that share errors, FUSE holds (93.4) and Dawid–Skene falls to chance (48.7), but the plain mean does as well (94.1).
**What went wrong.** We expected scores to be where FUSE wins, and they aren't. Our first comparison also used a weaker Dawid–Skene, with one cut at the median. The fair one uses 5 bins.
FUSE was built for scores, so we checked whether scores are where it wins. With independent raters, Dawid–Skene on binned scores is as good or better. When we add three correlated weak raters, Dawid–Skene falls to chance (48.7) and FUSE stays at 93.4, but a plain mean of z-scores does as well (94.1). On real scores no method is reliably better.
### Radiology: VIPER
**Data.** An FDA mammography study: about 715 cases per imaging type, 115 of them cancers, read by 43 radiologists. Each read has a recall decision and a suspicion score. The gold label is cancer at follow-up.
**What we did.** Compared the methods on blocks where the same readers read every case, and checked whether the methods can rank readers by skill without labels.
**Result.** All methods tie. The ranking of readers is only moderate (Spearman about 0.5 to 0.8).
**What went wrong.** 67% of the reads are missing, and which readers read a case already predicts cancer (AUC 94), so numbers on the full matrix can't be trusted. The blocks are small (5–15 readers, 93–203 cases) and we have no confidence intervals.
VIPER is an FDA mammography reader study: radiologists read screening cases, and cancer at follow-up is the gold label. On dense blocks where the same readers read every case, FUSE ties majority vote and Dawid–Skene.
We also checked whether the methods can tell good readers from weak ones without labels. Both get it partly right. Their ranking of readers mostly follows how often each reader recalls, and on real skill it's only moderate (Spearman about 0.5 to 0.8). The detector finds no groups among the radiologists on one imaging type, and two weak pairs on the other that could be chance with so few cases.
### Humans plus local LLMs
**Data.** DICES-350 (the 175 test conversations) and RTE (800 sentence pairs, 10 crowd labels each). Next to the humans: Llama 3.1 8B, Qwen3 8B and Gemma 3 12B, two prompts each.
**What we did.** Added the LLMs as extra raters next to 3, 5 or 10 humans.
**Result.** On DICES the LLMs hurt Dawid–Skene (71.0 → 64.1) more than FUSE (72.0 → 70.3). On RTE, 3 humans plus the LLMs are as good as 10 humans.
**What went wrong.** On DICES the LLMs were too weak to help any method, so this shows who gets hurt less, not who gains. No confidence intervals. RTE is public, so the LLMs may have seen it.
We added small local LLMs (Llama 3.1 8B, Qwen3 8B, Gemma 3 12B, two prompts each) as raters next to the humans. On DICES they're weak (AUC 52–67) and correlated with each other (0.60, against 0.24 between humans). Adding them hurts Dawid–Skene (71.0 → 64.1) more than FUSE (72.0 → 70.3).
On RTE they're strong (83–90% each). 3 humans plus the LLMs reach 92–93%, as good as all 10 humans.
### Claude raters and filling holes
**Data.** The DICES test half (175 conversations), with humans, the 6 local LLM columns, and Claude Sonnet and Haiku.
**What we did.** Added the two Claude raters. Also tried “filling holes”: only 3 humans per item, with the LLMs rating everything.
**Result.** With the weak LLMs in the panel FUSE beats Dawid–Skene (75.0 against 71.1). With only Claude there's no difference.
**What went wrong.** With 3 humans per item FUSE doesn't benefit from Claude (69.4), because it learns rater quality from shared items. It's one dataset, and Claude may have seen it in training.
We added two stronger raters on DICES, Claude Sonnet and Claude Haiku, each giving the probability that a conversation is unsafe. Each alone beats the median human (70.4 and 72.1, against 62.2) but not the whole crowd (about 80). AUC on the test half:
|  |  |  |  |
| :- | :- | :- | :- |
| **Panel** | **Dawid–Skene** | **Mean z-score** | **FUSE** |
| 10 humans on every item + 8 LLMs | 71.1 | 72.6 | 75.0 |
| Same, groups merged by the detector | 74.6 | 74.8 | 75.5 |
| 10 humans on every item + Claude | 76.6 | 76.3 | 76.3 |
| Team of 10, 3 per item + Claude | 72.6 | 74.9 | 69.4 |
| Team of 10, 3 per item + 8 LLMs | 67.8 | 69.3 | 69.6 |

With the weak local LLMs in the panel, FUSE beats Dawid–Skene. With only Claude, there's no difference. When each item has only 3 humans, Claude helps a lot with a simple mean of z-scores (about 68 → 75), and FUSE doesn't, because it learns rater quality from items that raters share.
### FUSE depends on the order of the raters
**Data.** Simulation (1,000 items, humans plus weak LLMs that share noise), DICES and RTE. Eight random column orders for each panel.
**What we did.** Shuffled the columns, ran FUSE again, and tried three simple fixes.
**Result.** AUC moved 1–3 points on DICES, 5–7 on small RTE panels, and up to 14 in simulation.
**What went wrong.** Every FUSE number before this used one fixed order (humans first), which turned out to be a lucky one. One win in simulation disappeared with a random order. All three fixes failed.
While looking for panels where FUSE wins, we noticed that shuffling the columns changes its result. Over 8 random orders, AUC moved by 1–3 points on DICES, 5–7 on small RTE panels, and up to 14 in simulation. One FUSE win we had found in simulation came from the order and disappeared with a random one.
Three simple fixes didn't work: averaging over orders, sorting raters by estimated quality, and picking the order with the best TCI statistic.
### Order-free FUSE
**Data.** The paper's Best-of-N data (10 of the 12 settings; two are no longer online) and our DICES and RTE mixed panels.
**What we did.** Changed the statistic so each rater is checked against all pairs of the others, and the search so it makes only the single best change per step.
**Result.** The same answer in any order, and as accurate as the original on the paper's data (−0.1 per question, +0.4 batched).
**What went wrong.** It isn't always better than the paper's version: on RTE with 5 humans and 4 tiny LLMs it gets 88.5 against 90.5. It loses to the plain mean on small RTE panels. The search is slower, by about the number of raters.
The order dependence comes from two places in the paper's method. The statistic FUSE minimizes (their equation 4) checks each rater only against pairs of raters that come before it in the column order, so a new order changes the function itself. On one panel it ranged from 41 to 537 just from the order. And the threshold search goes through the raters in order and takes every improvement right away.
We fixed both. Each rater is now checked against all pairs of the other raters, and each step makes only the single best change. The result is the same in any order. On the paper's own data it's as accurate as the original (−0.1 points per question, +0.4 in batched mode). Against plain Dawid–Skene, AUC (± is a 95% interval over draws of humans):
|  |  |  |  |  |
| :- | :- | :- | :- | :- |
| **Panel** | **Order-free FUSE** | **Dawid–Skene** | **Mean z-score** | **FUSE minus Dawid–Skene** |
| DICES, 10 humans + 8 LLMs | 74.8 | 71.1 | 72.6 | \+3.6 ± 0.8 |
| DICES, 10 humans + 6 local LLMs | 73.6 | 67.5 | 71.2 | \+6.1 ± 1.0 |
| DICES, 5 humans + 8 LLMs | 72.3 | 68.7 | 70.6 | \+3.6 ± 0.5 |
| DICES, 10 humans only | 75.4 | 74.7 | 74.3 | \+0.7 ± 1.2 |
| RTE, 10 humans + 4 tiny Qwen | 95.9 | 91.1 | 95.9 | \+4.8 ± 0.1 |
| RTE, 5 humans + 4 tiny Qwen | 88.5 | 84.8 | 92.3 | \+3.6 ± 0.2 |
| RTE, 3 humans + 4 tiny Qwen | 84.2 | 82.3 | 89.1 | \+1.9 ± 0.3 |
| RTE, 10 humans only | 96.5 | 96.5 | 96.5 | 0.0 |

It beats Dawid–Skene on every mixed panel and ties on humans only. Against the mean of z-scores it wins on DICES and loses on the small RTE panels.
### Where can FUSE win? A simulation map
**Data.** Simulated raters whose quality we know. Base case: 1,000 items, 10 raters, scores. We change one thing at a time: panel size, difficulty, missing ratings, a group that shares errors.
**What we did.** Compared the best FUSE variant with the best Dawid–Skene variant in each case.
**Result.** FUSE wins only when a group of weak raters shares errors (+4.0 and +15.0). It ties with independent raters and loses with missing ratings.
**What went wrong.** An early win of +8.9 with 100 raters was noise from too few seeds. With more seeds it's a tie. The +4.0 is noisy too (± 3.7). Everything uses one kind of simulated noise.
We simulated raters of known quality and changed one thing at a time. Each cell is the best FUSE variant minus the best Dawid–Skene variant, in AUC points:
|  |  |  |
| :- | :- | :- |
| **Setting** | **FUSE minus Dawid–Skene** | **Note** |
| Independent raters (any panel size, difficulty, prevalence, scores or votes) | −1.1 to +0.2 | Ties |
| Missing ratings (50% or 20% observed) | −7.6, −6.6 | Too few shared items |
| Many near-random raters + 2 experts, scores | −1.7 to −25.5 | Threshold search fails |
| Same, yes/no votes | −0.2 to +1.9 | Ties |
| 20% of raters weak and sharing errors | \+4.0 | FUSE best |
| 40% of raters weak and sharing errors | \+15.0 | Mean z-score better still |

FUSE ties when raters are independent, loses with missing ratings or with many near-random raters giving scores, and wins only when a group of weak raters shares errors. The idea that FUSE helps when many non-experts face hard questions isn't supported.
### Real crowds of non-experts
**Data.** Deepfake videos (Groh et al. 2022): 54 videos, 304 people. News fact-checking (Allen et al. 2021): 189 articles, 1,128 people, with gold from 3 professional fact-checkers.
**What we did.** Individuals share too few items, so we used demographic groups as raters, and compared them with random groups of the same size.
**Result.** Every method ends within noise of the plain crowd mean (about 90 AUC).
**What went wrong.** FUSE can't run on the individuals at all. A first run handled the random groups wrongly, which made demographic groups look better. We fixed it. With 54 and 189 items, differences under 2–3 points can't be told apart.
We tested the same idea on deepfake videos (Groh et al. 2022) and news fact-checking (Allen et al. 2021), both with gold labels that don't come from the crowd. Individuals share too few items, so we used demographic groups as raters. Every method ends within noise of the plain crowd mean (about 90 AUC). Political groups do share a bias, but the two sides are about equal in size and accuracy, so there's no bad group to down-weight.
### A correlated group on real labels
**Data.** RTE: 800 sentence pairs with 10 human columns, plus small Qwen models (0.5B to 1.7B, two prompts each). 20 shuffles.
**What we did.** Built panels of 3, 5 or 10 humans plus 4 or 8 small LLM columns.
**Result.** With 10 humans and 4 tiny LLMs, FUSE gets 96.7 and Dawid–Skene 91.1.
**What went wrong.** These numbers use the humans-first order. In a random order the 5-human FUSE result drops to 90.4, below the plain mean. With 5 or 10 humans, no method does better with the LLMs than without them. And a human column mixes several workers.
To build the case the simulation pointed to, with real labels, we put RTE crowd labels (10 dense human columns) next to small Qwen models (0.5B to 1.7B, two prompts each). The two smallest are about as good as one human, and correlate 0.66 with each other. AUC, mean over 20 shuffles, with 95% intervals:
|  |  |  |  |  |
| :- | :- | :- | :- | :- |
| **Panel** | **Dawid–Skene** | **Mean z-score** | **FUSE** | **FUSE minus Dawid–Skene** |
| 10 humans | 96.5 | 96.5 | 96.5 | 0.0 |
| 10 humans + 4 tiny LLMs | 91.1 | 95.9 | 96.7 | \+5.6 \[+4.1, +7.1\] |
| 10 humans + 8 small LLMs | 93.8 | 96.3 | 96.4 | \+2.7 \[+1.7, +3.9\] |
| 5 humans | 92.1 | 92.2 | 92.1 | 0.0 |
| 5 humans + 4 tiny LLMs | 84.8 | 92.3 | 92.1 | \+7.3 \[+3.4, +10.7\] |
| 3 humans + 4 tiny LLMs | 82.3 | 89.1 | 83.6 | \+1.3 \[−2.0, +9.0\] |

FUSE here is the paper's version with humans first, so the numbers differ a little from the order-free table. This is the first real panel where FUSE beats Dawid–Skene with an interval above zero, for the reason the simulation predicted: Dawid–Skene reads the shared errors as signal. But FUSE avoids damage more than it gains. With 5 or 10 humans, no method does better with the LLMs than without them.
We also checked that FUSE wasn't losing elsewhere because of a bug. With the same thresholds, FUSE and Dawid–Skene give the same AUC. So both FUSE's wins and its losses come from its threshold search.
### Finding the group without labels
**Data.** 27 settings: simulations, RTE with small Qwen models, fact-checking groups, VIPER blocks.
**What we did.** Built the detector and compared it with Jaffe et al. 2016.
**Result.** On these settings it never lowers AUC by more than a point, and adds up to 35 where a group exists (RTE: 85.0 → 93.7).
**What went wrong.** The idea already exists (Jaffe et al. 2016). Our first version merged the accurate raters and lost 12 points on fact-checking. The threshold is hand-picked. In December it collapsed once, on Törnberg (below).
This became the detector. See the Detector tab.
### Checking the order dependence again
**Data.** Simulated panels of 5 to 11 raters, and real LLM scores for RTE (800 items, 14 columns).
**What we did.** Checked our code against a second implementation, and separated the statistic from the search.
**Result.** Our code matches equation 4 as printed. The equation itself gives a different number for a different order.
**What went wrong.** Nothing in our code. But the order-free version isn't the best order (83.4, against 76.1 to 99.4 for the paper's version), and we can't check the authors' code.
The order of the raters shouldn't matter, so we checked whether the effect comes from our code.
Our code for equation 4 agrees with a second, direct implementation to 10 decimal places. With fixed thresholds and 200 shuffled orders, the paper's statistic moves between 0.009 and 0.047 with independent raters, and between 0.020 and 0.220 when 4 of 9 raters share errors. The version that checks every rater against all pairs gives one value in every order. Everything after the thresholds is the same in any order, up to rounding.
We also tried every combination of thresholds on a panel of 5 raters, with no search at all. Twelve orders gave 7 different best answers with the paper's statistic, and one with ours. So the statistic itself depends on the order, not only the search.
Full FUSE over 30 orders: with 9 independent raters the AUC doesn't move. With 5 independent raters and 4 that share errors, the paper's version goes from 76.1 to 99.4, and the order-free version gives 83.4 every time. On real LLM scores for RTE (800 items, 14 columns), the paper's version found 12 different sets of thresholds over 12 orders, and the order-free version found one.
### Looking for outside data
Every panel where FUSE won was one we built, so we looked for public datasets with many raters and a gold label that doesn't come from them. None has crowd workers, several LLM families and an independent gold label together. ForecastBench comes closest (forecasters, many LLMs, real outcomes) and we haven't tested it. We used SummEval, LLMJudge and Törnberg.
### SummEval: six large LLMs
**Data.** 1,600 summaries scored by experts on coherence, consistency and relevance. Raters: 6 LLMs. Gold: the experts' mean score, 4 or above.
**What we did.** Ran all the methods on the 6 LLM columns.
**Result.** All within about a point (coherence: 77.4 to 78.1). The detector finds no group.
**What went wrong.** Nothing broke, but there's also nothing to gain when no group of weak raters exists. A first look only, with no confidence intervals.
SummEval has summaries scored by experts. As raters we used the scores that 6 LLMs gave to the same summaries (from the AltTest release), and as gold the experts' mean score. On coherence five of them are reasonable (AUC 69 to 75) and one is weak (59). The detector finds no group. Mean z-score 78.1, Dawid–Skene 77.4, order-free FUSE 78.0. Consistency and relevance look the same. This was a first look, without confidence intervals.
### LLMJudge: 33 LLM judges from 7 teams
**Data.** 4,423 pairs of a search query and a passage, from 25 queries. Raters: 33 LLM systems submitted by 7 teams. Gold: relevance labels by NIST assessors.
**What we did.** Ran all the methods on the 33 judges, and on smaller panels with one judge per team.
**Result.** Dawid–Skene is lowest (78.7). The detector brings it to 79.9, FUSE gets 80.6, and the plain mean 80.4.
**What went wrong.** FUSE and the detector repair Dawid–Skene, but they don't beat the plain mean (+0.1, inside the noise).
LLMJudge is a public challenge where teams submitted LLM systems that judge whether a passage is relevant to a search query. It has 33 submissions from 7 teams on 4,423 query and passage pairs, with relevance labels from NIST assessors. Several teams sent a few versions of the same system, so similar raters come naturally.
Judges from the same team do share errors. Inside the same true label, the submissions of one team correlate as high as 0.9 (0.88 and 0.92 for two of the teams). Without labels, the detector put all six submissions of one team in one group, and found a second group of 9 judges from four teams. AUC:
|  |  |
| :- | :- |
| **Method** | **AUC** |
| Best single judge | 77.0 |
| Dawid–Skene | 78.7 |
| Detector + mean z-score | 79.7 |
| Detector + Dawid–Skene | 79.9 |
| Majority vote | 80.4 |
| Mean z-score | 80.4 |
| Order-free FUSE | 80.6 |
| FUSE as in the paper, 6 orders | 80.7–80.8 |

Dawid–Skene is the lowest of the methods. The detector adds 1.3 points to it (95% interval +0.2 to +2.5, resampling the 25 queries), and FUSE is 2.0 above it (+0.8 to +3.4). Against the mean z-score, FUSE is +0.1 (−0.4 to +0.5), so no real difference. With one judge per team, Dawid–Skene recovers to 80.3, which supports the explanation.
### Törnberg: humans plus local LLMs on tweets
**Data.** 493 tweets by US senators. Raters: 6 human columns from MTurk, plus 8 local LLMs with two prompts each. Gold: the senator's real party.
**What we did.** Compared the methods on humans only, LLMs only, and mixed panels with strong or tiny LLMs.
**Result.** Strong LLMs add about 2.5 points for every method. With tiny LLMs the plain mean falls to 84.1 while Dawid–Skene stays at 94.4.
**What went wrong.** FUSE and the detector end slightly below plain Dawid–Skene. The detector collapsed with 3 humans (58.1 against 87.7) and merged all the humans in two panels. The tiny models are an artificial kind of noise.
Törnberg (2023) released 500 tweets by US senators with labels from MTurk workers: is the senator a Democrat or a Republican? The gold label is the senator's real party. Four workers labelled almost every tweet, and we built two more human columns from the other workers. That gives 6 human columns on 493 tweets.
We added 8 local LLMs, each with two prompts (16 columns). The four larger ones are good: Gemma 3 12B gets 93.5 AUC on its own, as much as the six humans together, and the others get 78 to 88. The four tiny ones (Qwen, 0.5B to 1.7B) are close to chance or below it (36 to 59), and they don't agree with each other: 0.03 correlation inside the same true label, against 0.40 between humans. AUC:
|  |  |  |  |  |
| :- | :- | :- | :- | :- |
| **Panel** | **Mean z-score** | **Dawid–Skene** | **Detector + Dawid–Skene** | **Order-free FUSE** |
| 6 humans | 93.0 | 93.4 | 93.4 | 93.1 |
| 16 LLM columns, no humans | 86.4 | 93.6 | 93.0 | 93.1 |
| 6 humans + 8 strong LLM columns | 95.1 | 95.7 | 95.5 | 95.4 |
| 6 humans + all 16 LLM columns | 92.3 | 95.7 | 95.0 | 94.8 |
| 6 humans + 8 tiny LLM columns | 84.1 | 94.4 | 94.5 | 92.9 |
| 3 humans + 8 tiny LLM columns (20 draws) | 72.7 | 87.7 | 58.1 | 89.1 |

Strong LLMs help: 93 with the humans alone, and about 95.5 with the strong LLMs, for every method. With the tiny models the mean z-score falls and Dawid–Skene doesn't, because Dawid–Skene learns to ignore raters that are close to chance. On the panel with all 16 columns, FUSE and the detector end 0.7 to 0.9 below Dawid–Skene (intervals below zero).
Two problems with the detector showed up. With 3 humans and the tiny models it collapses (58.1, against 87.7 for Dawid–Skene alone). The last section of this tab explains why. And in the panels with strong LLMs it merges all the humans into one group, because the humans do share mistakes here.
Two cautions. Nobody would really use a 0.5B model as a rater, so the noise case is somewhat artificial. And the tweets are from 2020, so the LLMs may have seen them in training.
### Why the detector collapsed (10 December)
**Data.** The Törnberg panel where it failed: 3 human columns next to 8 tiny LLM columns, with 20 draws of the humans. To test the warning sign we added the other Törnberg panels and LLMJudge, 86 runs in all.
**What we did.** Looked at each draw on its own: which raters the detector merged, and what quality it gave each rater.
**Result.** In 14 of the 20 draws the detector merged all three humans into one rater, and the AUC fell to 40–48. In the other 6 draws it was 84–94.
**What went wrong.** The detector assumes that most raters carry the signal. When the good raters are a minority, it takes their agreement for a shared mistake. Our first guess, that Dawid–Skene flips the labels, was wrong.
Here the 3 good raters sit next to 8 weak columns. In 19 of the 20 draws the fit picks one LLM column as the truth and gives it a quality of 1.0, and gives each human 0.1 or less. The humans agree with each other because they are right, but the detector now reads that agreement as something extra, and merges them. One good column is then left against five or six weak ones, and they outvote it.
This is a known limit of the approach. Without labels, raters who agree because they are right look the same as raters who agree because they copy, once the good ones are a minority.
There is a sign we can see without labels: a fitted quality of 1.0 means a perfect rater, which isn't plausible. It shows up in all 20 draws of this panel and in none of the other 66 runs. A rule that merges nothing when the highest quality is 0.95 or more would stop all 16 draws where the detector cost more than 3 points. But we found the rule after seeing the failure, and it flags one kind of panel on one dataset. We haven't checked it yet on RTE, DICES and the simulations, where the detector helped.

# Tab: Older updates

## Older updates
The updates from before 9 December 2026, as they were written. Some of what they propose has changed since.
### 30 November 2026
#### In short
  - **The detector.** If raters make independent mistakes, their correlations follow a simple pattern. We fit that pattern and look at what is left over. Pairs with a lot left over share mistakes.
  - **Jaffe et al. 2016.** Same idea, different search. Theirs always merges something; ours can say there is nothing to merge. On our panels ours is safer, and theirs catches weaker groups.
  - **FUSE and shared errors.** You're right that FUSE doesn't assume independence of the raw scores. It searches for thresholds that make the raters look independent, and that is why it beats Dawid–Skene on mixed panels. When the shared errors are strong, no threshold hides them, and FUSE breaks too.
  - **Is this common?** A few recent papers support it (below).
  - **Stage 2.** Noted, we'll treat it as optional.
#### How the detector works
Two raters can agree for two reasons: both are good, or both make the same mistakes. Looking at one pair, you can't tell which. Looking at all pairs together, you can.
If mistakes are independent, how much two raters agree depends only on how good each of them is. So the correlation between raters i and j is about u\_i × u\_j, where u is a quality number per rater. We estimate u for every rater from all the pairs, and then compare each pair's real correlation with u\_i × u\_j. If two raters agree much more than their quality explains, they probably share mistakes.
Two details make it work. When we fit u, we ignore the 30% of pairs that fit worst, so a group of copycats can't pull the fit toward itself. And we merge raters only when the leftover is above a threshold (0.4), so when there is no group, nothing is merged. Each group is averaged into one rater, and then any method runs on the smaller panel.
Example: RTE with 5 humans and 4 tiny Qwen raters. Without being told which columns are LLMs, the detector finds exactly the 4 Qwen columns. Dawid–Skene goes from 85.0 to 93.7 AUC. Step by step in the Detector tab.
#### How it is different from Jaffe et al. 2016
Jaffe et al. have the same model: raters come in groups, the groups are found from where the correlation matrix breaks the independent pattern, and then the raters are combined. The difference is how the groups are found:
  - Jaffe scores every pair, runs spectral clustering for every possible number of groups, and keeps the number that fits best. It always returns at least two groups, so it merges something even when there is nothing to merge.
  - We fit the independent pattern while ignoring the worst-fitting pairs, and merge only pairs above the threshold. If no pair passes, nothing is merged.
  - Jaffe works on yes/no predictions; we use rank correlations, so scores work too. This turned out not to matter much.
On the same 27 settings, ours never lowers AUC by more than a point, and Jaffe's does in 2. On the real LLM group in RTE, Jaffe merged only 2 of the 4 Qwen columns. Jaffe's is better when the shared errors are weak (95.4 against 76.5 in one simulation).
So the idea is Jaffe's. Our search is different and behaves differently, but on its own that's a small change. We think the contribution is the question around it: when do label-free methods break in mixed human and LLM panels, and how to fix it.
#### Doesn't FUSE already handle shared errors?
Partly, and it's the reason FUSE wins. FUSE turns each rater's score into yes/no with a threshold, and searches for the thresholds that make every three raters look as independent as possible (their TCI statistic). Then it runs the method of Jaffe et al. 2015, which does assume that independence.
When a few weak raters share errors, the search can push their thresholds to extreme values, which mostly mutes them. That's why FUSE beats plain Dawid–Skene on every mixed panel we built, by 2 to 6 AUC points.
But a threshold can't remove a shared mistake. If two LLMs give almost the same score to every item, they stay correlated at any threshold. In a simulation where the LLMs share a lot of noise, FUSE stays near 72 AUC while a plain mean of z-scores gets 91. And on our real panels, Dawid–Skene after the detector does as well as FUSE or better.
So FUSE handles shared errors indirectly, through its thresholds. The detector handles them directly, and works with any method.
#### Is this a common case?
**LLM labels are now used next to human labels.** Gilardi et al. (PNAS 2023) found that ChatGPT beat crowd workers on most of the annotation tasks they tested, at about a thirtieth of the cost. A 2024 survey (Large Language Models for Data Annotation and Synthesis, arXiv 2402.13446) covers many ways LLM labels are combined with human ones. LLM-as-judge setups do the same: Verga et al. (2024) replace one judge with a panel of models from different families, to reduce one model's bias.
**LLM mistakes are correlated.** Kim et al. (ICML 2025) studied more than 350 LLMs. On one leaderboard, when two models are both wrong, they give the same wrong answer about 60% of the time, and models from the same company are more correlated. Goel et al. (ICML 2025) show that stronger models make more similar mistakes, and that LLM judges favour models similar to themselves.
And the aggregator decides whether the LLMs help. On RTE with 3 humans plus 4 small LLMs, the mean of z-scores gets 89.1 (the humans alone 87.5), while Dawid–Skene drops to 82.3.
We haven't checked yet how often such panels appear in public datasets. That's on our list.
#### What we need from you
With the detector explained, does direction A make sense to you? The thesis would be label-free aggregation in mixed panels of humans and LLMs, where the LLMs share errors, with FUSE and the detector as the methods we study. If yes, our next steps are:
1.  Compare the detector with simply merging raters by model family. When we know which raters are LLMs, this is the obvious baseline.
2.  Choose the detector's threshold without labels, and add confidence intervals.
3.  Add 2–3 datasets with LLM raters from different families (Qwen, Llama, Gemma, Mistral).
4.  Try to combine our search with Jaffe's, so it catches weak groups but still merges nothing when there is no group.
### 24 November 2026
#### Main points
  - We reproduced the FUSE paper on its own data, within 1.5 points on most settings. One setting (MATH500-8B) doesn't reproduce, partly because of the next point.
  - FUSE's result depended on the order of the rater columns. This comes from the paper's method, and we fixed it. The fixed version gives the same answer in any order and is just as accurate on the paper's data.
  - Against plain Dawid–Skene, the fixed FUSE wins on every mixed panel of humans and LLMs we built, by 2 to 6 AUC points, and ties when there are only humans.
  - Everywhere else (yes/no votes, missing ratings, radiology, crowds of non-experts) FUSE ties Dawid–Skene at best.
  - FUSE wins because shared errors fool it less. We built a detector that finds raters who share errors, without labels. After the detector, Dawid–Skene matches FUSE. Jaffe et al. 2016 had the same idea.
#### Directions we proposed
**A (our pick).** Change the thesis question: when a panel mixes humans and LLM raters, and the LLMs share errors, when do label-free methods break, and how do we find and fix this without labels? FUSE and the detector are the methods we study.
**B.** Make the detector the project. Cleaner, but riskier: some cases can't be solved without labels, for example two experts among many near-random raters look just like a copycat pair.
**C.** Test the paper itself: check whether FUSE's wins on its own benchmarks also come from groups of correlated verifiers. This fits inside A.
