# All experiments and their results (as of 13 December 2026)

One place for every experiment we ran: what it was, on what data, what came out, and what went
wrong. The datasets are described in [datasets.md](datasets.md). The same material, written for
the mentor, is in the Google Doc (tabs Updates and Experiments).

Numbers are AUC in percent unless a row says accuracy. "FUSE" is the paper's version up to the
order experiments and the order-free version after them; each table says which.

## 1. Every experiment in one table

| # | Experiment | Data | Result | What went wrong | Files |
|---|---|---|---|---|---|
| 1 | Reproducing the paper | The paper's own data: 12 settings, LLM answers scored by 7–32 automatic verifiers | Within 1.5 points on the 70B settings | MATH500-8B doesn't reproduce (66 against 83.9). Part of the gap is the column order | [README.md](../README.md) |
| 2 | DICES: one crowd | 350 chatbot conversations, 123 crowd raters, expert labels | FUSE gives the same as majority vote (65.1%) | The crowd itself caps every method at about 72% | [DICES.md](../results/DICES.md), [DICES990_BLOCKS.md](../results/DICES990_BLOCKS.md) |
| 3 | Missing ratings | Four crowd benchmarks with up to 98% of the ratings missing, and DICES | After our fix FUSE ties Dawid–Skene (RTE: 92.0 against 93.0) | The paper fills a missing rating with zero, which counts as a vote (RTE: 69.1). Our fix still fails with 3–5 labels per item | [MISSING_REAL.md](../results/MISSING_REAL.md), [MISSING_SIM.md](../results/MISSING_SIM.md) |
| 4 | Continuous scores | Simulated scores, radiology scores, DICES group averages | With weak raters that share errors FUSE holds (93.4), but the plain mean does as well (94.1) | Scores are not where FUSE wins. Our first comparison used a weaker Dawid–Skene | [CONTINUOUS.md](../results/CONTINUOUS.md) |
| 5 | Radiology: VIPER | About 715 mammography cases, 43 radiologists, cancer at follow-up as gold | All methods tie | 67% of the reads are missing, and which readers read a case already predicts cancer | [VIPER.md](../results/VIPER.md), [VIPER_RECALL.md](../results/VIPER_RECALL.md) |
| 6 | Humans plus local LLMs | DICES and RTE, plus 3 local LLMs with two prompts each | On DICES the LLMs hurt Dawid–Skene (71.0 → 64.1) more than FUSE (72.0 → 70.3) | The LLMs were too weak on DICES to help any method. No confidence intervals | [MIXED_PANEL.md](../results/MIXED_PANEL.md), [MIXED_PANEL_RTE.md](../results/MIXED_PANEL_RTE.md) |
| 7 | Claude raters | DICES, plus Claude Sonnet and Haiku | With weak LLMs in the panel FUSE beats Dawid–Skene (75.0 against 71.1). With only Claude, no difference | With 3 humans per item FUSE doesn't benefit from Claude. Claude may have seen DICES | [CLAUDE_RATERS.md](../results/CLAUDE_RATERS.md) |
| 8 | Order of the raters | Simulation, DICES, RTE, with 8 random column orders | AUC moves 1–3 points on DICES, 5–7 on small RTE panels, up to 14 in simulation | All our earlier FUSE numbers used one lucky order. One simulated win disappeared | [FUSE_ORDER.md](../results/FUSE_ORDER.md) |
| 9 | Order-free FUSE | The paper's data (10 of 12 settings) and our mixed panels | Same answer in any order, as accurate as the original on the paper's data | Not always better than the paper's version (RTE: 88.5 against 90.5). Slower | [FUSE_ORDER_FREE.md](../results/FUSE_ORDER_FREE.md), [ORDER_FREE_BON.md](../results/ORDER_FREE_BON.md) |
| 10 | Simulation map | Simulated raters, one thing changed at a time | FUSE wins only when weak raters share errors (+4 to +15 over Dawid–Skene) | An early +8.9 win was noise from too few seeds | [REGIME_MAP.md](../results/REGIME_MAP.md) |
| 11 | Real crowds of non-experts | Deepfake videos (54 videos, 304 people) and news fact-checking (189 articles, 1,128 people) | Every method within noise of the plain crowd mean (about 90) | FUSE can't run on individuals, so raters are demographic groups. A first run had a mistake that we fixed | [HARD_CROWDS.md](../results/HARD_CROWDS.md) |
| 12 | A correlated group on real labels | RTE: 10 human columns plus tiny Qwen models | 10 humans + 4 tiny LLMs: FUSE 96.7, Dawid–Skene 91.1 | Uses the humans-first order. No method gains from adding the LLMs | [CORRELATED_BLOCK_RTE.md](../results/CORRELATED_BLOCK_RTE.md) |
| 13 | The detector | 27 settings: simulations, RTE, fact-checking, VIPER | Never costs more than a point there, adds up to 35 (RTE: 85.0 → 93.7) | The idea is Jaffe et al. 2016. Our first version merged the accurate raters. The threshold is hand-picked | [RESIDUAL_BLOCKS.md](../results/RESIDUAL_BLOCKS.md), [JAFFE_BASELINE.md](../results/JAFFE_BASELINE.md) |
| 14 | Order check (December) | Simulation and real LLM scores for RTE | Our code matches equation 4 as printed. The equation itself depends on the order | The order-free version is stable but not the best order (83 against 76 to 99) | [order_check](../experiments/2026-12/order_check/output.txt) |
| 15 | SummEval | 1,600 summaries, 6 large LLMs, expert gold | All methods within about a point (77.4 to 78.1) | A first look only, no confidence intervals | [dataset_first_look](../experiments/2026-12/dataset_first_look/output.txt) |
| 16 | LLMJudge | 4,423 query and passage pairs, 33 LLM judges from 7 teams, NIST labels | Dawid–Skene lowest (78.7), FUSE 80.6, plain mean 80.4 | FUSE and the detector repair Dawid–Skene but don't beat the plain mean | [llmjudge_check](../experiments/2026-12/llmjudge_check/output.txt) |
| 17 | Törnberg | 493 senator tweets, 6 human columns, 8 local LLMs with two prompts each | With tiny LLMs the plain mean falls to 84.1. Dawid–Skene 94.4, FUSE 92.9 | The detector collapsed with 3 humans (58 against 88) | [tornberg_check](../experiments/2026-12/tornberg_check/output.txt) |
| 18 | Why the detector collapsed (10 December) | Törnberg: 3 humans + tiny LLMs, 20 draws | It merged all the humans in 14 of 20 draws, because they were a minority | A warning sign exists, but it's tested on one dataset only | [detector_collapse_check](../experiments/2026-12/detector_collapse_check/output.txt) |

## 2. FUSE against the best method, panel by panel

"Best" is among the methods compared on that panel (majority vote, mean z-score, Dawid–Skene,
detector + Dawid–Skene where it was run, FUSE). From "DICES, 10 humans + 8 LLMs" down, FUSE is
the order-free version. Above it, FUSE is the paper's version with the missing-ratings fix where
ratings are missing.

| Panel | FUSE | Best method | Its score |
|---|---:|---|---:|
| DICES-350, every rater a column (accuracy) | 65.1 | Dawid–Skene | 68.6 |
| DICES-990, dense blocks (accuracy) | 75.6 | Dawid–Skene | 76.3 |
| RTE with missing ratings (accuracy) | 92.0 | Dawid–Skene | 93.0 |
| D_PosSent (accuracy) | 95.6 | Dawid–Skene | 95.9 |
| D_Product (accuracy) | 92.6 | Dawid–Skene | 93.8 |
| Bluebird (accuracy) | 88.9 | tie with Dawid–Skene | 88.9 |
| DICES-990, whole matrix (accuracy) | 77.7 | **FUSE** | 77.7 |
| Simulated scores, 15% positive | 96.7 | Dawid–Skene | 99.5 |
| Simulated scores, 3 weak raters that share errors | 93.4 | Mean z-score | 94.1 |
| DICES, 10 humans + 8 LLMs | 74.8 | **FUSE** | 74.8 |
| DICES, 10 humans + 6 local LLMs | 73.6 | **FUSE** | 73.6 |
| DICES, 5 humans + 8 LLMs | 72.3 | **FUSE** | 72.3 |
| DICES, 10 humans + Claude | 76.3 | Dawid–Skene | 76.6 |
| DICES, 3 humans per item + Claude | 69.4 | Mean z-score | 74.9 |
| DICES, 10 humans only | 75.4 | **FUSE** | 75.4 |
| RTE, 10 humans + 4 tiny LLMs | 95.9 | tie with mean z-score | 95.9 |
| RTE, 5 humans + 4 tiny LLMs | 88.5 | Detector + Dawid–Skene | 93.7 |
| RTE, 3 humans + 4 tiny LLMs | 84.2 | Mean z-score | 89.1 |
| RTE, 10 humans only | 96.5 | all tie | 96.5 |
| SummEval, 6 LLMs (coherence) | 78.0 | Mean z-score | 78.1 |
| LLMJudge, 33 judges | 80.6 | **FUSE** | 80.6 |
| Törnberg, 6 humans only | 93.1 | Dawid–Skene | 93.4 |
| Törnberg, 6 humans + strong LLMs | 95.4 | Dawid–Skene | 95.7 |
| Törnberg, 6 humans + all 16 LLM columns | 94.8 | Dawid–Skene | 95.7 |
| Törnberg, 6 humans + tiny LLMs | 92.9 | Detector + Dawid–Skene | 94.5 |
| Törnberg, 3 humans + tiny LLMs | 89.1 | **FUSE** | 89.1 |

Of 26 panels, FUSE is best on 7, tied on 3 and not best on 16. Where it is first, the margin is
clear only on the three DICES panels with weak LLMs (2 to 2.5 points). Notes: the two
"+ Claude" rows use the paper's FUSE with humans first, and the 93.7 for RTE with 5 humans comes
from a run with a logistic step at the end, so that row is not exactly like for like.

## 3. How far each method is from the best

For each of the 23 panels where order-free FUSE, Dawid–Skene and the mean z-score were all run,
the gap is the best of the three scores minus the method's score
([regret_table](../experiments/2026-12/regret_table/)).

| Method | Mean gap | Worst gap | Std | Best or tied | Panels with gap > 2 | Gap > 5 |
|---|---:|---:|---:|---:|---:|---:|
| Order-free FUSE | 0.7 | 4.9 | 1.2 | 10 | 2 | 0 |
| Dawid–Skene | 1.6 | 7.5 | 2.4 | 12 | 6 | 3 |
| Mean z-score | 3.2 | 16.4 | 4.4 | 5 | 10 | 4 |

Worst gap per dataset:

| Dataset | Order-free FUSE | Dawid–Skene | Mean z-score |
|---|---:|---:|---:|
| DICES | 0.0 | 6.1 | 2.4 |
| RTE | 4.9 | 7.5 | 0.0 |
| SummEval | 0.1 | 0.7 | 0.0 |
| LLMJudge | 0.0 | 1.9 | 0.2 |
| Törnberg | 1.5 | 1.4 | 16.4 |

This is a description, not a test. 13 of the 23 panels are from Törnberg, there are only 5
datasets, and the panels were chosen after the results were seen. On RTE the mean z-score beats
FUSE on every panel, so "FUSE loses least" rests mainly on the mean z-score failing on Törnberg
with tiny LLMs.

## 4. Reproducing the paper, before and after the order fix

Selection accuracy (%). "Ours" is the best of our configurations with the paper's version of
FUSE in the dataset's column order ([README](../README.md)).

| Setting | Ours | Paper | Gap |
|---|---:|---:|---:|
| GPQA-70B | 67.0 | 66.8 | +0.2 |
| GPQA-Diamond-70B | 64.4 | 64.4 | 0.0 |
| MATH500-70B | 94.1 | 92.8 | +1.3 |
| MMLU-70B | 93.9 | 94.1 | −0.2 |
| MMLU-Pro-70B | 91.6 | 91.4 | +0.2 |
| GPQA-8B | 38.7 | 40.5 | −1.8 |
| GPQA-Diamond-8B | 42.9 | 42.7 | +0.2 |
| MMLU-8B | 86.7 | 84.9 | +1.8 |
| MMLU-Pro-8B | 69.0 | 69.8 | −0.8 |
| HLE | 53.7 | 54.3 | −0.6 |
| IMO | 62.1 | 63.8 | −1.7 |
| MATH500-8B | 66.0 | 83.9 | −17.9 |

Order-free FUSE on the 10 settings that could be rerun
([ORDER_FREE_BON](../results/ORDER_FREE_BON.md)): mean change of −0.7 points per question and
+0.9 batched against the paper's version in the dataset order, and −0.1 and +0.4 against the
paper's version in random orders. MATH500-8B stays unreproduced (65.2 and 61.8).

## 5. The picture so far

- Dawid–Skene breaks when weak raters share errors (LLMJudge, RTE and DICES with weak LLMs).
- The mean z-score breaks when weak raters are noise (Törnberg with tiny LLMs).
- Order-free FUSE and the detector hold up in both cases but are not the best in either.
- The paper's equation 4 depends on the column order; our code computes it as printed
  ([order_check](../experiments/2026-12/order_check/)).
- The detector merges the good raters when they are a minority next to many weak ones
  ([detector_collapse_check](../experiments/2026-12/detector_collapse_check/)).
