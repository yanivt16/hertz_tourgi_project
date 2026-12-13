# Datasets we worked with (as of 13 December 2026)

Thirteen real datasets, in the order we first used them, plus simulations. For each one: what
it is, who the raters are, where the gold label comes from, what we did with it, and what came
out. Numbers are AUC unless marked as accuracy. The full results are in
[results_overview.md](results_overview.md).

| # | Dataset | Items | Raters | Gold label | LLM raters added by us |
|---|---|---|---|---|---|
| 1 | The paper's Best-of-N data | 12 settings, 123–719 questions each | 7–32 automatic verifiers | Whether the answer is correct | no |
| 2 | DICES-350 | 350 chatbot conversations | 123 crowd raters | Experts | yes |
| 3 | DICES-990 | 990 chatbot conversations | 172 crowd raters, 58% missing | A label we built with an LLM | no |
| 4 | RTE | 800 sentence pairs | 164 crowd workers, 10 per pair | Comes with the benchmark | yes |
| 5 | D_PosSent | 1,000 tweets about companies | 85 crowd workers, 20 per tweet | Comes with the benchmark | no |
| 6 | D_Product | 8,315 pairs of products | 176 crowd workers, 3 per pair | Comes with the benchmark | no |
| 7 | Bluebird | 108 bird images | 39 crowd workers, all on every image | Comes with the benchmark | no |
| 8 | VIPER | About 715 mammography cases per imaging type | 43 radiologists, 67% missing | Cancer at follow-up | no |
| 9 | Deepfakes (Groh et al. 2022) | 54 videos | 304 people | Known by construction | no |
| 10 | Fact-checking (Allen et al. 2021) | 189 news articles | 1,128 laypeople | 3 professional fact-checkers | no |
| 11 | SummEval | 1,600 summaries | 6 LLMs | Experts | the LLMs come with the data |
| 12 | LLMJudge | 4,423 query and passage pairs | 33 LLM systems from 7 teams | NIST assessors | the LLMs come with the data |
| 13 | Törnberg | 493 tweets by US senators | 6 human columns from MTurk | The senator's real party | yes |

## 1. The paper's Best-of-N data

- **What it is.** The data released with the FUSE paper: LLM answers to benchmark questions
  (GPQA, GPQA-Diamond, MATH500, MMLU, MMLU-Pro with 8B and 70B generators, plus HLE and IMO),
  50–100 candidate answers per question, each scored by 7–32 automatic verifiers.
- **What we did.** Wrote FUSE from the paper and compared with the paper's numbers
  ([README](../README.md)). Later: tested the shared-error claim on these 12 settings
  ([RESIDUAL_BLOCKS](../results/RESIDUAL_BLOCKS.md)), ran the paper's FUSE over many column
  orders ([MATH500_ORDERS](../results/MATH500_ORDERS.md)), and ran order-free FUSE on 10 of the
  12 ([ORDER_FREE_BON](../results/ORDER_FREE_BON.md)).
- **What came out.** 11 of 12 settings within 2 points of the paper with the best of our
  configurations. MATH500-8B does not reproduce (66.0 against 83.9). GPQA-70B and
  GPQA-Diamond-70B are no longer on Hugging Face, so they were not rerun with order-free FUSE.

## 2. DICES-350

- **What it is.** Google's DICES (Aroyo et al. 2023): 350 adversarial chatbot conversations,
  each rated safe / unsure / unsafe by all 123 crowd raters, with one expert label per
  conversation (175 unsafe, 175 safe).
- **What we did.** Every rater as a column ([DICES](../results/DICES.md)); demographic groups as
  raters; error analysis ([DICES_ERRORS](../results/DICES_ERRORS.md)); added 6 local LLM columns
  ([MIXED_PANEL](../results/MIXED_PANEL.md)) and Claude Sonnet and Haiku
  ([CLAUDE_RATERS](../results/CLAUDE_RATERS.md)); order dependence and order-free FUSE
  ([FUSE_ORDER](../results/FUSE_ORDER.md), [FUSE_ORDER_FREE](../results/FUSE_ORDER_FREE.md)).
- **What came out.** Per rater, FUSE equals majority vote (65.1% accuracy) and Dawid–Skene is
  ahead (68.6%). With weak LLMs next to 10 humans, order-free FUSE is ahead (74.8 against 71.1
  for Dawid–Skene and 72.6 for the mean z-score). The crowd caps every method at about 72%
  accuracy.

## 3. DICES-990

- **What it is.** The larger DICES set: 990 conversations, 172 raters, 58% of the ratings
  missing, no expert label.
- **What we did.** Built a gold label with an LLM and a written policy
  ([DICES_LLM_LABELS](../results/DICES_LLM_LABELS.md)), ran FUSE on the whole sparse matrix
  ([DICES990](../results/DICES990.md)) and on 5 dense blocks
  ([DICES990_BLOCKS](../results/DICES990_BLOCKS.md)).
- **What came out.** On dense blocks FUSE beats majority vote by 5 points and ties Dawid–Skene
  (75.6 against 76.3 accuracy). The LLM label agrees with the experts only 70% of the time, so
  these numbers are against an imperfect label.

## 4. RTE

- **What it is.** Recognising textual entailment (Snow et al. 2008): 800 sentence pairs, does
  one follow from the other, 164 crowd workers, 10 labels per pair, 94% of the matrix missing.
  Source: CrowdTruth/CrowdTruth-core.
- **What we did.** Missing-ratings test ([MISSING_REAL](../results/MISSING_REAL.md)); added local
  LLMs ([MIXED_PANEL_RTE](../results/MIXED_PANEL_RTE.md)); built 10 dense human columns and put
  tiny Qwen models next to them ([CORRELATED_BLOCK_RTE](../results/CORRELATED_BLOCK_RTE.md));
  order dependence, order-free FUSE and the detector
  ([RESIDUAL_BLOCKS](../results/RESIDUAL_BLOCKS.md)).
- **What came out.** With missing ratings handled, FUSE ties Dawid–Skene (92.0 against 93.0
  accuracy). With 10 humans + 4 tiny LLMs, order-free FUSE 95.9, Dawid–Skene 91.1, mean z-score
  95.9. With 5 humans + 4 tiny LLMs the detector lifts Dawid–Skene from 85.0 to 93.7.

## 5–7. D_PosSent, D_Product, Bluebird

- **What they are.** Crowdsourcing benchmarks from Zheng et al. 2017 (crowd truth inference
  benchmark). D_PosSent: is a tweet about a company positive. D_Product: are two product
  descriptions the same product. Bluebird: 108 bird images with a yes/no question, every worker
  on every image.
- **What we did.** Dataset survey ([dataset_survey.md](dataset_survey.md)) and the
  missing-ratings test ([MISSING_REAL](../results/MISSING_REAL.md)).
- **What came out (accuracy).** D_PosSent: FUSE 95.6, Dawid–Skene 95.9. D_Product: 92.6 against
  93.8. Bluebird: 88.9 against 88.9. The paper's zero-filling gives 84.0, 87.8 and 86.1.

## 8. VIPER

- **What it is.** An FDA mammography reader study (DIDSR/viperData): 712 digital and 715 film
  cases, 115 cancers each, 43 radiologists. Each read has a recall decision and a suspicion
  score from 0 to 201. The gold label is cancer at 455-day follow-up. 67% of the reads are
  missing. The images are not in the public data.
- **What we did.** Compared methods on dense blocks ([VIPER](../results/VIPER.md)); recall
  decisions against cancer and ranking readers without labels
  ([VIPER_RECALL](../results/VIPER_RECALL.md),
  [VIPER_SKILL_BLOCKS](../results/VIPER_SKILL_BLOCKS.md)); used the suspicion scores in the
  continuous-scores test ([CONTINUOUS](../results/CONTINUOUS.md)).
- **What came out.** All methods tie on dense blocks. Which readers read a case predicts cancer
  (AUC 94), so the full matrix can't be used. Reader ranking is only moderate (Spearman about
  0.5 to 0.8).

## 9–10. Deepfakes and fact-checking

- **What they are.** Groh et al. 2022: 54 videos, half fake, 304 people, a 0–100 slider.
  Allen et al. 2021: 189 news articles, 1,128 laypeople, gold from 3 professional fact-checkers.
- **What we did.** Individuals share too few items for FUSE, so we used demographic groups as
  raters and compared with random groups of the same size
  ([HARD_CROWDS](../results/HARD_CROWDS.md)). We did not ingest Groh's `pilot_treat.csv`, which
  holds participant IP addresses.
- **What came out.** Every method within noise of the plain crowd mean (about 90 AUC).

## 11. SummEval

- **What it is.** 1,600 summaries scored by experts on coherence, consistency, fluency and
  relevance. We used the scores that 6 LLMs gave the same summaries, from the AltTest release
  (GPT-4o, GPT-4o-mini, Gemini Pro and Flash, Llama 3.1, Mistral).
- **What we did.** A first look with all methods
  ([experiments/2026-12/dataset_first_look](../experiments/2026-12/dataset_first_look/)).
- **What came out.** No group detected, all methods within a point (coherence: 77.4 to 78.1).

## 12. LLMJudge

- **What it is.** A public challenge (llm4eval/LLMJudge-benchmark): 33 LLM systems from 7 teams
  judge whether a passage is relevant to a search query, on 4,423 pairs from 25 queries, with
  relevance labels by NIST assessors.
- **What we did.** All methods on the 33 judges and on smaller panels
  ([experiments/2026-12/llmjudge_check](../experiments/2026-12/llmjudge_check/)).
- **What came out.** Dawid–Skene 78.7, detector + Dawid–Skene 79.9, mean z-score 80.4,
  order-free FUSE 80.6.

## 13. Törnberg

- **What it is.** 500 tweets by US senators with labels from MTurk workers and experts
  (cssmodels/llm): Democrat or Republican. The gold label is the senator's real party. Four
  workers labelled almost every tweet; we built two more human columns from the other workers,
  which gives 6 human columns on 493 tweets.
- **What we did.** Scored the tweets with 8 local LLMs and two prompts each, then compared all
  methods on humans only, LLMs only and mixed panels
  ([experiments/2026-12/tornberg_check](../experiments/2026-12/tornberg_check/)); found why the
  detector collapsed ([detector_collapse_check](../experiments/2026-12/detector_collapse_check/)).
- **What came out.** 6 humans + strong LLMs: every method 95.1 to 95.7. 6 humans + tiny LLMs:
  mean z-score 84.1, Dawid–Skene 94.4, order-free FUSE 92.9.

## Simulations

Used throughout: missing ratings ([MISSING_SIM](../results/MISSING_SIM.md)), continuous scores
([CONTINUOUS](../results/CONTINUOUS.md)), the regime map
([REGIME_MAP](../results/REGIME_MAP.md)), order dependence, the detector
([RESIDUAL_BLOCKS](../results/RESIDUAL_BLOCKS.md)) and the December order check
([experiments/2026-12/order_check](../experiments/2026-12/order_check/)).

## Looked at but not used

- **TEMP** (Snow et al. 2008): dropped, majority vote is already at 94%.
- **AltTest panels** other than SummEval (framing, lgbteen and others): only a look at the
  correlations between humans and LLMs. They have no gold label that is independent of the
  raters.
- **ForecastBench**: forecasters, many LLMs and real outcomes. Not downloaded (1.29 GB).
- Other candidates are listed in [dataset_candidates.md](dataset_candidates.md).
