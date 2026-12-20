# Method map: every method on every real panel

`run.py` runs six label-free aggregation methods on every real panel we have, scores them with one
metric, and describes each panel with the statistics of `scripts/dataset_cards.py`. The output feeds
a chart of "distance from the best method" against "conditional error correlation", to ask
(a) which kind of panel favours which method and (b) how far order-free FUSE is from the best method
when it is not the best.

```
python experiments/2026-12/method_map/run.py              # about 6 minutes, Best-of-N block included
python experiments/2026-12/method_map/run.py --skip-bon   # about 2 minutes
```

Outputs: `output.json` (one record per panel), `output.txt` (tables and summaries). The data come
from the repo's loaders and caches (`.cache/`, as `scripts/dataset_cards.py`); nothing is downloaded
by this script except through those loaders, and Groh et al.'s `pilot_treat.csv` is never read.

## Methods

All six are label-free; the gold label is used only to score.

| Method | Definition |
|---|---|
| Majority vote | Share of positive binarised votes among the raters that rated the item. Binary ±1 votes: +1. DICES (No / Unsure / Yes = -1 / 0 / 1): Unsure counts as half a Yes, as in every DICES script. Törnberg human columns (0/1 averages): above 1/2, exactly 1/2 = no vote. LLMJudge: grade ≥ 2. Every continuous or ordinal score column (LLM scores, VIPER suspicion scores, group means, SummEval ratings, verifier scores): above the rater's own median (`dataset_cards.bin_median`). |
| Mean z-score | Mean over the raters that rated the item of the rater's z-score (own mean and sd over its rated items). |
| Dawid-Skene | The repo implementation the published script for that panel used (`ds_variant` in the JSON): three-answer D&S (`fuse.dices.dawid_skene_3class`) on DICES-350; binary D&S (`fuse.dices.dawid_skene`, missing skipped) on DICES-990 blocks, RTE, D_PosSent, D_Product, Bluebird; 5-bin D&S (`fuse.ordinal.dawid_skene_ordinal(V, 5)`) on VIPER, the group panels and every mixed panel (as `run_fuse_order.py`, the Törnberg / LLMJudge / SummEval scripts and `run_hard_crowds.py`); binary D&S on median-binarised columns on Best-of-N (as `run_paper_blocks.py`). |
| Detector + D&S | `fuse.clustering.residual_groups(V, 0.4)`, each group collapsed to the mean of its members' z-scores (`collapse_groups`, made NaN-aware), then the same D&S. With 5-bin or Best-of-N D&S the collapsed matrix goes in as it is (as the December scripts). With binary or three-answer D&S the kept raters stay as they are and a merged group column is split at its median into -1 / +1, so that with nothing merged the method is exactly the plain D&S. |
| Jaffe + D&S | Jaffe et al. (2016) groups, `fuse.clustering.jaffe_groups` on the covariance of the binarised columns (two-valued columns above their minimum, the others above the median; copied from `run_residual_blocks.py`), collapsed and fed to the same D&S as the detector. |
| Order-free FUSE | `FUSE(tci_symmetric=True, tci_search="greedy")` with default settings (logistic predictor). Where ratings are missing, `missing="skip"` (posterior predictor). Best-of-N: batched mode, each question's matrix imputed with 0 and min-max scaled, then stacked (as `run_paper_blocks.py`). |

The detector and Jaffe need a complete matrix (a Spearman matrix or covariance over all items). They
run where at most 2% of cells are missing: the grouping is then computed on a copy with each missing
cell filled by the rater's mean, and the collapse and D&S skip the missing cells. Above 2% they are
recorded as not run, with the reason.

## Metric and gaps

AUC (×100) of each method's item score against the binary gold. For panels defined by random draws,
the mean AUC over the same draws as the published script (DICES mixed: 20 draws of humans, test half;
RTE mixed: 20 shuffles of the labels into slots; Törnberg 3 or 5 humans: 20 draws). For each panel,
best = the highest score among the methods that ran, and gap = best − score. "Best or tied" = gap
below 0.05. Accuracy (probability > 0.5; majority-vote ties count half; none for the mean z-score)
is in the JSON for every panel and in `output.txt` for the panels whose write-ups report accuracy.

The Best-of-N block uses selection accuracy (the share of questions where the top-scored answer is
correct, ties shared) and is summarised separately, never pooled with the AUC panels.

## Panel descriptors

Each record carries the numbers of `dataset_cards.card()` computed on the panel's own matrix, with
the function imported from `scripts/dataset_cards.py` and not changed: number of raters and items,
% missing, rater-quality sd (accuracy for binary panels, AUC otherwise, as in the cards; the AUC sd
is also given as `quality_sd_auc`), and the conditional error correlation: for each rater pair with
at least 20 co-rated items, the residual is the rating minus the rater's mean within the item's gold
class, and the Pearson correlation of the two residuals is pooled over both classes; reported as the
mean over pairs and the share of pairs above 0.2 (5,000 random pairs when there are more, seed 0).
For draw panels these are averaged over the draws. Best-of-N records also carry the question-centred
version from the cards. The summaries split panels at a mean conditional error correlation of 0.2.

## Panels

Definitions copied from the scripts that published the numbers (named in each record's `source`):

- Classic crowds: DICES-350 (all 123 raters, `dices_order_free.py`); DICES-990, the 5 rater blocks
  with their core raters (`dices990_blocks.py --k 5`, gold = LLM label v4), one panel per block;
  RTE, D_PosSent, D_Product with missing ratings, and Bluebird (`run_missing_real.py`); VIPER, the
  4 dense reader × case blocks of the suspicion score (`run_residual_blocks.py`, `run_continuous.py`).
- Group crowds: Deepfakes (12 demographic groups) and fact-checking (10 groups), `run_hard_crowds.py`.
- Mixed humans + LLMs: DICES 10 humans + 8 LLMs, 10 + 6 local LLMs, 5 + 8 LLMs, 10 humans only
  (`run_fuse_order_free.py` section 2); RTE 10 / 5 / 3 humans + 4 tiny LLMs and 10 humans only
  (section 3); the 13 Törnberg panels of `regret_table/regret.py` (`tornberg_check/run.py`);
  SummEval coherence (6 LLM judges) and LLMJudge (33 LLM judges), which have no humans but are
  kept with the mixed panels as in the regret table.
- Best-of-N (separate block): the 10 Weaver settings cached locally, batched mode. HLE and IMO are
  skipped: they are not in the local cache and this run did not download them.

## Caveats

- **Panels chosen after seeing results.** The panel list is the union of what earlier experiments
  ran, and several panels were built because a method was expected to win or lose on them (the
  correlated-block RTE panels, the tiny-LLM Törnberg panels). The summaries are descriptions, not
  tests, and come with no confidence intervals.
- **Törnberg dominates the panel count.** 13 of the 39 AUC panels are Törnberg variants of one set of
  493 tweets, and the DICES-990 blocks, the VIPER blocks and the mixed DICES / RTE panels are also
  several views of one dataset each. Panels are not independent; a per-dataset summary would weight
  them differently.
- **Draw panels share their humans.** For mixed panels the conditional error correlation is
  averaged over draws, and the human slot columns are constructed (different workers per column),
  which keeps human-human error correlation low by design.
- **Order-free FUSE is not order-free where `missing="skip"` meets non-binary ratings.** The skip
  path uses the sequential masked threshold search and ignores `tci_symmetric` / `tci_search`. With
  binary votes (RTE, D_PosSent, D_Product) a vote has one threshold, so there is nothing to search.
  On the DICES-990 blocks (0.1-1% missing, three answers) the result moves with the column order;
  `output.txt` lists the AUC in 4 random orders and the order-free FUSE with missing cells set to 0
  (Unsure) for comparison.
- **Detector + D&S and Jaffe + D&S on binary / three-answer panels** use a median split of merged
  columns (see Methods); the earlier write-ups of the detector and of Jaffe (`results/JAFFE_BASELINE.md`,
  `results/residual_blocks_real.json`) used "D&S → logistic", so their numbers are not directly
  comparable to the ones here.
- **Best-of-N.** The detector there uses the repo's `spearman_matrix`, which ranks ties by row order
  (`run_paper_blocks.py` also reports a tie-aware version); order-free FUSE uses the logistic step,
  while `results/ORDER_FREE_BON.md` reports the batched posterior, so only the D&S and mean z-score
  numbers are compared with published ones (`results/PAPER_BLOCKS.md`).
- **Accuracy is secondary.** Order-free FUSE's logistic step and D&S posteriors are thresholded at
  0.5; there is no shared cut-off as in `results/DICES_ORDER_FREE.md`.

## Comparison with published numbers

`run.py` holds the published numbers it can be compared with (AUC where published, else accuracy,
with the source file) and writes every comparison into `published_comparison` in the JSON, and
the ones that differ by more than 1 point into `output.txt`.

In the run committed here, 171 published numbers were compared; none differs by more than 1 point
(mean absolute difference 0.04; one above 0.5: DICES-990 block 1, majority-vote accuracy 63.5 against
62.7, because ties count half here and the published script calls a tie safe). Numbers that were
never published in this form (Jaffe + D&S everywhere, the detector on the classic crowds and VIPER,
order-free FUSE on VIPER, the group panels and Best-of-N) have nothing to be compared with.

## Stability analysis (`stability.py`)

`stability.py` reads `output.json` and, on the 36 panels where all six methods ran, computes seven
stability criteria (mean gap, worst gap, share of panels within 1 and 2 points, mean of the 4 worst
gaps, and mean and worst with every dataset weighted equally), a leave-one-dataset-out check, a
bootstrap over datasets, the same criteria on accuracy, and the mean and worst gap per method in
regimes defined by panel descriptors. Output: `stability.txt` and `stability.json`. No new runs.

On AUC, order-free FUSE is best on all seven criteria and stays first when any one dataset is left
out (worst gap: 9 of 10). In the bootstrap it has the smallest mean gap in 79% of resamples, but the
difference from Dawid–Skene (0.73 points) has a 95% interval of [−0.18, 2.03]. On accuracy the order
reverses: Dawid–Skene is best on six of seven criteria, because order-free FUSE's 0.5 cut-off is badly
placed on some panels (Törnberg LLMs only: AUC 93.1, accuracy 59.0).

## Label-free threshold (`threshold.py`)

Order-free FUSE ranks well but its 0.5 cut-off is badly placed on some panels (Törnberg LLMs only:
91% of items score above 0.5). `threshold.py` reruns the panels and turns every method's scores into
yes/no decisions with one label-free rule: Dawid–Skene's estimate of the share of "yes" items is taken,
and that share of items with the highest scores is called "yes" (ties split in expectation). The same rule
with majority vote's estimate, and the best possible cut against the gold labels (a ceiling only), are
reported too. Output: `threshold.txt`, `threshold.json`.

On the 36 panels where all six methods ran, with this cut order-free FUSE has the smallest accuracy gap
(mean 0.62, worst 5.4, 92% of panels within 2 points), as on AUC. Against Dawid–Skene at 0.5, it is
0.73 points more accurate on average, 95% bootstrap over datasets [0.20, 1.54], better on 27 of 36 panels.
The rule fails where Dawid–Skene misestimates the share of "yes" items: on VIPER and LLMJudge the
positives are a minority, the estimate is too high, and the cut lowers FUSE's accuracy (VIPER SFM, 15
readers: 84.9 to 67.7). The rule was chosen after looking at one panel (Törnberg) but not tuned on any.
