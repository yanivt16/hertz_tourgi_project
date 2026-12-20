<!-- Draft for the Google Doc "FUSE on Human Annotators: Progress Update" (new format: newest update on top).
     Copied into the Google Doc on 20 December 2026 (shortened), as the update "13 December 2026 (added on 20 December)"
     and the Experiments section "DICES with order-free FUSE (13 December)". Do not regenerate the mirror from this file.
     Numbers: results/DICES_ORDER_FREE.md and results/dices_order_free.json (script: scripts/dices_order_free.py). -->

## 13 December 2026: FUSE must not depend on the order of the raters; DICES-350 rerun with the order-invariant FUSE

**What is new.** Ohad found that paper FUSE gives different results when the rater columns are reordered. Two parts of the method cause it:
- Equation (4) sums only over triplets j1 < j2 < j3.
- The coordinate-descent threshold search visits the raters in column order.

He wrote an order-invariant version, `FUSE(tci_symmetric=True, tci_search="greedy")`. Decision: from now on **FUSE means only the order-invariant version**. A method whose answer depends on how the raters happen to be listed is not acceptable. Paper FUSE is reported once below, only to show how much it moves; that is the reason it is dropped. A new test checks that the order-invariant FUSE gives the same scores in 30 random column orders on DICES-like ratings (−1 / 0 / 1) with an exact duplicate column. On those data the order-invariant FUSE moves by at most 8e-16, against 0.84 for paper FUSE. On 12 real DICES panels × 10 orders it moves by at most 1e-14.

**Result in one sentence.** None of our DICES conclusions change. With the order-invariant FUSE:
- at a shared cut-off, FUSE ties Dawid–Skene;
- at its own rule, FUSE trails Dawid–Skene;
- a minority block of raters who share errors gives FUSE no gain.

**How much paper FUSE moved** (20 random column orders per panel, same conversations; spread = largest minus smallest result):
- All 123 raters: AUC 78.96–79.40. Accuracy at the shared cut-off 68.0–69.1 (2.8 points on the test half), at its own rule 64.3–65.4.
- One small panel of about 5 / 10 / 20 raters, mean spread over panels:
  - AUC: 1.0 / 0.7 / 0.6 points
  - Shared cut-off accuracy: 1.2 / 1.2 / 1.3 points (largest 4.6)
  - Own rule: 2.3 / 2.5 / 2.1 points (largest 14.6)
- The 13 demographic panels: shared cut-off 0.6–1.7 points, own rule 1.1–4.9.
- The race × education group view adopted in tuning: shared cut-off 1.7, own rule 3.4.

Within one panel this order noise is about 10 times the FUSE − Dawid–Skene gaps we had reported at a shared cut-off (0.0–0.1). The sign of that gap flipped with the order in 26–38% of small panels. Our conclusions used averages over many panels, which moved little: at a shared cut-off at most −0.13 to +0.18 across orders. Single-panel numbers did carry this noise: all 123 raters, one demographic group, and the tuned group view.

**The comparisons with the order-invariant FUSE** (FUSE minus Dawid–Skene, accuracy points, 95% paired bootstrap over conversations; same dev/test split, seed 350):

| Experiment | Shared cut-off | Own rule |
|---|---|---|
| Random panels, about 5 / 10 / 20 raters (100 reshuffles) | +0.01 [−0.06, +0.09] / +0.04 [−0.07, +0.14] / +0.10 [−0.05, +0.26] | −1.3 / −2.1 / −2.8, every interval below 0 |
| 13 demographic panels, pooled | −0.13 [−0.51, +0.26]; no group's interval excludes 0 | −3.0 [−5.3, −0.8]; Dawid–Skene ahead in all 13 |
| Random rater groups as verifiers, test half (vs Dawid–Skene on 5-bin group shares) | −0.35 [−0.77, +0.01] / −0.20 [−0.70, +0.26] / −0.08 [−0.56, +0.37] | about 0 (both under-call alike) |
| Grouped views, test half (race × education / race × gender / race) | −0.6 [−2.8, +1.1] / 0.0 [−1.7, +1.7] / −0.6 [−3.4, +1.7] | −2.3 / 0.0 / −1.1, every interval includes 0 |
| Minority shared-error block, part due to the block (45 settings) | −0.06 on average (range −0.36 to +0.25); 1 of 45 intervals excludes 0, downward | FUSE − Dawid–Skene −0.9 to −5.8 |
| Without the 92 contested conversations (258 left): all raters; panels of about 5 / 10 / 20 | 0.0 [−1.6, +1.6]; −0.09 / −0.09 / −0.09 | −12.4; −2.7 / −4.7 / −6.8 |

AUC differences (FUSE minus Dawid–Skene) lie between −0.7 and +0.9 points in every experiment and setting.

### Experiments tab

**Data.** DICES-350: 350 conversations, 123 human raters (Yes / Unsure / No), expert safety label, 50% unsafe. The fixed dev/test split (seed 350, stratified; 174 / 176) is unchanged. Human raters only; no LLM raters.

**What we did.**
1. Brought in the order-invariant FUSE from Ohad's branch: only src/fuse/tci.py, src/fuse/ensemble.py and its test. Main had not changed these files. Added a test of exact order invariance on discrete ratings with a duplicate column.
2. Refitted paper FUSE in 20 random column orders on:
   - all 123 raters;
   - 480 / 240 / 120 random panels of about 5 / 10 / 20 raters;
   - the 13 demographic panels;
   - the race × education group view.

   For each, the spread of AUC and of accuracy at a shared cut-off and at FUSE's own rule.
3. Reran every DICES comparison with the order-invariant FUSE as the only FUSE: small panels, demographic panels (with size-matched random controls), random groups as verifiers, grouped views, the minority-block panels, and the clean subset. All under the same rules as before: shared cut-off and own rule, three-answer Dawid–Skene (or 5-bin Dawid–Skene for group shares), paired bootstrap intervals.

**Result.** Paper FUSE moves by about 1 point of accuracy per panel when only the order of the columns changes. The order-invariant FUSE does not move at all, and it leaves every DICES conclusion as it was:
- tie with Dawid–Skene at a shared cut-off;
- behind Dawid–Skene at its own rule, because it under-calls;
- no gain from a minority block of raters who share errors.

Results: results/DICES_ORDER_FREE.md.

**What went wrong.**
- All our earlier DICES runs used one fixed column order (rater ids sorted). Single-panel numbers from them carry about ±1 point of order noise, which is larger than the FUSE − Dawid–Skene gaps we reported. The panel averages behind our conclusions were not affected.
- The clean-subset commit (fea92d9) missed PR #14 and only now reaches main, with this PR.
- The order-invariant search is slower: about 15 s instead of 1.4 s on all 123 raters. Small panels are unaffected.

### Question for you

- With the order-invariant FUSE now the only FUSE, should earlier single-panel results be restated with it, or only flagged as order-dependent? Examples: the race × gender result in the first DICES experiment, and the tuned FUSE on the test half.
