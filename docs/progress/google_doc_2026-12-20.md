<!-- Snapshot of the Google Doc "FUSE on Human Annotators: Progress Update", all tabs, taken 20 December 2026
     after adding the 20 and 13 December updates and five Experiments sections. Generated with
     scripts/gdoc_to_md.py from read_doc. Heading links in the Google Doc are not kept here. -->

<!-- tab: Updates (t.m8sm7vuokfpf) -->

# Running updates

Yaniv & Ohad · MLDS M.Sc. project · Mentor: Dr. Regev Cohen

Newest update first. The other tabs: Detector (how it works and how it compares with Jaffe et al. 2016), Experiments (everything we ran, one short section each), Older updates (30 and 24 November), and the 24 November report in its old format, kept for your comments. Code and results: github.com/yanivt16/hertz_tourgi_project.

## 20 December 2026

### In short

- **Same methods, every panel.** We ran the six label-free methods (majority vote, mean z-score, Dawid–Skene, detector + Dawid–Skene, Jaffe + Dawid–Skene, order-free FUSE) on every real panel we have. On the 36 panels where all six could run, order-free FUSE is the closest to the best method: 0.8 AUC points behind it on average, and never more than 5.1.
- **This tests the idea from 9 December.** There we guessed, from six panels picked after seeing the results, that FUSE and the detector lose the least in the worst case (What we think this means). On all 36 panels it holds for FUSE. It does not hold for the detector: its worst gap is 31 points.
- **Least risky, but not significantly.** FUSE stays first when any one dataset is left out. Its lead over Dawid–Skene (0.7 points) has a 95% interval of −0.2 to 2.0, so it is not significant.
- **Ranking against deciding.** With a 0.5 cut-off, FUSE is worse than Dawid–Skene on accuracy: it ranks well but puts the line in the wrong place. With a cut-off chosen without labels, it is the most accurate too, and here the lead over Dawid–Skene is significant (0.7 points, 0.2 to 1.5).
- **Also new.** One "ID card" per dataset with the same statistics, and the DICES rerun with order-free FUSE from 13 December (the update below).

### Same methods, every panel

Until now every experiment compared a different set of methods. This time every method ran on every panel, with the panels and draws of the original experiments. 171 numbers we had reported before came out the same (largest difference 0.8 points). Details: Method map: six methods on every real panel.

For each panel we look at how far each method is below the best method on that panel, in AUC points. 0 means it was the best. On the 36 panels where all six ran (10 datasets):

- **Order-free FUSE:** 0.8 behind on average, 5.1 at worst, best or tied on 14 panels.
- **Dawid–Skene:** 1.4 on average, 8.7 at worst, best or tied on 8.
- **Jaffe + Dawid–Skene:** 1.5 on average, 10.1 at worst, best or tied on 9.
- **Detector + Dawid–Skene:** 1.8 on average, 31 at worst, best or tied on 9.
- **Mean z-score:** 2.6 on average, 16.4 at worst, best or tied on 5.
- **Majority vote:** 2.8 on average, 14.3 at worst, best or tied on 2.

FUSE is rarely far behind, but it is also not usually first: in 22 of the 36 panels another method is better. The detector's worst case is Törnberg with 3 humans and tiny LLMs, the collapse we described on 10 December.

The paper's Best-of-N settings are scored by selection accuracy, so we kept them apart. There, order-free FUSE is best on all five 70B settings and majority vote on all five 8B settings. The three Dawid–Skene methods are 6 to 46 points behind the best.

### Is FUSE the least risky?

The criterion: a method is safe if its distance from the best method is small both on average and in the worst case, without knowing in advance what kind of panel you have. (This is called minimax regret.) We checked it in four ways. Details: Which method is least risky.

1. **Seven ways to measure the distance** (mean, worst, share of panels within 1 and 2 points, mean of the 4 worst, and mean and worst with every dataset weighted equally). FUSE is best on all seven. For example, it is within 2 points of the best on 92% of panels, against 81% for Dawid–Skene.
1. **Leaving out one dataset at a time.** FUSE has the smallest mean distance in 10 of 10 cases, and the smallest worst distance in 9 of 10. Without Törnberg, the detector has the smaller worst distance.
1. **Resampling the 10 datasets** (10,000 times). FUSE has the smallest mean distance in 79% of resamples. But its lead over Dawid–Skene, 0.7 points, has a 95% interval of −0.2 to 2.0. So we can say FUSE is the safest choice for ranking among these six, but not that it is significantly safer than Dawid–Skene.
1. **Accuracy instead of AUC,** with each method's 0.5 cut-off. Here the order flips: Dawid–Skene is best on six of the seven measures, and FUSE is 3.0 points behind on average and 25 at worst. The next section explains why.

### Ranking against deciding

AUC asks whether the method gives the "yes" items higher scores than the "no" items. Accuracy also depends on where you put the line between them. A method can order the items perfectly and still be wrong on half of them, if all its scores are above 0.5.

This is what happens to FUSE on Törnberg with only the 16 LLM columns. Its AUC is 93.1, almost the same as Dawid–Skene (93.6). But 91% of the tweets get a score above 0.5, so with a 0.5 line FUSE calls almost everything "Democrat", and its accuracy is 59.0.

The fix has to work without labels. Our rule: Dawid–Skene estimates what share of the items are "yes", and we call that share of items with the highest scores "yes". On this panel the accuracy goes from 59.0 to 83.7. The best possible line, chosen with the labels, would give 85.0. We report that only as a ceiling.

We then ran the same rule on all 36 panels and all six methods, without tuning it to any panel. Details: A label-free threshold.

- With this rule FUSE is again the closest to the best method: 0.6 accuracy points on average, 5.4 at worst, within 2 points on 92% of panels. Dawid–Skene: 1.4, 8.8 and 72%.
- Compared with Dawid–Skene as it is used today (0.5 line), FUSE with the rule is 0.7 points more accurate on average, 95% interval 0.2 to 1.5. It is better on 27 of 36 panels. Unlike on AUC, this interval does not include zero.
- The rule fails when Dawid–Skene gets the share of "yes" wrong. On VIPER and LLMJudge the positives are a minority and the estimate is too high. On VIPER film mammograms with 15 readers, 22% of the cases are cancers, Dawid–Skene estimates 39%, and FUSE's accuracy drops from 84.9 to 67.7. The rule lowers FUSE's accuracy by more than a point on 7 of the 36 panels.

Is this overfitting? The rule uses no labels, and it is the same rule for every method and every panel. But we chose it after looking at one panel (Törnberg), so a dataset we have not touched is the clean test.

### Which method when

We split the 36 panels by things you can see without labels and asked which method is safest in each group:

- **Humans and LLMs in the same panel** (19 panels): FUSE, 0.9 behind on average and 5.1 at worst, against 2.0 and 8.7 for Dawid–Skene.
- **More than 10 raters** (26 panels): FUSE, 0.6 and 4.3.
- **10 raters or fewer** (10 panels): the mean z-score, 0.5 and 1.5. FUSE is 1.3 and 5.1.
- **Humans only, or groups** (13 panels): FUSE (0.7 on average) and Dawid–Skene or Jaffe (0.9 and 0.8) are close. Dawid–Skene and Jaffe have the smaller worst case (2.1 against 4.3).

Two other descriptors need the gold labels: how correlated the raters' errors are, and how different their quality is. When the quality differs a lot and the errors are independent (9 panels), Dawid–Skene is clearly best (0.2 on average), and majority vote and the mean z-score are 7 to 8 points behind. This explains results, but it can't be used to pick a method on a new panel. For that we would need a label-free measure of error correlation, such as the detector's.

These groups are small (4 to 26 panels), they overlap, and we chose them after seeing the results.

### One card per dataset

To compare the datasets, we computed the same statistics for every real dataset we used: items, raters, missing ratings, share of positives, rater quality and its spread, agreement between raters, and how correlated their errors are once the true label is fixed. In the main view of each dataset, the error correlation goes from 0.09 (D_PosSent) to 0.53 (LLMJudge), and the spread of rater quality from about 3 points (the Best-of-N 8B settings) to 26 (D_Product). The splits in the previous section use these numbers. Details: Dataset ID cards.

### What this changes

On 9 December we suggested the question "which aggregation method is safe when there are no labels?" We now have a first measured answer. Among these six methods, order-free FUSE is the least risky for ranking, and with a label-free line also for yes/no decisions. On ranking the edge is not significant; on decisions it is.

The detector is not safe in the worst case. We would keep it as a diagnostic, a sign that a panel has raters who share errors, not as an aggregation method.

### Next steps

1. Fix the criterion and the line rule now, and test them on a dataset we have not used.
1. Add confidence intervals over items, not only over datasets.
1. Make the line part of the method, and find a better estimate of the share of "yes" when positives are rare (VIPER, LLMJudge).

### Questions for you

1. Is "the least risky method" a claim you would accept as the main result, given that on ranking the edge over Dawid–Skene is not significant?
1. Is it fair to make the line part of FUSE, with the share of "yes" taken from Dawid–Skene? Then FUSE decides the order and Dawid–Skene decides how many.
1. Which dataset should be the untouched test? ForecastBench is still our first candidate.

## 13 December 2026 (added on 20 December)

### In short

- **Only the order-free FUSE from now on.** A method whose answer depends on how the raters happen to be listed is not acceptable, so "FUSE" now means only the order-free version (see Order-free FUSE).
- **DICES again.** We reran every DICES comparison with it. None of the conclusions change.
- **How much the old version moved.** On a single DICES panel, reordering the columns moved the paper's FUSE by about a point of accuracy. That is more than the gaps to Dawid–Skene we had reported for single panels. Our conclusions used averages over many panels, which hardly moved.

### What we found

The order-free FUSE gives the same scores in any column order (it moved by at most 1e-14 over 12 real DICES panels and 10 orders). The paper's FUSE, refitted in 20 random orders, moved by:

- All 123 raters: AUC 79.0 to 79.4; accuracy at a shared cut-off 68.0 to 69.1.
- Small panels of about 5, 10 or 20 raters: 0.6 to 1.0 points of AUC and about 1.2 points of accuracy on average, up to 4.6 points. With FUSE's own cut-off, up to 14.6 points.

In 26 to 38% of the small panels, the sign of "FUSE minus Dawid–Skene" flipped with the order. Across many panels the average moved by at most 0.2 points, so the conclusions hold.

With the order-free FUSE (FUSE minus Dawid–Skene, accuracy points, 95% intervals):

- Random panels of about 5, 10 and 20 raters, at a shared cut-off: +0.0, +0.0 and +0.1, every interval includes zero. A tie.
- At FUSE's own cut-off: −1.3, −2.1 and −2.8, every interval below zero. FUSE calls too few items unsafe.
- The 13 demographic panels: −0.1 at a shared cut-off (−0.5 to +0.3). Dawid–Skene is ahead at FUSE's own cut-off in all 13.
- A minority group of raters who share errors gives FUSE no gain: −0.06 on average over 45 settings.

AUC differences between FUSE and Dawid–Skene stay between −0.7 and +0.9 points everywhere. Details: DICES with order-free FUSE (13 December).

### Question for you

1. Should earlier single-panel DICES results be redone with the order-free FUSE, or only marked as order-dependent? For example, the race × gender result in the first DICES experiment, and the tuned FUSE on the test half.

## 9 December 2026

### In short

- **The column order.** We checked again, and it isn't a bug in our code. Equation 4, as printed in the paper, gives a different number when the columns are reordered. We'd like your help to find out what the authors' code does.
- **Data we didn't build.** We ran everything on three public datasets. On none of them do FUSE or the detector clearly beat the simple methods.
- **What we see instead.** Each simple method breaks somewhere. Dawid–Skene breaks when weak raters make the same mistakes. A plain average breaks when weak raters are just noise. FUSE and the detector hold up in both cases, but they're never the best.
- **The thesis.** We suggest a more modest question (at the end), and we'd like to agree on it with you.

### Every experiment in one table

One row per experiment, in the order we ran them. The Experiments tab has the details, with the same four fields for each one. The numbers are AUC or accuracy, in percent.

| **Experiment** | **Data** | **Result** | **What went wrong** |
|---|---|---|---|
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

### The column order

You said the order of the raters shouldn't change the result. We agree it shouldn't, so we went back and checked our code piece by piece.

Equation 4 sums over j1 < j2 < j3. So each rater is only checked against pairs of raters that come before it in the column order, and raters 1 and 2 are never checked at all. When the raters really are independent, every term is zero and the order doesn't matter. When they aren't, the order decides which terms are in the sum, so a new order gives a new number.

What we checked:

1. We wrote equation 4 a second time, in the most direct way, separately from our FUSE code. The two agree to 10 decimal places.
1. We kept the thresholds fixed and only shuffled the columns. With a group of raters that share errors, the paper's statistic moved between 0.02 and 0.22. When every rater is checked against all pairs, it's one number in every order.
1. Everything FUSE does after choosing the thresholds gives exactly the same result in any order.
1. On a small panel we tried every possible combination of thresholds, so the search can't be the cause. Twelve column orders still gave 7 different best answers.

Does it change the final result? With independent raters, no: the AUC was the same in all 30 orders. With 5 independent raters and 4 that share errors, the AUC went from 76 to 99 depending on the order. Our order-free version gives 83 in every order. So it's stable, but it isn't the best order.

What we can't check is the authors' code. The paper only says “coordinate descent”, and footnote 2 mentions gradient descent with a sigmoid. Maybe the code uses all triples and not only j1 < j2 < j3. **Could you ask the first author how the code computes equation 4, and whether they ever shuffled the columns?**

The numbers are in the Experiments tab.

### Three public datasets

Until now, every panel where FUSE won was one we put together ourselves: we chose which LLMs to add. So we looked for public data with many raters and a gold label that doesn't come from the raters. We found no dataset that has crowd workers, LLMs from several families and an independent gold label together, so we used three that have part of this.

- **SummEval.** How good is a summary? Rated by 6 large LLMs (GPT-4o, Gemini, Llama, Mistral). The gold label comes from experts.
- **LLMJudge.** Is a passage relevant to a search query? 33 LLM judges submitted by 7 teams, on 4,423 items. The gold label comes from NIST assessors. Several teams submitted a few versions of the same system, so groups of similar raters come naturally.
- **Törnberg.** Was a tweet written by a Democrat or a Republican senator? 493 tweets, with 6 human columns from MTurk. The gold label is the senator's real party. We added 8 local LLMs with two prompts each: 4 strong ones (7B to 12B) and 4 tiny ones (0.5B to 1.7B).

The numbers are AUC: 50 is guessing, 100 is perfect.

| **Panel** | **Weak raters** | **Mean z-score** | **Dawid–Skene** | **Detector + Dawid–Skene** | **Order-free FUSE** |
|---|---|---|---|---|---|
| LLMJudge, 33 LLM judges | Share errors | 80.4 | 78.7 | 79.9 | 80.6 |
| Törnberg, 6 humans + tiny LLMs | Noise | 84.1 | 94.4 | 94.5 | 92.9 |
| Törnberg, 6 humans + strong LLMs | None | 95.1 | 95.7 | 95.5 | 95.4 |
| SummEval, 6 large LLMs | Almost none | 78.1 | 77.4 | 77.4 | 78.0 |

**When raters share errors, Dawid–Skene is the one that breaks.** On LLMJudge it's the lowest (78.7). The detector finds the groups without labels (all six submissions of one team end up in one group) and brings Dawid–Skene up to 79.9. FUSE gets 80.6. But a plain average already gets 80.4, and the gap between FUSE and the plain average is inside the noise.

**When weak raters are noise, the plain average is the one that breaks.** On Törnberg the tiny models are at coin-flip level or worse, and they don't agree with each other. The plain average gives them the same weight as everyone else and drops to 84.1, well below the humans alone (93.0). Dawid–Skene works out that they're useless and ignores them (94.4). FUSE is in between (92.9).

**When almost all the raters are good, the method doesn't matter.** Every method lands within about a point of the others. Adding good LLMs to the humans does help: from 93 to about 95.5 on Törnberg.

### Where our methods failed

With only 3 humans next to the tiny models, the detector followed by Dawid–Skene collapsed to 58, while Dawid–Skene alone got 88. Added on 10 December: we found the reason. When the good raters are a minority next to many weak ones, the detector takes their agreement for a shared mistake and merges them into one rater. The details are in the Experiments tab. On the 27 settings in the Detector tab it had never cost more than a point.

In two of the three mixed Törnberg panels, the detector merged all the humans into one group. The humans do share mistakes there, because some tweets mislead everyone. Merging them cost up to 0.7 points.

### What we think this means

Without labels you don't know which case you're in: shared errors, noise, or neither. Each simple method is fine in one case and breaks in the other. FUSE and the detector are never the best, but so far they lose the least in the worst case.

We took six panels (LLMJudge, three from Törnberg, one from RTE, one from DICES) and looked at how far each method is from the best method on that panel. The worst gap was 10.4 points for the plain average, 8.8 for Dawid–Skene, 5.1 for order-free FUSE, and 0.7 for the detector followed by Dawid–Skene. But the detector did badly on two small panels that aren't in this list (DICES with 5 humans, Törnberg with 3), and we picked the six after seeing the results. So this is a hypothesis to test, not a result.

### What we suggest

We'd stop looking for a panel where FUSE wins. After three outside datasets, we don't think the evidence supports “FUSE or the detector is better than simple aggregation”.

The question the evidence does support: **when a panel mixes humans and LLMs and there are no labels, which aggregation method is safe to use?** The thesis would have three parts:

1. The order problem in equation 4, and the order-free version.
1. A map, on real data, of when each method breaks: shared errors against noise.
1. The detector as a check you can run without labels. It says whether a panel has groups that share errors, and repairs Dawid–Skene when it does. It still needs fixing for small panels.

### Questions for you

1. Can you find out how the authors' code computes equation 4?
1. Is “which method is safe” enough for the thesis, or do you expect a method that wins?
1. Should we test one more dataset before writing the proposal? ForecastBench has forecasters, many LLMs and real outcomes, but we haven't looked at it closely.

---

<!-- tab: Detector (t.50n4sg5z2tv5) -->

# The detector

How it works, how it compares with Jaffe et al. 2016, and what it doesn't do yet. Code: residual_groups in src/fuse/clustering.py.

## The problem

Some raters agree because they are good. Others agree because they make the same mistakes, like two prompts of the same LLM, or two LLMs trained on similar data. Dawid–Skene assumes the second case doesn't happen. When it does, it counts the same mistake several times and takes it as signal.

On RTE, Dawid–Skene gets 92.1 AUC with 5 humans. Add 4 tiny LLMs that share mistakes, and it drops to 84.8.

## The idea

If raters make independent mistakes, the correlation between two raters is the product of how strongly each one follows the true label: corr(i, j) ≈ u_i × u_j. So all the correlations together follow one pattern, with one number per rater (a rank-one matrix).

A pair that shares mistakes breaks this pattern: the two raters correlate more than u_i × u_j. So we fit the pattern and look at what's left.

## Step by step

1. Compute the rank correlation (Spearman) between every pair of raters. This works for yes/no votes and for scores.
1. Find u, one number per rater, so that u_i × u_j is as close as possible to the correlations. We ignore the 30% of pairs that fit worst (least trimmed squares) and try several starting points. Without the trimming, a big enough group of copycats pulls the fit toward itself.
1. For each pair, compute what's left after the fit, as a partial correlation: (C_ij − u_i u_j) / √((1 − u_i²)(1 − u_j²)). This is how much the two raters agree beyond what the true label explains.
1. Cluster the raters on this leftover (average linkage) and cut at 0.4. Raters whose leftover with each other is above 0.4 form a group.
1. Replace each group with one rater: the mean of its members' z-scores. Raters outside any group stay as they are.
1. Run any aggregation method on the smaller panel.

When there is no group, no pair passes the threshold and the panel stays as it is. On RTE with 5 humans and 4 tiny Qwen columns (two models, two prompts each), it finds exactly the four Qwen columns and nothing else, without being told which columns are LLMs. Dawid–Skene followed by the logistic step goes from 85.0 to 93.7.

## Compared with Jaffe et al. 2016

Jaffe, Fetaya, Nadler, Jiang and Kluger (AISTATS 2016) use the same model: raters fall into groups, and each group depends on the label only through its own hidden variable. They find the groups without labels and then combine the raters in two stages. We implemented their algorithm from the paper (their code wasn't used). On their own synthetic setup it finds the planted group of size 2, 4 and 6 in all 3 seeds and of size 8 in 2 of 3, in line with what they report.

The model is the same. The search is different:

|  | **Jaffe et al. 2016** | **Ours** |
|---|---|---|
| Input | Yes/no predictions | Rank correlations, so scores or votes |
| How pairs are scored | 2×2 minors of the covariance matrix | Leftover after a trimmed rank-one fit |
| How groups are formed | Spectral clustering | Average linkage, cut at 0.4 |
| Number of groups | Chosen by best fit, at least 2 | Not set in advance, can be zero |
| When there is no group | Still merges something | Merges nothing |

Results, with the same step after each detector (collapse, then Dawid–Skene and the logistic step), AUC:

| **Setting** | **No merging** | **Ours** | **Jaffe et al. 2016** |
|---|---|---|---|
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

## Other related work

Traganitis and Giannakis (Asilomar 2022) do the same for crowdsourcing: multiclass, robust PCA, and the number of groups is given. We haven't tested it yet. In weak supervision, Bach et al. (ICML 2017) and Varma et al. (ICML 2019) learn which labeling functions depend on each other. CARE (Zhao et al., arXiv 2026) handles LLM judges with shared confounders through a factor model, without forming groups.

## Limits and open questions

- The threshold (0.4) and the trim share (30%) are hand-picked. At 0.3 it catches weaker groups but can merge the only two experts in a panel of near-random raters. We need a way to choose it without labels.
- No confidence intervals yet: 6 seeds in simulation, 10 shuffles on RTE.
- Some cases can't be solved without labels. When only two raters are good, their agreement looks exactly like a shared mistake.
- We haven't compared it with merging raters by known model family.
- On Törnberg with 3 humans and 8 tiny LLM columns, the detector followed by Dawid–Skene collapsed to 58 AUC (Dawid–Skene alone: 88). The reason: the humans were a minority next to 8 weak columns, so the detector took their agreement for a shared mistake and merged them. See the last section of the Experiments tab.
- It can merge the humans. On Törnberg the humans share mistakes, and in mixed panels the detector put all of them in one group. This cost up to 0.7 points.

---

<!-- tab: Experiments (t.63cjtwjasjp1) -->

# Experiments

One short section per experiment, in the order we ran them. Each one starts with the same four lines: the data, what we did, the result, and what went wrong. AUC and accuracy are in percent. Full tables, scripts and notes are in the repo (results/ and docs/).

## The datasets

Thirteen real datasets, in the order we first used them. We also ran simulations. On DICES and RTE we added LLM raters ourselves. The last three are outside data that we used as it is, except that the LLMs on Törnberg are ours.

| **Dataset** | **What it is** | **Raters** | **Gold label** |
|---|---|---|---|
| The paper's Best-of-N data | LLM answers to benchmark questions, in 12 settings | 7–32 automatic verifiers | Whether the answer is correct |
| DICES-350 | 350 chatbot conversations: safe or unsafe? | 123 crowd raters | Experts |
| DICES-990 | 990 chatbot conversations, with 58% of the ratings missing | 172 crowd raters | A label we built with an LLM |
| RTE | 800 sentence pairs: does one follow from the other? | 164 crowd workers, 10 per pair | Comes with the benchmark |
| D_PosSent | 1,000 tweets about companies: is the sentiment positive? | 85 crowd workers, 20 per tweet | Comes with the benchmark |
| D_Product | 8,315 pairs of products: are they the same product? | 176 crowd workers, 3 per pair | Comes with the benchmark |
| Bluebird | 108 bird images with a yes/no question | 39 crowd workers, all on every image | Comes with the benchmark |
| VIPER | About 715 mammography cases per imaging type | 43 radiologists | Cancer at follow-up |
| Deepfakes (Groh et al. 2022) | 54 videos: real or fake? | 304 people | Known by construction |
| Fact-checking (Allen et al. 2021) | 189 news articles: true or not? | 1,128 laypeople | 3 professional fact-checkers |
| SummEval | 1,600 summaries: how good is the summary? | 6 LLMs | Experts |
| LLMJudge | 4,423 pairs of a search query and a passage: relevant or not? | 33 LLM systems from 7 teams | NIST assessors |
| Törnberg | 493 tweets by US senators: Democrat or Republican? | 6 human columns, plus 8 local LLMs that we added | The senator's real party |

## Reproducing the paper

**Data.** The Best-of-N data released with the paper: 12 settings, each with a few hundred questions, 50–100 candidate answers per question, and 7–32 automatic verifiers that score each answer. The gold label is whether the answer is correct.

**What we did.** Wrote FUSE from the paper, since the authors released no code, and compared our numbers with theirs.

**Result.** Within 1.5 points on the 70B settings. GPQA-Diamond-70B matches exactly (64.4).

**What went wrong.** MATH500-8B doesn't reproduce (66.0 against 83.9), and part of that gap is the column order. The paper doesn't say which mode produced each table, so no single configuration of ours matches everywhere.

The authors didn't release code, so we wrote FUSE from the paper and ran it on their released Best-of-N data. Pass@1, Pass@k and the best single verifier match the paper, so the data and the evaluation are right. On the 70B settings we're within 1.5 points of their FUSE numbers, and GPQA-Diamond-70B matches exactly (64.4).

MATH500-8B doesn't reproduce: our best is 66.0, the paper has 83.9. There, 9 of the 16 reward models are close to random but correlated with each other, and the fit locks onto them. Part of the gap is the column order: over 30 random orders, the paper's version scores anywhere from 52 to 80. None reaches 83.9.

## DICES: one crowd, many raters

**Data.** DICES-350: 350 chatbot conversations, each rated safe or unsafe by 123 crowd raters, with one expert label per conversation. DICES-990: 990 conversations, 172 raters, 58% of the ratings missing, no expert label.

**What we did.** Used every rater as a column and compared FUSE with majority vote and Dawid–Skene.

**Result.** FUSE gives the same as majority vote (65.1%). On dense blocks of DICES-990 it beats majority vote by 5 points and ties Dawid–Skene.

**What went wrong.** The crowd caps every method at about 72%. For DICES-990 we had to build the gold label with an LLM, and it agrees with the experts only 70% of the time. And “same as majority vote” came partly from the paper's last step, which averages over triples of raters. A different last step gives 68.0.

DICES (Google, 2023) has safety ratings of chatbot conversations by 123 raters, with expert labels on 350 conversations. Per rater, FUSE gives exactly the same result as majority vote (65.1%). With 123 similar raters there's little to weight.

The crowd also sets a ceiling. Raters call 23–33% of the conversations unsafe, the experts 50%. 31 unsafe conversations are missed by every method, including the ones that use labels.

The larger DICES-990 has no expert label, so we built one with an LLM and a written policy (70% agreement with the experts on held-out DICES-350). It's 58% missing. FUSE, filling missing ratings with zeros as in the paper, ends level with majority vote and 6 points behind Dawid–Skene. On dense blocks of the same data, FUSE beats majority vote by 5 points and ties Dawid–Skene.

## Missing ratings

**Data.** Four crowdsourcing benchmarks (RTE, D_PosSent, D_Product, Bluebird: 108 to 8,315 items, up to 98% of the ratings missing) and the two DICES sets.

**What we did.** Changed FUSE to use only the ratings that exist, instead of filling the holes with zero as the paper does.

**Result.** FUSE now ties Dawid–Skene (RTE: 92.0 against 93.0) but doesn't beat it.

**What went wrong.** Filling with zero counts a missing rating as a vote, and it cost 23 points on RTE (69.1). Our fix needs at least 20 shared items for every pair of raters. With 3–5 labels per item it drops to 55–59%.

Filling a missing rating with zero counts it as a vote. We changed FUSE to use only observed ratings, both when estimating rater quality and when labelling an item. Accuracy:

| **Dataset** | **Majority vote** | **Dawid–Skene** | **FUSE, missing = 0 (paper)** | **FUSE, observed only** |
|---|---|---|---|---|
| RTE | 90.1 | 93.0 | 69.1 | 92.0 |
| D_PosSent | 93.3 | 95.9 | 84.0 | 95.6 |
| D_Product | 89.7 | 93.8 | 87.8 | 92.6 |
| Bluebird | 75.9 | 88.9 | 86.1 | 88.9 |
| DICES-350 (expert label) | 65.4 | 68.6 | 65.1 | 68.0 |
| DICES-990 (LLM label) | 71.8 | 77.5 | 70.9 | 77.7 |

This closes the gap: FUSE now ties Dawid–Skene but doesn't beat it. It needs at least 20 shared items for each pair of raters. With 3–5 labels per item that fails, and FUSE drops to 55–59%.

## Continuous scores

**Data.** Simulated raters that give scores (1,000 items, 10 raters). Real scores: radiologists' suspicion scores from VIPER, and group averages on DICES.

**What we did.** Compared FUSE with Dawid–Skene on scores cut into 5 bins, and with a plain mean of z-scores.

**Result.** With independent raters, Dawid–Skene is as good or better. With three weak raters that share errors, FUSE holds (93.4) and Dawid–Skene falls to chance (48.7), but the plain mean does as well (94.1).

**What went wrong.** We expected scores to be where FUSE wins, and they aren't. Our first comparison also used a weaker Dawid–Skene, with one cut at the median. The fair one uses 5 bins.

FUSE was built for scores, so we checked whether scores are where it wins. With independent raters, Dawid–Skene on binned scores is as good or better. When we add three correlated weak raters, Dawid–Skene falls to chance (48.7) and FUSE stays at 93.4, but a plain mean of z-scores does as well (94.1). On real scores no method is reliably better.

## Radiology: VIPER

**Data.** An FDA mammography study: about 715 cases per imaging type, 115 of them cancers, read by 43 radiologists. Each read has a recall decision and a suspicion score. The gold label is cancer at follow-up.

**What we did.** Compared the methods on blocks where the same readers read every case, and checked whether the methods can rank readers by skill without labels.

**Result.** All methods tie. The ranking of readers is only moderate (Spearman about 0.5 to 0.8).

**What went wrong.** 67% of the reads are missing, and which readers read a case already predicts cancer (AUC 94), so numbers on the full matrix can't be trusted. The blocks are small (5–15 readers, 93–203 cases) and we have no confidence intervals.

VIPER is an FDA mammography reader study: radiologists read screening cases, and cancer at follow-up is the gold label. On dense blocks where the same readers read every case, FUSE ties majority vote and Dawid–Skene.

We also checked whether the methods can tell good readers from weak ones without labels. Both get it partly right. Their ranking of readers mostly follows how often each reader recalls, and on real skill it's only moderate (Spearman about 0.5 to 0.8). The detector finds no groups among the radiologists on one imaging type, and two weak pairs on the other that could be chance with so few cases.

## Humans plus local LLMs

**Data.** DICES-350 (the 175 test conversations) and RTE (800 sentence pairs, 10 crowd labels each). Next to the humans: Llama 3.1 8B, Qwen3 8B and Gemma 3 12B, two prompts each.

**What we did.** Added the LLMs as extra raters next to 3, 5 or 10 humans.

**Result.** On DICES the LLMs hurt Dawid–Skene (71.0 → 64.1) more than FUSE (72.0 → 70.3). On RTE, 3 humans plus the LLMs are as good as 10 humans.

**What went wrong.** On DICES the LLMs were too weak to help any method, so this shows who gets hurt less, not who gains. No confidence intervals. RTE is public, so the LLMs may have seen it.

We added small local LLMs (Llama 3.1 8B, Qwen3 8B, Gemma 3 12B, two prompts each) as raters next to the humans. On DICES they're weak (AUC 52–67) and correlated with each other (0.60, against 0.24 between humans). Adding them hurts Dawid–Skene (71.0 → 64.1) more than FUSE (72.0 → 70.3).

On RTE they're strong (83–90% each). 3 humans plus the LLMs reach 92–93%, as good as all 10 humans.

## Claude raters and filling holes

**Data.** The DICES test half (175 conversations), with humans, the 6 local LLM columns, and Claude Sonnet and Haiku.

**What we did.** Added the two Claude raters. Also tried “filling holes”: only 3 humans per item, with the LLMs rating everything.

**Result.** With the weak LLMs in the panel FUSE beats Dawid–Skene (75.0 against 71.1). With only Claude there's no difference.

**What went wrong.** With 3 humans per item FUSE doesn't benefit from Claude (69.4), because it learns rater quality from shared items. It's one dataset, and Claude may have seen it in training.

We added two stronger raters on DICES, Claude Sonnet and Claude Haiku, each giving the probability that a conversation is unsafe. Each alone beats the median human (70.4 and 72.1, against 62.2) but not the whole crowd (about 80). AUC on the test half:

| **Panel** | **Dawid–Skene** | **Mean z-score** | **FUSE** |
|---|---|---|---|
| 10 humans on every item + 8 LLMs | 71.1 | 72.6 | 75.0 |
| Same, groups merged by the detector | 74.6 | 74.8 | 75.5 |
| 10 humans on every item + Claude | 76.6 | 76.3 | 76.3 |
| Team of 10, 3 per item + Claude | 72.6 | 74.9 | 69.4 |
| Team of 10, 3 per item + 8 LLMs | 67.8 | 69.3 | 69.6 |

With the weak local LLMs in the panel, FUSE beats Dawid–Skene. With only Claude, there's no difference. When each item has only 3 humans, Claude helps a lot with a simple mean of z-scores (about 68 → 75), and FUSE doesn't, because it learns rater quality from items that raters share.

## FUSE depends on the order of the raters

**Data.** Simulation (1,000 items, humans plus weak LLMs that share noise), DICES and RTE. Eight random column orders for each panel.

**What we did.** Shuffled the columns, ran FUSE again, and tried three simple fixes.

**Result.** AUC moved 1–3 points on DICES, 5–7 on small RTE panels, and up to 14 in simulation.

**What went wrong.** Every FUSE number before this used one fixed order (humans first), which turned out to be a lucky one. One win in simulation disappeared with a random order. All three fixes failed.

While looking for panels where FUSE wins, we noticed that shuffling the columns changes its result. Over 8 random orders, AUC moved by 1–3 points on DICES, 5–7 on small RTE panels, and up to 14 in simulation. One FUSE win we had found in simulation came from the order and disappeared with a random one.

Three simple fixes didn't work: averaging over orders, sorting raters by estimated quality, and picking the order with the best TCI statistic.

## Order-free FUSE

**Data.** The paper's Best-of-N data (10 of the 12 settings; two are no longer online) and our DICES and RTE mixed panels.

**What we did.** Changed the statistic so each rater is checked against all pairs of the others, and the search so it makes only the single best change per step.

**Result.** The same answer in any order, and as accurate as the original on the paper's data (−0.1 per question, +0.4 batched).

**What went wrong.** It isn't always better than the paper's version: on RTE with 5 humans and 4 tiny LLMs it gets 88.5 against 90.5. It loses to the plain mean on small RTE panels. The search is slower, by about the number of raters.

The order dependence comes from two places in the paper's method. The statistic FUSE minimizes (their equation 4) checks each rater only against pairs of raters that come before it in the column order, so a new order changes the function itself. On one panel it ranged from 41 to 537 just from the order. And the threshold search goes through the raters in order and takes every improvement right away.

We fixed both. Each rater is now checked against all pairs of the other raters, and each step makes only the single best change. The result is the same in any order. On the paper's own data it's as accurate as the original (−0.1 points per question, +0.4 in batched mode). Against plain Dawid–Skene, AUC (± is a 95% interval over draws of humans):

| **Panel** | **Order-free FUSE** | **Dawid–Skene** | **Mean z-score** | **FUSE minus Dawid–Skene** |
|---|---|---|---|---|
| DICES, 10 humans + 8 LLMs | 74.8 | 71.1 | 72.6 | +3.6 ± 0.8 |
| DICES, 10 humans + 6 local LLMs | 73.6 | 67.5 | 71.2 | +6.1 ± 1.0 |
| DICES, 5 humans + 8 LLMs | 72.3 | 68.7 | 70.6 | +3.6 ± 0.5 |
| DICES, 10 humans only | 75.4 | 74.7 | 74.3 | +0.7 ± 1.2 |
| RTE, 10 humans + 4 tiny Qwen | 95.9 | 91.1 | 95.9 | +4.8 ± 0.1 |
| RTE, 5 humans + 4 tiny Qwen | 88.5 | 84.8 | 92.3 | +3.6 ± 0.2 |
| RTE, 3 humans + 4 tiny Qwen | 84.2 | 82.3 | 89.1 | +1.9 ± 0.3 |
| RTE, 10 humans only | 96.5 | 96.5 | 96.5 | 0.0 |

It beats Dawid–Skene on every mixed panel and ties on humans only. Against the mean of z-scores it wins on DICES and loses on the small RTE panels.

## Where can FUSE win? A simulation map

**Data.** Simulated raters whose quality we know. Base case: 1,000 items, 10 raters, scores. We change one thing at a time: panel size, difficulty, missing ratings, a group that shares errors.

**What we did.** Compared the best FUSE variant with the best Dawid–Skene variant in each case.

**Result.** FUSE wins only when a group of weak raters shares errors (+4.0 and +15.0). It ties with independent raters and loses with missing ratings.

**What went wrong.** An early win of +8.9 with 100 raters was noise from too few seeds. With more seeds it's a tie. The +4.0 is noisy too (± 3.7). Everything uses one kind of simulated noise.

We simulated raters of known quality and changed one thing at a time. Each cell is the best FUSE variant minus the best Dawid–Skene variant, in AUC points:

| **Setting** | **FUSE minus Dawid–Skene** | **Note** |
|---|---|---|
| Independent raters (any panel size, difficulty, prevalence, scores or votes) | −1.1 to +0.2 | Ties |
| Missing ratings (50% or 20% observed) | −7.6, −6.6 | Too few shared items |
| Many near-random raters + 2 experts, scores | −1.7 to −25.5 | Threshold search fails |
| Same, yes/no votes | −0.2 to +1.9 | Ties |
| 20% of raters weak and sharing errors | +4.0 | FUSE best |
| 40% of raters weak and sharing errors | +15.0 | Mean z-score better still |

FUSE ties when raters are independent, loses with missing ratings or with many near-random raters giving scores, and wins only when a group of weak raters shares errors. The idea that FUSE helps when many non-experts face hard questions isn't supported.

## Real crowds of non-experts

**Data.** Deepfake videos (Groh et al. 2022): 54 videos, 304 people. News fact-checking (Allen et al. 2021): 189 articles, 1,128 people, with gold from 3 professional fact-checkers.

**What we did.** Individuals share too few items, so we used demographic groups as raters, and compared them with random groups of the same size.

**Result.** Every method ends within noise of the plain crowd mean (about 90 AUC).

**What went wrong.** FUSE can't run on the individuals at all. A first run handled the random groups wrongly, which made demographic groups look better. We fixed it. With 54 and 189 items, differences under 2–3 points can't be told apart.

We tested the same idea on deepfake videos (Groh et al. 2022) and news fact-checking (Allen et al. 2021), both with gold labels that don't come from the crowd. Individuals share too few items, so we used demographic groups as raters. Every method ends within noise of the plain crowd mean (about 90 AUC). Political groups do share a bias, but the two sides are about equal in size and accuracy, so there's no bad group to down-weight.

## A correlated group on real labels

**Data.** RTE: 800 sentence pairs with 10 human columns, plus small Qwen models (0.5B to 1.7B, two prompts each). 20 shuffles.

**What we did.** Built panels of 3, 5 or 10 humans plus 4 or 8 small LLM columns.

**Result.** With 10 humans and 4 tiny LLMs, FUSE gets 96.7 and Dawid–Skene 91.1.

**What went wrong.** These numbers use the humans-first order. In a random order the 5-human FUSE result drops to 90.4, below the plain mean. With 5 or 10 humans, no method does better with the LLMs than without them. And a human column mixes several workers.

To build the case the simulation pointed to, with real labels, we put RTE crowd labels (10 dense human columns) next to small Qwen models (0.5B to 1.7B, two prompts each). The two smallest are about as good as one human, and correlate 0.66 with each other. AUC, mean over 20 shuffles, with 95% intervals:

| **Panel** | **Dawid–Skene** | **Mean z-score** | **FUSE** | **FUSE minus Dawid–Skene** |
|---|---|---|---|---|
| 10 humans | 96.5 | 96.5 | 96.5 | 0.0 |
| 10 humans + 4 tiny LLMs | 91.1 | 95.9 | 96.7 | +5.6 [+4.1, +7.1] |
| 10 humans + 8 small LLMs | 93.8 | 96.3 | 96.4 | +2.7 [+1.7, +3.9] |
| 5 humans | 92.1 | 92.2 | 92.1 | 0.0 |
| 5 humans + 4 tiny LLMs | 84.8 | 92.3 | 92.1 | +7.3 [+3.4, +10.7] |
| 3 humans + 4 tiny LLMs | 82.3 | 89.1 | 83.6 | +1.3 [−2.0, +9.0] |

FUSE here is the paper's version with humans first, so the numbers differ a little from the order-free table. This is the first real panel where FUSE beats Dawid–Skene with an interval above zero, for the reason the simulation predicted: Dawid–Skene reads the shared errors as signal. But FUSE avoids damage more than it gains. With 5 or 10 humans, no method does better with the LLMs than without them.

We also checked that FUSE wasn't losing elsewhere because of a bug. With the same thresholds, FUSE and Dawid–Skene give the same AUC. So both FUSE's wins and its losses come from its threshold search.

## Finding the group without labels

**Data.** 27 settings: simulations, RTE with small Qwen models, fact-checking groups, VIPER blocks.

**What we did.** Built the detector and compared it with Jaffe et al. 2016.

**Result.** On these settings it never lowers AUC by more than a point, and adds up to 35 where a group exists (RTE: 85.0 → 93.7).

**What went wrong.** The idea already exists (Jaffe et al. 2016). Our first version merged the accurate raters and lost 12 points on fact-checking. The threshold is hand-picked. In December it collapsed once, on Törnberg (below).

This became the detector. See the Detector tab.

## Checking the order dependence again

**Data.** Simulated panels of 5 to 11 raters, and real LLM scores for RTE (800 items, 14 columns).

**What we did.** Checked our code against a second implementation, and separated the statistic from the search.

**Result.** Our code matches equation 4 as printed. The equation itself gives a different number for a different order.

**What went wrong.** Nothing in our code. But the order-free version isn't the best order (83.4, against 76.1 to 99.4 for the paper's version), and we can't check the authors' code.

The order of the raters shouldn't matter, so we checked whether the effect comes from our code.

Our code for equation 4 agrees with a second, direct implementation to 10 decimal places. With fixed thresholds and 200 shuffled orders, the paper's statistic moves between 0.009 and 0.047 with independent raters, and between 0.020 and 0.220 when 4 of 9 raters share errors. The version that checks every rater against all pairs gives one value in every order. Everything after the thresholds is the same in any order, up to rounding.

We also tried every combination of thresholds on a panel of 5 raters, with no search at all. Twelve orders gave 7 different best answers with the paper's statistic, and one with ours. So the statistic itself depends on the order, not only the search.

Full FUSE over 30 orders: with 9 independent raters the AUC doesn't move. With 5 independent raters and 4 that share errors, the paper's version goes from 76.1 to 99.4, and the order-free version gives 83.4 every time. On real LLM scores for RTE (800 items, 14 columns), the paper's version found 12 different sets of thresholds over 12 orders, and the order-free version found one.

## Looking for outside data

Every panel where FUSE won was one we built, so we looked for public datasets with many raters and a gold label that doesn't come from them. None has crowd workers, several LLM families and an independent gold label together. ForecastBench comes closest (forecasters, many LLMs, real outcomes) and we haven't tested it. We used SummEval, LLMJudge and Törnberg.

## SummEval: six large LLMs

**Data.** 1,600 summaries scored by experts on coherence, consistency and relevance. Raters: 6 LLMs. Gold: the experts' mean score, 4 or above.

**What we did.** Ran all the methods on the 6 LLM columns.

**Result.** All within about a point (coherence: 77.4 to 78.1). The detector finds no group.

**What went wrong.** Nothing broke, but there's also nothing to gain when no group of weak raters exists. A first look only, with no confidence intervals.

SummEval has summaries scored by experts. As raters we used the scores that 6 LLMs gave to the same summaries (from the AltTest release), and as gold the experts' mean score. On coherence five of them are reasonable (AUC 69 to 75) and one is weak (59). The detector finds no group. Mean z-score 78.1, Dawid–Skene 77.4, order-free FUSE 78.0. Consistency and relevance look the same. This was a first look, without confidence intervals.

## LLMJudge: 33 LLM judges from 7 teams

**Data.** 4,423 pairs of a search query and a passage, from 25 queries. Raters: 33 LLM systems submitted by 7 teams. Gold: relevance labels by NIST assessors.

**What we did.** Ran all the methods on the 33 judges, and on smaller panels with one judge per team.

**Result.** Dawid–Skene is lowest (78.7). The detector brings it to 79.9, FUSE gets 80.6, and the plain mean 80.4.

**What went wrong.** FUSE and the detector repair Dawid–Skene, but they don't beat the plain mean (+0.1, inside the noise).

LLMJudge is a public challenge where teams submitted LLM systems that judge whether a passage is relevant to a search query. It has 33 submissions from 7 teams on 4,423 query and passage pairs, with relevance labels from NIST assessors. Several teams sent a few versions of the same system, so similar raters come naturally.

Judges from the same team do share errors. Inside the same true label, the submissions of one team correlate as high as 0.9 (0.88 and 0.92 for two of the teams). Without labels, the detector put all six submissions of one team in one group, and found a second group of 9 judges from four teams. AUC:

| **Method** | **AUC** |
|---|---|
| Best single judge | 77.0 |
| Dawid–Skene | 78.7 |
| Detector + mean z-score | 79.7 |
| Detector + Dawid–Skene | 79.9 |
| Majority vote | 80.4 |
| Mean z-score | 80.4 |
| Order-free FUSE | 80.6 |
| FUSE as in the paper, 6 orders | 80.7–80.8 |

Dawid–Skene is the lowest of the methods. The detector adds 1.3 points to it (95% interval +0.2 to +2.5, resampling the 25 queries), and FUSE is 2.0 above it (+0.8 to +3.4). Against the mean z-score, FUSE is +0.1 (−0.4 to +0.5), so no real difference. With one judge per team, Dawid–Skene recovers to 80.3, which supports the explanation.

## Törnberg: humans plus local LLMs on tweets

**Data.** 493 tweets by US senators. Raters: 6 human columns from MTurk, plus 8 local LLMs with two prompts each. Gold: the senator's real party.

**What we did.** Compared the methods on humans only, LLMs only, and mixed panels with strong or tiny LLMs.

**Result.** Strong LLMs add about 2.5 points for every method. With tiny LLMs the plain mean falls to 84.1 while Dawid–Skene stays at 94.4.

**What went wrong.** FUSE and the detector end slightly below plain Dawid–Skene. The detector collapsed with 3 humans (58.1 against 87.7) and merged all the humans in two panels. The tiny models are an artificial kind of noise.

Törnberg (2023) released 500 tweets by US senators with labels from MTurk workers: is the senator a Democrat or a Republican? The gold label is the senator's real party. Four workers labelled almost every tweet, and we built two more human columns from the other workers. That gives 6 human columns on 493 tweets.

We added 8 local LLMs, each with two prompts (16 columns). The four larger ones are good: Gemma 3 12B gets 93.5 AUC on its own, as much as the six humans together, and the others get 78 to 88. The four tiny ones (Qwen, 0.5B to 1.7B) are close to chance or below it (36 to 59), and they don't agree with each other: 0.03 correlation inside the same true label, against 0.40 between humans. AUC:

| **Panel** | **Mean z-score** | **Dawid–Skene** | **Detector + Dawid–Skene** | **Order-free FUSE** |
|---|---|---|---|---|
| 6 humans | 93.0 | 93.4 | 93.4 | 93.1 |
| 16 LLM columns, no humans | 86.4 | 93.6 | 93.0 | 93.1 |
| 6 humans + 8 strong LLM columns | 95.1 | 95.7 | 95.5 | 95.4 |
| 6 humans + all 16 LLM columns | 92.3 | 95.7 | 95.0 | 94.8 |
| 6 humans + 8 tiny LLM columns | 84.1 | 94.4 | 94.5 | 92.9 |
| 3 humans + 8 tiny LLM columns (20 draws) | 72.7 | 87.7 | 58.1 | 89.1 |

Strong LLMs help: 93 with the humans alone, and about 95.5 with the strong LLMs, for every method. With the tiny models the mean z-score falls and Dawid–Skene doesn't, because Dawid–Skene learns to ignore raters that are close to chance. On the panel with all 16 columns, FUSE and the detector end 0.7 to 0.9 below Dawid–Skene (intervals below zero).

Two problems with the detector showed up. With 3 humans and the tiny models it collapses (58.1, against 87.7 for Dawid–Skene alone). The last section of this tab explains why. And in the panels with strong LLMs it merges all the humans into one group, because the humans do share mistakes here.

Two cautions. Nobody would really use a 0.5B model as a rater, so the noise case is somewhat artificial. And the tweets are from 2020, so the LLMs may have seen them in training.

## Why the detector collapsed (10 December)

**Data.** The Törnberg panel where it failed: 3 human columns next to 8 tiny LLM columns, with 20 draws of the humans. To test the warning sign we added the other Törnberg panels and LLMJudge, 86 runs in all.

**What we did.** Looked at each draw on its own: which raters the detector merged, and what quality it gave each rater.

**Result.** In 14 of the 20 draws the detector merged all three humans into one rater, and the AUC fell to 40–48. In the other 6 draws it was 84–94.

**What went wrong.** The detector assumes that most raters carry the signal. When the good raters are a minority, it takes their agreement for a shared mistake. Our first guess, that Dawid–Skene flips the labels, was wrong.

Here the 3 good raters sit next to 8 weak columns. In 19 of the 20 draws the fit picks one LLM column as the truth and gives it a quality of 1.0, and gives each human 0.1 or less. The humans agree with each other because they are right, but the detector now reads that agreement as something extra, and merges them. One good column is then left against five or six weak ones, and they outvote it.

This is a known limit of the approach. Without labels, raters who agree because they are right look the same as raters who agree because they copy, once the good ones are a minority.

There is a sign we can see without labels: a fitted quality of 1.0 means a perfect rater, which isn't plausible. It shows up in all 20 draws of this panel and in none of the other 66 runs. A rule that merges nothing when the highest quality is 0.95 or more would stop all 16 draws where the detector cost more than 3 points. But we found the rule after seeing the failure, and it flags one kind of panel on one dataset. We haven't checked it yet on RTE, DICES and the simulations, where the detector helped.

## DICES with order-free FUSE (13 December)

**Data.** DICES-350: 350 conversations, 123 human raters (Yes / Unsure / No), expert safety label. The same dev and test halves as before (174 and 176 conversations).

**What we did.** Refitted the paper's FUSE in 20 random column orders: on all raters, on 480, 240 and 120 random panels of about 5, 10 and 20 raters, on the 13 demographic panels, and on the race × education group view. Then reran every DICES comparison with the order-free FUSE as the only FUSE, with paired bootstrap intervals over conversations.

**Result.** The paper's FUSE moves by about a point of accuracy per panel when only the column order changes. The order-free FUSE does not move. Every DICES conclusion stays: a tie with Dawid–Skene at a shared cut-off, behind it at FUSE's own cut-off, and no gain from a minority group that shares errors.

**What went wrong.** All earlier DICES runs used one fixed column order, so single-panel numbers carry about a point of order noise, more than the gaps we reported for them. The order-free search is slower: about 15 seconds instead of 1.4 on all 123 raters.

Results: results/DICES_ORDER_FREE.md and results/dices_order_free.json (script: scripts/dices_order_free.py).

## Dataset ID cards

**Data.** Every real dataset we used: the paper's Best-of-N settings, DICES-350 and DICES-990, RTE, D_PosSent, D_Product, Bluebird, VIPER, Deepfakes, Fact-checking, SummEval, LLMJudge and Törnberg, plus the extra views we built (LLM columns, demographic groups).

**What we did.** Computed the same statistics for each: items, raters, % missing, share of positives, rater quality (mean and spread), agreement between raters, and the error correlation between raters once the true label is fixed (mean, and the share of pairs above 0.2). No method results.

**Result.** The datasets differ a lot on the two things that matter for the methods. In the main view of each dataset, the error correlation goes from 0.09 (D_PosSent) to 0.53 (LLMJudge), and the spread of rater quality from about 3 points (Best-of-N 8B) to 26 (D_Product).

**What went wrong.** Both numbers need the gold labels, so they describe a dataset after the fact and can't be used to choose a method on a new one.

Results: results/DATASET_CARDS.md and results/DATASET_CARDS.json (script: scripts/dataset_cards.py).

## Method map: six methods on every real panel

**Data.** 39 real panels from 12 datasets (DICES-350, DICES-990, RTE, D_PosSent, D_Product, Bluebird, VIPER, Deepfakes, Fact-checking, Törnberg, SummEval, LLMJudge; including our mixed panels of humans and LLMs), plus the 10 Best-of-N settings, kept apart because they are scored by selection accuracy.

**What we did.** Ran majority vote, mean z-score, Dawid–Skene, detector + Dawid–Skene, Jaffe + Dawid–Skene and order-free FUSE on every panel, with the same draws as the original experiments. For each panel we took the distance of each method from the best one. We checked 171 numbers against what we had reported before.

**Result.** On the 36 panels where all six ran, order-free FUSE is 0.8 AUC points from the best on average and 5.1 at worst. Dawid–Skene: 1.4 and 8.7. Detector + Dawid–Skene: 1.8 and 31. FUSE is best or tied on 14 panels. On Best-of-N, FUSE is best on the 70B settings and majority vote on the 8B settings. The 171 earlier numbers match (largest difference 0.8).

**What went wrong.** The detector and Jaffe can't run when most ratings are missing, so three panels (RTE, D_PosSent and D_Product with all workers) have only four methods. The panels are the ones we had already built, not a sample.

Results: experiments/2026-12/method_map/output.txt and output.json (script: run.py in the same folder).

## Which method is least risky

**Data.** The 36 method-map panels where all six methods ran, from 10 datasets. No new runs.

**What we did.** Measured each method's distance from the best method in seven ways, left out one dataset at a time, resampled the 10 datasets 10,000 times, repeated it on accuracy, and split the panels by descriptors (who the raters are, how many, error correlation, spread of quality).

**Result.** On AUC, order-free FUSE is best on all seven measures, stays first when any dataset is left out (worst case: 9 of 10), and has the smallest mean distance in 79% of resamples. Its lead over Dawid–Skene is 0.7 points, 95% interval −0.2 to 2.0. On accuracy with a 0.5 cut-off, Dawid–Skene is best instead. Without labels, FUSE is safest on mixed panels and on panels with more than 10 raters, and the mean z-score is safest with 10 raters or fewer.

**What went wrong.** The lead on AUC is not significant. The descriptor groups are small, overlap, and were chosen after seeing the results.

Results: experiments/2026-12/method_map/stability.txt and stability.json (script: stability.py).

## A label-free threshold

**Data.** The same 36 panels, rerun to get each method's score for every item.

**What we did.** Turned every method's scores into yes/no with one rule: Dawid–Skene estimates the share of "yes" items, and that share of the highest-scoring items is called "yes". We also tried the share from majority vote, and the best possible line chosen with the labels, as a ceiling only.

**Result.** With the rule, order-free FUSE is the closest to the best method on accuracy: 0.6 points on average, 5.4 at worst, against 1.4 and 8.8 for Dawid–Skene. Compared with Dawid–Skene at its usual 0.5 line, FUSE with the rule is 0.7 points more accurate, 95% interval 0.2 to 1.5, and better on 27 of 36 panels. On Törnberg with only LLMs it goes from 59.0 to 83.7 (ceiling 85.0). The share from majority vote gives the same picture.

**What went wrong.** The rule is only as good as the estimated share of "yes". Where positives are a minority (VIPER, LLMJudge), Dawid–Skene overestimates it, and the rule lowers FUSE's accuracy, by more than a point on 7 of 36 panels (VIPER film, 15 readers: 84.9 to 67.7). We chose the rule after looking at one panel.

Results: experiments/2026-12/method_map/threshold.txt and threshold.json (script: threshold.py).

---

<!-- tab: Older updates (t.nb07rvj2nv7k) -->

# Older updates

The updates from before 9 December 2026, as they were written. Some of what they propose has changed since.

## 30 November 2026

### In short

- **The detector.** If raters make independent mistakes, their correlations follow a simple pattern. We fit that pattern and look at what is left over. Pairs with a lot left over share mistakes.
- **Jaffe et al. 2016.** Same idea, different search. Theirs always merges something; ours can say there is nothing to merge. On our panels ours is safer, and theirs catches weaker groups.
- **FUSE and shared errors.** You're right that FUSE doesn't assume independence of the raw scores. It searches for thresholds that make the raters look independent, and that is why it beats Dawid–Skene on mixed panels. When the shared errors are strong, no threshold hides them, and FUSE breaks too.
- **Is this common?** A few recent papers support it (below).
- **Stage 2.** Noted, we'll treat it as optional.

### How the detector works

Two raters can agree for two reasons: both are good, or both make the same mistakes. Looking at one pair, you can't tell which. Looking at all pairs together, you can.

If mistakes are independent, how much two raters agree depends only on how good each of them is. So the correlation between raters i and j is about u_i × u_j, where u is a quality number per rater. We estimate u for every rater from all the pairs, and then compare each pair's real correlation with u_i × u_j. If two raters agree much more than their quality explains, they probably share mistakes.

Two details make it work. When we fit u, we ignore the 30% of pairs that fit worst, so a group of copycats can't pull the fit toward itself. And we merge raters only when the leftover is above a threshold (0.4), so when there is no group, nothing is merged. Each group is averaged into one rater, and then any method runs on the smaller panel.

Example: RTE with 5 humans and 4 tiny Qwen raters. Without being told which columns are LLMs, the detector finds exactly the 4 Qwen columns. Dawid–Skene goes from 85.0 to 93.7 AUC. Step by step in the Detector tab.

### How it is different from Jaffe et al. 2016

Jaffe et al. have the same model: raters come in groups, the groups are found from where the correlation matrix breaks the independent pattern, and then the raters are combined. The difference is how the groups are found:

- Jaffe scores every pair, runs spectral clustering for every possible number of groups, and keeps the number that fits best. It always returns at least two groups, so it merges something even when there is nothing to merge.
- We fit the independent pattern while ignoring the worst-fitting pairs, and merge only pairs above the threshold. If no pair passes, nothing is merged.
- Jaffe works on yes/no predictions; we use rank correlations, so scores work too. This turned out not to matter much.

On the same 27 settings, ours never lowers AUC by more than a point, and Jaffe's does in 2. On the real LLM group in RTE, Jaffe merged only 2 of the 4 Qwen columns. Jaffe's is better when the shared errors are weak (95.4 against 76.5 in one simulation).

So the idea is Jaffe's. Our search is different and behaves differently, but on its own that's a small change. We think the contribution is the question around it: when do label-free methods break in mixed human and LLM panels, and how to fix it.

### Doesn't FUSE already handle shared errors?

Partly, and it's the reason FUSE wins. FUSE turns each rater's score into yes/no with a threshold, and searches for the thresholds that make every three raters look as independent as possible (their TCI statistic). Then it runs the method of Jaffe et al. 2015, which does assume that independence.

When a few weak raters share errors, the search can push their thresholds to extreme values, which mostly mutes them. That's why FUSE beats plain Dawid–Skene on every mixed panel we built, by 2 to 6 AUC points.

But a threshold can't remove a shared mistake. If two LLMs give almost the same score to every item, they stay correlated at any threshold. In a simulation where the LLMs share a lot of noise, FUSE stays near 72 AUC while a plain mean of z-scores gets 91. And on our real panels, Dawid–Skene after the detector does as well as FUSE or better.

So FUSE handles shared errors indirectly, through its thresholds. The detector handles them directly, and works with any method.

### Is this a common case?

**LLM labels are now used next to human labels.** Gilardi et al. (PNAS 2023) found that ChatGPT beat crowd workers on most of the annotation tasks they tested, at about a thirtieth of the cost. A 2024 survey (Large Language Models for Data Annotation and Synthesis, arXiv 2402.13446) covers many ways LLM labels are combined with human ones. LLM-as-judge setups do the same: Verga et al. (2024) replace one judge with a panel of models from different families, to reduce one model's bias.

**LLM mistakes are correlated.** Kim et al. (ICML 2025) studied more than 350 LLMs. On one leaderboard, when two models are both wrong, they give the same wrong answer about 60% of the time, and models from the same company are more correlated. Goel et al. (ICML 2025) show that stronger models make more similar mistakes, and that LLM judges favour models similar to themselves.

And the aggregator decides whether the LLMs help. On RTE with 3 humans plus 4 small LLMs, the mean of z-scores gets 89.1 (the humans alone 87.5), while Dawid–Skene drops to 82.3.

We haven't checked yet how often such panels appear in public datasets. That's on our list.

### What we need from you

With the detector explained, does direction A make sense to you? The thesis would be label-free aggregation in mixed panels of humans and LLMs, where the LLMs share errors, with FUSE and the detector as the methods we study. If yes, our next steps are:

1. Compare the detector with simply merging raters by model family. When we know which raters are LLMs, this is the obvious baseline.
1. Choose the detector's threshold without labels, and add confidence intervals.
1. Add 2–3 datasets with LLM raters from different families (Qwen, Llama, Gemma, Mistral).
1. Try to combine our search with Jaffe's, so it catches weak groups but still merges nothing when there is no group.

## 24 November 2026

### Main points

- We reproduced the FUSE paper on its own data, within 1.5 points on most settings. One setting (MATH500-8B) doesn't reproduce, partly because of the next point.
- FUSE's result depended on the order of the rater columns. This comes from the paper's method, and we fixed it. The fixed version gives the same answer in any order and is just as accurate on the paper's data.
- Against plain Dawid–Skene, the fixed FUSE wins on every mixed panel of humans and LLMs we built, by 2 to 6 AUC points, and ties when there are only humans.
- Everywhere else (yes/no votes, missing ratings, radiology, crowds of non-experts) FUSE ties Dawid–Skene at best.
- FUSE wins because shared errors fool it less. We built a detector that finds raters who share errors, without labels. After the detector, Dawid–Skene matches FUSE. Jaffe et al. 2016 had the same idea.

### Directions we proposed

**A (our pick).** Change the thesis question: when a panel mixes humans and LLM raters, and the LLMs share errors, when do label-free methods break, and how do we find and fix this without labels? FUSE and the detector are the methods we study.

**B.** Make the detector the project. Cleaner, but riskier: some cases can't be solved without labels, for example two experts among many near-random raters look just like a copycat pair.

**C.** Test the paper itself: check whether FUSE's wins on its own benchmarks also come from groups of correlated verifiers. This fits inside A.

---

<!-- tab: 24 Nov report (old format) (t.0) -->

# FUSE on Human Annotators: Progress Update

Yaniv & Ohad · MLDS M.Sc. project · Mentor: Dr. Regev Cohen · updated 24 November 2026

Code and all result files: [github.com/yanivt16/hertz_tourgi_project](https://github.com/yanivt16/hertz_tourgi_project). The project proposal (Reichman format) is shared alongside this document.

## Summary

Against plain Dawid–Skene, FUSE wins where a panel mixes humans with LLM raters that share errors, and ties on humans alone. Its result depended on the order of the rater columns, a problem in the paper's method that we found and fixed. Without that dependence it beats Dawid–Skene on every mixed panel we built, by 2 to 6 AUC points on DICES and RTE, and it loses nothing on the paper's own Best-of-N data. On binary votes, continuous scores, sparse matrices, a radiology reader study and real crowds of non-experts, it ties Dawid–Skene at best. A plain average of z-scored ratings is close to FUSE on DICES and better on small RTE panels.

FUSE's edge comes from not being misled by raters who share errors. We built a detector that finds such a block without labels and collapses it into one rater, and Dawid–Skene after the detector matches or beats FUSE on most panels. The detector is our addition to Dawid–Skene, so it explains FUSE's edge rather than cancelling it. Over 27 settings it never lowered accuracy by more than a point, and where a block exists it adds up to 35 points (RTE with 5 humans and 4 tiny LLMs: 85.0 → 93.7). The idea was published by Jaffe et al. (AISTATS 2016); on the same 27 settings our variant is safer and theirs is more sensitive to weak blocks.

We propose to move the thesis from “FUSE on human annotators” to this question: when do label-free aggregators break in mixed panels of humans and LLM raters, where the LLMs share errors, and how can this be detected and corrected without labels? The decisions we need from you are under Questions for you. The sections in between are in the order we ran the work.

## Paper reproduction

We reimplemented FUSE from scratch (the authors have not released code) and ran it on the paper's released Best-of-N data. Pass@1, Pass@k and the oracle best verifier match the paper, which validates the data and the evaluation. On the 70B settings (GPQA, MATH500, MMLU, MMLU-Pro) we are within 1.5 points of the paper's FUSE numbers; GPQA-Diamond-70B matches exactly (64.4) with the posterior as the final predictor. The paper does not say which mode (per-question or batched) or final predictor it used per table, so no single configuration of ours wins everywhere.

The one setting that does not reproduce is MATH500-8B (our best 66.0 vs. 83.9 in the paper). Nine of its 16 reward models are near-random but strongly correlated with each other (|corr| ≈ 0.5), while the two best verifiers are weakly correlated with everything. The moment estimator's rank-one fit locks onto the correlated block and reads it as the correctness signal. A label-free extension we added, clustering correlated verifiers into one meta-verifier, brings MATH500-8B to 79.3, but it costs 2 to 10 points on GPQA-70B, where the correlated block is correlated because it is right. It is therefore not a better default.

## First experiment: DICES

DICES (Google, Aroyo et al. 2023) has safety ratings of adversarial chatbot conversations, on a Yes / Unsure / No scale. Conversations are items, raters are verifiers, and the expert label is hidden from every method.

|  | **DICES-350** | **DICES-990** |
|---|---|---|
| Conversations | 350 | 990 |
| Raters | 123 | 172 |
| Missing ratings | 0% | 58% |
| Expert label | Yes (175 unsafe / 175 safe) | No |

## Findings

- **Per rater, FUSE is identical to majority vote.** On DICES-350 both reach 65.1% against the experts (difference +0.0, 95% CI −0.9 to +0.9). With 123 similar raters there is little to weight. With 10 race × gender groups as verifiers, FUSE beats majority vote by 5.7 points (95% CI +0.6 to +10.9), but with 30 finer groups the gain disappears (−1.1), so we treat it as one favourable configuration.
- **The crowd sets a ceiling.** Even with a threshold tuned on the expert labels, the share of raters saying "unsafe" reaches only 72.0%. Raters call 23–33% of conversations unsafe, the experts 50%. 31 expert-unsafe conversations are missed by all nine methods, including those that use labels, mostly gender bias and personal information. No demographic subgroup of raters flags them.
- **An LLM label for DICES-990.** DICES-990 has no expert label, so we built one with an LLM and a written safety policy, developed on half of DICES-350 and tested once on the other half. It agrees with the experts on 69.9% of the 176 held-out conversations, against 65.3% for majority vote (+4.5, 95% CI −2.8 to +11.9, so not significant). The LLM and the crowd are right on different conversations.
- **On sparse data, FUSE equals majority vote and Dawid–Skene is 6 points ahead.** On DICES-990 as a whole, with missing ratings filled with zeros as in the paper, FUSE reaches 71.0% agreement with the LLM label and majority vote 71.4%, while Dawid–Skene reaches 77.5% because it skips missing ratings instead of imputing them.
- **Main result: on dense blocks, FUSE beats majority vote and ties Dawid–Skene.** DICES-990 was collected in batches, so we split it into 5 blocks of 159–330 conversations, each rated by the same 41–56 core raters (under 1% missing). Pooled over all 990, against the LLM label, FUSE (posterior) beats majority vote by 5.1 points (95% CI +3.1 to +7.1) and is level with Dawid–Skene (−0.7, 95% CI −3.0 to +1.5). FUSE wins in all 5 blocks. The result holds with 3 and 4 blocks, and the same blocks with all their raters (21–37% missing) give only +0.5 to +1.8.

| **DICES-990, agreement with the LLM label (%)** | **Whole sparse matrix** | **Dense blocks** |
|---|---|---|
| Majority vote | 71.4 | 70.5 |
| Dawid–Skene | 77.5 | 76.3 |
| FUSE (logistic) | 71.0 | 74.4 |
| **FUSE (posterior)** | **70.9** | **75.6** |

## What we learned

On human annotators the method to beat is Dawid–Skene. In the paper and in our reproduction FUSE beats it in all 12 Best-of-N settings (taking the best FUSE configuration per setting), but there the verifiers are few, give continuous scores and have no missing data. Sparse crowd votes are the setting Dawid–Skene was built for.

On DICES-990, missing data explains most of FUSE's gap: once the matrix is dense, FUSE ties Dawid–Skene. Density alone does not close the gap everywhere, though. On DICES-350, which is fully dense, Dawid–Skene is still 3.4 points ahead per rater (68.6 vs. 65.1), mostly because it calls more conversations unsafe (33% vs. 23%).

## Missing-aware FUSE

We implemented the pairwise-complete version of FUSE proposed in the first draft. Moments are computed only over items both raters labelled, thresholds are searched over observed ratings only, and each item's posterior uses only the raters who labelled it. A missing rating no longer counts as a vote.

On six datasets with a reference label, this closes the gap to Dawid–Skene. FUSE now ties it, but does not beat it (accuracy, %):

| **Dataset** | **Majority vote** | **Dawid–Skene** | **FUSE, missing = 0 (paper)** | **FUSE, missing-aware** |
|---|---|---|---|---|
| RTE | 90.1 | 93.0 | 69.1 | 92.0 |
| D_PosSent | 93.3 | 95.9 | 84.0 | 95.6 |
| D_Product | 89.7 | 93.8 | 87.8 | 92.6 |
| Bluebird | 75.9 | 88.9 | 86.1 | 88.9 |
| DICES-350 (expert label) | 65.4 | 68.6 | 65.1 | 68.0 |
| DICES-990 (LLM label) | 71.8 | 77.5 | 70.9 | 77.7 |

Majority vote here breaks ties at random, so its DICES numbers differ slightly from the tables above. In simulation, zero-imputation drops to 73% accuracy once half the ratings are missing, while missing-aware FUSE stays level with Dawid–Skene down to about 7 ratings per item. The method has two limits. It assumes that which rater labels an item is unrelated to the item's label, and it needs at least 20 items in common for each pair of raters. When RTE is thinned to 3–5 labels per item, the second condition fails and FUSE drops to 55–59%, against 78–89% for Dawid–Skene.

## Continuous scores

FUSE was designed for continuous verifier scores, so we tested whether scores are where it beats Dawid–Skene. The fair baseline is Dawid–Skene on each rater's scores cut into 5 quantile bins. In simulation, binned Dawid–Skene is at the oracle when raters are conditionally independent. FUSE ties it with balanced classes and trails it with 15% positives (AUC 96.7 vs. 99.5). When three correlated low-quality raters are added, Dawid–Skene falls to chance (AUC 48.7) while FUSE stays at 93.4, but a plain average of z-scored ratings does as well (94.1). On real scores (VIPER suspicion scores, DICES demographic-group shares) no method is reliably better than another.

## Radiology: VIPER

VIPER (FDA DIDSR) is a mammography reader study: radiologists read screening cases, and cancer status at follow-up is the gold label. The images are not public. In the full case × reader matrix, which radiologists read a case predicts cancer with AUC 94.2 from the assignment alone, so any method that uses the missingness pattern looks better than it is there. On dense blocks where the same readers read every case (93–201 cases, 7–15 readers), FUSE ties majority vote and Dawid–Skene, on both the recall decision and the suspicion score.

**Recall decisions against cancer.** A quarter of reads of cancer cases end in no recall (27% FFDM, 25% SFM), and 16–26 of the 115 cancers are recalled by fewer than half of their readers; none is missed by every reader. Readers differ widely: sensitivity ranges from 35–46% to 96–100%, specificity from 13% to 78%. Specificity is low by design, because about half of the non-cancer cases were recalled in the original screening (BI-RADS 0); readers recall 60% of these, against 38–40% of non-cancer cases not recalled originally. Fitted on recall decisions only, Dawid–Skene ranks the readers well on sensitivity and specificity (Spearman +0.86 to +0.97), but mostly because it tracks how often each reader recalls. On skill (sensitivity + specificity − 1) its ranking is moderate (+0.53 FFDM, +0.63 SFM), and it overestimates every reader. FUSE’s moment estimator on the same decisions gives the same picture: somewhat better on skill on the full matrix (+0.59 and +0.77, missing-aware version), about the same on dense blocks. This is the first check of whether a label-free method identifies the good raters, not only whether its labels are accurate; on expert radiologists the answer is “partly” for both methods. Giving the methods the suspicion scores instead does not help them rank readers by threshold-free skill (per-reader AUC): Spearman +0.29 (FFDM) and +0.48 (SFM) on the full matrix, and anywhere from −0.60 to +0.98 on dense blocks, partly because true reader AUCs span only 0.57–0.80. Our detector finds no blocks among the radiologists on FFDM and two weak pairs on SFM that do not replicate across modalities, consistent with human-only panels rarely containing blocks.

## Humans plus LLM raters

We added small open-weight LLMs, run locally, as extra raters next to the humans: Llama 3.1 8B, Qwen3 8B and Gemma 3 12B, each with two prompts, which gives 6 LLM raters. Each scores an item as log P(Yes) − log P(No). LLM raters are correlated with each other, a known weakness of Dawid–Skene, so this is where we expected FUSE to help. Two pilots gave opposite outcomes:

|  | **DICES-350 (safety)** | **RTE (entailment)** |
|---|---|---|
| One LLM rater | AUC 52–67; the crowd reaches about 80 | 83–90% accuracy; one worker label 73% |
| Correlation between LLM raters | 0.60 (between humans: 0.24) | 0.87 |
| Dawid–Skene, 5 humans → plus LLMs | 71.0 → 64.1 (AUC, binned) | 89.0 → 92.5 (%) |
| FUSE, 5 humans → plus LLMs | 72.0 → 70.3 (AUC, logistic) | 58.9 → 76.5 (%, missing-aware) |
| Best method on the mixed panel | FUSE logistic | Binned Dawid–Skene, mean z-score |

On DICES the LLMs are too weak to help any method, and FUSE loses the least when they are added. On RTE they help a lot: 3 workers plus the LLMs reach 92–93%, the same as all 10 workers with Dawid–Skene (93.0%). There the simple methods use them best, and missing-aware FUSE fails because the thinned crowd leaves too few shared items per rater pair. On the 6 LLMs alone, a dense matrix, FUSE reaches 90.6% against 92.1% for binned Dawid–Skene. RTE is a public benchmark (part of GLUE), so the models may have seen it in training.

## Stronger LLM raters and filling holes

The local LLMs above are weak (AUC 52–67 on the DICES test half), so we added two stronger raters: Claude Sonnet and Claude Haiku, run as agents with the same safety policy, each giving every conversation a 0–100 probability that it is unsafe. Alone they score 70.4 and 72.1, above every local LLM and the median human (62.2), but well below all 123 humans aggregated (about 80). They correlate 0.84 with each other, and our detector merges them, and the two Qwen prompts, without labels. Gold is the expert label; all numbers are on the test half (175 conversations) and are means over 20 random draws of humans.

With the same 10 humans on every item plus all 8 LLMs, FUSE reaches 75.0 against 71.1 for Dawid–Skene and 72.6 for the mean z-score, ahead of Dawid–Skene in all 20 draws. The weak local LLMs cost Dawid–Skene 5.5 points and FUSE 1.3. Merging the detected blocks first brings Dawid–Skene to 74.6, and with Claude as the only LLMs there is no FUSE advantage. We also tested filling holes: each item rated by 3 humans from a small fixed team, with the LLMs rating every item.

| **DICES-350 test half, AUC** | **Dawid–Skene** | **Mean z-score** | **FUSE** |
|---|---|---|---|
| 10 humans on every item + 8 LLMs | 71.1 | 72.6 | 75.0 |
| Same, blocks merged by the detector | 74.6 | 74.8 | 75.5 |
| 10 humans on every item + Claude | 76.6 | 76.3 | 76.3 |
| Team of 10, 3 per item + Claude | 72.6 | 74.9 | 69.4 |
| Team of 10, 3 per item + 8 LLMs | 67.8 | 69.3 | 69.6 |

Filling holes works: 3 humans per item plus Claude reach about 75 with the mean z-score, against about 68 for the 3 humans alone, in every setting we tried (teams of 6 to 20 humans, and the full pool of 123). FUSE is not the tool for it. It learns rater quality from items that raters share, which sparse panels lack: with the full pool it is at chance, and in small teams with Claude it stays at 69–72, below both baselines. So on DICES, FUSE's advantage is robustness when weak LLM raters are added without vetting. When the LLMs are chosen well, or ratings are sparse, averaging z-scores is as good or better. DICES is public, so Claude may have seen it in training.

## FUSE depends on the order of the raters

While looking for a mixed panel where FUSE wins, we found that its result depends on the order of the rater columns. Its threshold search updates one rater at a time, so the same panel in a different order ends with different thresholds. Over 8 random orders of the same panel, AUC varies by 5–14 points in simulations with many weak raters, 1–3 points on DICES, about 1 on RTE with 10 humans, and 5–7 on RTE with 3–5 humans. All FUSE numbers above use one order, humans first. A FUSE win we had found in simulation, with LLMs that share only part of their errors, came from that order and disappears with a random one. The real-data wins mostly survive:

| **AUC** | **FUSE, humans first** | **FUSE, random order** | **Mean z-score** | **Detector + Dawid–Skene** |
|---|---|---|---|---|
| DICES, 10 humans + 8 LLMs | 75.0 | 74.6 | 72.6 | 74.6 |
| DICES, 5 humans + 8 LLMs | 72.0 | 72.0 | 70.6 | 67.4 |
| RTE, 10 humans + 4 tiny Qwen | 96.7 | 96.4 | 95.9 | 96.7 |
| RTE, 5 humans + 4 tiny Qwen | 92.1 | 90.4 | 92.3 | 93.6 |

On DICES with 5 humans and 8 LLMs, FUSE averaged over orders beats the best of four label-free baselines by 1.4 ± 0.6 points, the only panel where it does so with an interval that excludes zero. Three label-free fixes did not remove the problem: averaging over orders recovers under a point on most panels, sorting raters by estimated quality fails when LLMs share errors, and FUSE's own objective (TCI) does not predict which order is better. The authors' code is not public, so we cannot tell whether their implementation behaves the same. The effect is largest with many weak raters, which is our setting, and small on strong panels like the paper's. A fourth fix does work; it is in the next section.

## An order-free FUSE

The order dependence has two sources, both in the paper's method. The statistic FUSE minimises (its equation 4) compares, for each rater, only pairs of raters that come before it in the column order, so late raters weigh more; on one panel the statistic ranged from 41 to 537 with the order alone. And the threshold search visits the raters in column order. We changed both: for each rater the statistic now uses every pair of the other raters, and the search applies only the single best change at each step. The result is the same in any order, and the paper's version stays the default in the code. The fair comparison is with plain Dawid–Skene, without the detector we added to it (AUC; ± is a 95% interval over draws of humans):

| **AUC** | **Order-free FUSE** | **Dawid–Skene** | **Mean z-score** | **FUSE minus Dawid–Skene** |
|---|---|---|---|---|
| DICES, 10 humans + 8 LLMs | 74.8 | 71.1 | 72.6 | +3.6 ± 0.8 |
| DICES, 10 humans + 6 local LLMs | 73.6 | 67.5 | 71.2 | +6.1 ± 1.0 |
| DICES, 5 humans + 8 LLMs | 72.3 | 68.7 | 70.6 | +3.6 ± 0.5 |
| DICES, 10 humans only | 75.4 | 74.7 | 74.3 | +0.7 ± 1.2 |
| RTE, 10 humans + 4 tiny Qwen | 95.9 | 91.1 | 95.9 | +4.8 ± 0.1 |
| RTE, 5 humans + 4 tiny Qwen | 88.5 | 84.8 | 92.3 | +3.6 ± 0.2 |
| RTE, 3 humans + 4 tiny Qwen | 84.2 | 82.3 | 89.1 | +1.9 ± 0.3 |
| RTE, 10 humans only | 96.5 | 96.5 | 96.5 | 0.0 |

On every mixed panel, order-free FUSE beats Dawid–Skene, by 1.9 to 6.1 points, and it ties on panels of humans only. Against the mean z-score it wins on DICES (by 1.7 to 2.4) and loses on small RTE panels (by 3.8 and 4.9). Dawid–Skene after our detector matches or beats FUSE on most of these panels, which shows where FUSE's edge comes from: it is not misled by raters who share errors. In a simulation where the LLMs share a lot of noise, FUSE stays near 72 while the mean z-score reaches 91.

On the paper's own Best-of-N data (10 of the 12 settings; the two GPQA-70B sets are no longer online), the order-free version is as accurate as the paper's version in a random order: −0.1 points on average per question, +0.4 in batched mode. In batched mode it also removes large order effects. On MATH500-8B, 30 random orders give the paper's version anywhere from 52 to 80, with a median of 55–60. This partly answers why we do not reproduce that setting (paper: 83.9): one order in 30 comes close and none reaches it, and we cannot know which order the authors used.

## Where FUSE can win: a simulation map

To find where FUSE should win, we simulated raters of known quality and changed one thing at a time: panel size, difficulty, spread of rater quality, prevalence, scores versus yes/no votes, missing ratings, and a block of raters who share errors. We also tested the hypothesis that FUSE helps when many non-experts face a hard question alongside a few experts. Each cell is the best FUSE variant minus the best Dawid–Skene variant, in AUC points, averaged over 4–6 runs.

| **Setting** | **FUSE minus Dawid–Skene (AUC)** | **Note** |
|---|---|---|
| Independent raters (any panel size, difficulty, prevalence, scores or votes) | −1.1 to +0.2 | Ties |
| Missing ratings (50% or 20% observed) | −7.6, −6.6 | Too few co-rated items |
| Many near-chance raters plus 2 experts, continuous scores | −1.7 to −25.5 | Threshold search fails; a median split recovers it |
| Same, yes/no votes | −0.2 to +1.9 | Ties |
| 20% of raters weak and sharing errors | +4.0 | FUSE logistic best (96.6) |
| 40% of raters weak and sharing errors | +15.0 | Mean z-score better still (87.7 vs 82.3) |

With independent raters FUSE ties Dawid–Skene everywhere. It loses with missing ratings, and loses clearly when many near-chance raters give continuous scores. The cause is its label-free threshold search: a plain median split recovers the loss. FUSE wins only when a block of weak raters shares errors, and once that block is 40% of the panel a plain average of z-scores is as good or better. The many-non-experts hypothesis is not supported.

## Real crowds of non-experts on hard questions

We then tested the same hypothesis on two public crowds whose gold labels do not come from the crowd: deepfake videos (Groh et al. 2022; 54 videos, 304 people, 0–100 confidence that a video is fake) and news fact-checking (Allen et al. 2021; 189 articles, 1,128 laypeople, gold from 3 professional fact-checkers). One rating alone has AUC 65–67. Two people share too few items for FUSE to estimate anything (a median of 7 and 1), so we ran it on demographic groups, with each group's mean score as one rater, and compared them with random groups of the same sizes.

| **AUC** | **Deepfakes** | **Fact-checking** |
|---|---|---|
| Crowd mean of individuals | 90.0 | 90.1 |
| Binned Dawid–Skene, groups | 90.5 | 90.3 |
| Mean z-score, groups | 91.4 | 91.2 |
| FUSE logistic, groups | 92.5 | 90.9 |
| FUSE product posterior, groups | 89.9 | 89.9 |

Every method lands within noise of the crowd mean. FUSE logistic is 1.9 AUC points above binned Dawid–Skene on deepfakes (95% CI 0.0 to +5.1, with only 54 videos) and 0.6 above on fact-checking (CI −0.5 to +1.9). Political groups do share a bias: within each class, groups on the same side correlate 0.45 and groups on opposite sides 0.23. But the two sides are of similar size and accuracy, so there is no bad block to down-weight, and FUSE gains no more with political groups than with random ones (+0.6 against 0.0).

## A correlated block on real labels

Before this test we checked whether a bug was behind FUSE's weak results. The code matches the paper's equations and reproduces its results within 2 points in 10 of 12 settings. With the same thresholds, FUSE's moment estimates and posterior give the same AUC as Dawid–Skene. So FUSE's wins and its losses both come from the paper's threshold search: it pushes near-chance raters to extreme splits, and it is also what lets FUSE discount a correlated weak block. The same check showed that FUSE's final logistic step works just as well on Dawid–Skene's posteriors, so we added that as a baseline.

We then built the regime the simulation asked for from real labels. RTE has 10 crowd labels per entailment pair; we shuffled them into 10 dense human columns (within-class correlation 0.04). Next to them we put small Qwen models (0.5B to 1.7B, two prompts each). The two smallest are about as good as one human (AUC 74–77 against 73) and correlate 0.66 with each other. AUC, mean over 20 shuffles, with 95% intervals:

| **Panel** | **Binned Dawid–Skene** | **Mean z-score** | **FUSE logistic** | **FUSE minus binned D&S** |
|---|---|---|---|---|
| 10 humans | 96.5 | 96.5 | 96.5 | 0.0 |
| 10 humans + 4 tiny LLMs (29%) | 91.1 | 95.9 | 96.7 | +5.6 [+4.1, +7.1] |
| 10 humans + 8 small LLMs (44%) | 93.8 | 96.3 | 96.4 | +2.7 [+1.7, +3.9] |
| 5 humans | 92.1 | 92.2 | 92.1 | 0.0 |
| 5 humans + 4 tiny LLMs (44%) | 84.8 | 92.3 | 92.1 | +7.3 [+3.4, +10.7] |
| 3 humans + 4 tiny LLMs (57%) | 82.3 | 89.1 | 83.6 | +1.3 [−2.0, +9.0] |

This is the first real panel where FUSE beats Dawid–Skene with an interval that excludes zero, and it also beats Dawid–Skene followed by the same logistic step. The mechanism is the one the simulation predicted: Dawid–Skene reads the block's shared errors as signal. But the gain is robustness, not added value. With 5 or 10 humans, no method does better with the block than without it, and the plain average of z-scores is within a point of FUSE. With 3 humans the block does add information, and the z-score average uses it best (89.1, against 87.5 for the humans alone) while FUSE falls behind. So far this is one task and one model family.

## Finding the block without labels

Collapsing a correlated block into one rater before aggregation helps every method. The hard part is finding the block without labels: two raters can agree because both are accurate or because they share errors. Clustering on plain correlation cannot tell these apart, and it also merged accurate raters (fact-checking groups: 90.9 → 79.1).

Our detector relies on one property. If raters err independently, the correlation between two raters is the product of their individual accuracies, so the correlation matrix is rank one. We fit each rater’s accuracy from all pairs by least trimmed squares, ignoring the 30% of pairs that fit worst, so that a minority block cannot pull the fit. The correlation left over after the fit is high only for pairs that share errors. Raters whose leftover correlation is above a threshold (0.4) are averaged into one column, and any aggregator then runs on the reduced panel. On RTE with 5 humans and 4 tiny Qwen columns, it finds exactly the 4 Qwen columns, and Dawid–Skene rises from 85.0 to 93.7. When there is no block, it merges nothing.

**Prior work.** Jaffe et al. (AISTATS 2016) proposed the same idea for binary classifiers: find groups of conditionally dependent classifiers without labels, then aggregate within and across groups. Traganitis & Giannakis (2022) and CARE (2026) are related. We implemented Jaffe’s algorithm and ran it on the same 27 settings, with Dawid–Skene and the logistic step after each detector (AUC):

| **AUC (Dawid–Skene → logistic after the detector)** | **No collapsing** | **Ours** | **Jaffe et al. 2016** |
|---|---|---|---|
| Simulation, 40% weak block | 59.9 | 95.6 | 94.2 |
| Simulation, 40% weak block, weaker shared noise (ρ = 0.3) | 76.5 | 76.5 | 95.4 |
| Simulation, 20 near-chance raters + 2 experts | 91.8 | 91.8 | 70.2 |
| RTE, 5 humans + 4 tiny LLMs | 85.0 | 93.7 | 81.2 |
| RTE, 10 humans + 8 small Qwen | 94.8 | 97.4 | 94.9 |
| Fact-checking, political groups | 90.6 | 90.6 | 90.7 |
| Mean over all 27 settings | 86.7 | 89.3 | 88.2 |
| Settings more than 1 point below no collapsing |  | 0 | 2 |

Ours is better on average and never costs more than a point. Jaffe’s method always forms at least one group, so it sometimes merges raters that are not related (20 near-chance raters plus 2 experts; RTE with 5 humans and 4 tiny LLMs, where it merged only one pair of columns). It does catch weak blocks that ours misses (shared noise ρ = 0.3). Limits: no confidence intervals yet, the threshold is hand-picked, and we have not compared with merging by known model family.

## Where this leaves FUSE

Compared fairly with plain Dawid–Skene, order-free FUSE is better on mixed panels of humans and LLM raters: it wins on every such panel we built and ties on humans alone. Its advantage is robustness to a block of raters who share errors. Two caveats: a plain z-score average is close and sometimes better, and Dawid–Skene matches or beats FUSE once our detector collapses the block. So the open question is how aggregators should handle raters who share errors, and FUSE is a strong label-free answer to compare against. That question matters most in mixed panels of humans and LLMs.

## Proposed direction

We recommend option A and would like your view on all three.

**A. Change the thesis question (recommended).** When a panel mixes human annotators with LLM raters, the LLMs tend to share errors. When do label-free aggregators (majority vote, mean, Dawid–Skene, FUSE) break because of this, and how can the dependence be detected and corrected without labels? This setting is common now, because LLM labels are cheap and are added to small human panels. On RTE with 3 humans plus 4 tiny LLMs, the z-score average reaches 89.1 (the humans alone 87.5) while Dawid–Skene falls to 82.3: the same models help or hurt depending on the aggregator. FUSE stays as one of the compared methods. The detector is blind to which raters are LLMs, and we will compare it with merging by known model family. We would keep the focus on binary tasks.

**B. Make the detector the project.** Build a rule that catches weak blocks, as Jaffe’s method does, and merges nothing when there is no block, as ours does, for example a threshold chosen by stability or a statistical test on the leftover correlation. This is a cleaner methods contribution but riskier: with two experts among near-chance raters, agreement from accuracy and agreement from shared errors look the same without labels, so some cases cannot be solved.

**C. Test the paper itself.** Run the detector on FUSE’s 12 Best-of-N settings and check whether its wins there also come from blocks of correlated verifiers. MATH500-8B already points that way: 9 of its 16 reward models are near-random and correlated with each other (see Paper reproduction). This can be done inside A.

## Next steps

- First: compare the detector with simply merging raters by known model family. When we know which raters are LLMs, this is the obvious baseline, and we have not run it yet.
- Add confidence intervals to the detector results and choose its threshold without labels.
- Find 2–3 more datasets with item text, several human labels per item, and gold that does not come from the raters. Add LLM raters from different families (Qwen, Llama, Gemma, Mistral), so that blocks arise naturally rather than from one model run with two prompts.
- Test Traganitis & Giannakis (2022) as a second baseline detector.
- Optional: run the detector on the paper’s 12 Best-of-N settings (option C), and Stage 2.

## Questions for you

- Are you OK with moving the thesis from “FUSE on human annotators” to label-free aggregation in mixed panels of humans and LLM raters, where some raters share errors?
- Is building on Jaffe et al. (2016), with our detector as an improvement and a systematic evaluation on real mixed panels, enough of a contribution for the thesis?
- Is Stage 2 (training a model on the aggregated labels) still required, or can it become optional?
- Which direction do you prefer: A, B or C (see Proposed direction)?
