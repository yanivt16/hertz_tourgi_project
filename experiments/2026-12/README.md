# December 2026 checks

Six small, self-contained checks run between 9 and 13 December 2026. Each folder holds the
script and the output it printed (`output.txt`). The write-up for the mentor is in the Google
Doc (update of 9 December, and the Experiments tab). A summary of every experiment is in
[docs/results_overview.md](../../docs/results_overview.md), and the datasets are described in
[docs/datasets.md](../../docs/datasets.md).

The scripts take the path of this repository as their first argument and import `fuse` from
`src/`. They need numpy, scipy, pandas and scikit-learn.

| Folder | Question | Answer in one line |
|---|---|---|
| `order_check/` | Is FUSE's dependence on the column order a bug in our code? | No. Our statistic equals equation 4 as printed, to 10 decimals, and equation 4 itself changes with the order. |
| `dataset_first_look/` | What do the outside datasets look like? | SummEval: no group, all methods within a point. Also a first pass over LLMJudge and Törnberg. |
| `llmjudge_check/` | Do natural families of LLM judges hurt label-free aggregation? | Dawid–Skene 78.7, detector + Dawid–Skene 79.9, mean z-score 80.4, order-free FUSE 80.6. |
| `tornberg_check/` | Do local LLMs help next to crowd workers, and which aggregator uses them best? | Strong LLMs add about 2.5 points for every method. With tiny LLMs the mean z-score falls to 84.1 and Dawid–Skene stays at 94.4. |
| `detector_collapse_check/` | Why did detector + Dawid–Skene collapse with 3 humans + tiny LLMs? | The humans are a minority, the fit takes their agreement for a shared mistake and merges them (14 of 20 draws). |
| `regret_table/` | How far is each method from the best one, panel by panel? | Worst gap: order-free FUSE 4.9, Dawid–Skene 7.5, mean z-score 16.4 (23 panels, 5 datasets, chosen after the fact). |

## Data

The third-party data is not in this repository. Download it and pass its folder to the script.

- **LLMJudge** (MIT licence): from `llm4eval/LLMJudge-benchmark` on GitHub. `llmjudge_check/run.py`
  expects a folder with `qrels/test_qrel_idx.txt` and the 33 submitted judgement files as
  `scores/*.txt`.
- **Törnberg**: from `cssmodels/llm` on GitHub. `tornberg_check/` expects `data/MTURK.csv`,
  `data/US_sample_tweets.csv` and `data/experts.csv` next to the scripts.
- **SummEval with LLM scores**: from the AltTest release (`summeval__human_annotations.json` and
  `summeval__llm_annotations.json`). `dataset_first_look/look.py` expects them under `alt/` in
  the folder given as its second argument, with the LLMJudge files and a `torn/` folder beside
  them (see the paths at the top of the script).

Our own LLM scores for the Törnberg tweets are in `tornberg_check/llm_scores/`: one CSV per
model and prompt, with the tweet id and the score, and no tweet text.

## Running

```
python order_check/check.py REPO
python llmjudge_check/run.py REPO LLMJUDGE_DATA
python tornberg_check/label_tornberg_local.py REPO --model mlx-community/Qwen3-8B-4bit --prompt dem
python tornberg_check/run.py REPO
python detector_collapse_check/check.py REPO tornberg_check
python detector_collapse_check/fit_check.py REPO tornberg_check llmjudge_check
python regret_table/regret.py
```

`label_tornberg_local.py` needs Apple MLX (`mlx_lm`) and the model weights. The other scripts
read the saved scores. `detector_collapse_check/humans_u.py` must be run from inside its folder.

## Caveats

- Nobody would use a 0.5B model as a rater, so the "noise" case on Törnberg is somewhat
  artificial. The tweets are from 2020, so the LLMs may have seen them.
- The warning sign for the detector (a fitted quality at the ceiling) was found after the
  failure and flags one kind of panel on one dataset. It has not been checked on RTE, DICES or
  the simulations.
- The regret table is a description, not a test.
