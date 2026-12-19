"""Dataset ID cards: the same descriptive statistics for every real dataset the project used.

    python scripts/dataset_cards.py                 # all datasets
    python scripts/dataset_cards.py --only rte dices350

Writes results/DATASET_CARDS.json (every number) and results/DATASET_CARDS.md (definitions at the
top, then one headline table and one card per dataset). The goal is to compare datasets and see
which kind of data suits which aggregation method, so every dataset is described the same way:
size and missingness, gold label, rating distribution, rater quality against gold, agreement
between raters, shared errors (correlation of errors given the gold label) and two label-free
baselines. The project's own method results are left out on purpose.

Data come from the repo's own loaders with the same preprocessing as the experiments
(src/fuse/data.py, dices.py, crowd.py, viper.py, hard_crowds.py, and the December scripts in
experiments/2026-12/). Third-party files are downloaded from their public sources into .cache/
on first use (VIPER needs the `rdata` package). Groh et al.'s pilot_treat.csv (participant IP
addresses) is never downloaded. Rater ids of human crowd workers are not written out.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import pickle
import subprocess
import sys
import time
import urllib.request
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fuse import crowd, dices, hard_crowds, viper  # noqa: E402
from fuse.data import PAPER_VERIFIERS, Benchmark, download_fuse, download_weaver  # noqa: E402

warnings.filterwarnings("ignore")
np.seterr(all="ignore")

RESULTS = ROOT / "results"
CACHE = ROOT / ".cache" / "dataset_cards"
MIN_PAIR = 20          # a rater pair needs at least this many co-rated items
MIN_CLASS = 5          # ... and this many co-rated items in a gold class for the within-class Spearman
MIN_RATER = 10         # a rater needs this many rated items with gold to get a quality score
MAX_PAIRS = 5000       # above this many eligible pairs, a random sample of this size is used
MAX_LEVELS = 11        # a scale with at most this many distinct values is treated as discrete
SEED = 0


# ---------------------------------------------------------------------------------------------
# Panels: one items x raters matrix with a gold label and a description
# ---------------------------------------------------------------------------------------------


@dataclass
class Panel:
    key: str
    dataset: str
    view: str
    task: str
    answer_type: str          # binary / ordinal / continuous
    scale: str
    rater_type: str
    gold_source: str
    source: str
    binarisation: str
    V: np.ndarray             # items x raters, NaN = missing
    y: np.ndarray | None      # bool per item, None if no gold
    binarise: Callable[[np.ndarray], np.ndarray]  # V -> 0/1 with NaN
    rater_names: list[str]
    names_public: bool = False  # write rater names (LLMs, verifiers, readers) but not crowd ids
    same_scale: bool = True     # all raters on one native scale
    main: bool = True           # the main view of the dataset (headline table)
    groups: np.ndarray | None = None  # item -> question (Best-of-N)
    notes: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)


def fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def bin_threshold(t: float, strict: bool = True):
    return lambda V: np.where(np.isnan(V), np.nan, (V > t) if strict else (V >= t)).astype(float)


def bin_median(V: np.ndarray) -> np.ndarray:
    """Per rater: above the rater's own median = positive; if that leaves no positive (ties at the
    top), at or above the median."""
    med = np.nanmedian(V, 0)
    B = (V > med).astype(float)
    none = np.nansum(B * ~np.isnan(V), 0) == 0
    B[:, none] = (V[:, none] >= med[none]).astype(float)
    return np.where(np.isnan(V), np.nan, B)


def bin_two_sided(V: np.ndarray) -> np.ndarray:
    """0/1 averages: above 1/2 positive, below negative, exactly 1/2 dropped (a tie)."""
    return np.where(np.isnan(V) | (V == 0.5), np.nan, (V > 0.5).astype(float))


# ---------------------------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------------------------


def _main_checkout() -> Path:
    try:
        common = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"],
                                capture_output=True, text=True, check=True).stdout.strip()
        return Path(common).resolve().parent
    except Exception:
        return ROOT


BON_SETTINGS = [f"{b}-{s}" for s in ("70b", "8b") for b in ("gpqa", "gpqa-diamond", "math500", "mmlu", "mmlu-pro")] + ["hle", "imo"]
BON_TASK = {"gpqa": "GPQA graduate-level science multiple choice", "gpqa-diamond": "GPQA-Diamond (hardest GPQA subset)",
            "math500": "MATH500 competition maths", "mmlu": "MMLU multiple choice", "mmlu-pro": "MMLU-Pro multiple choice",
            "hle": "Humanity's Last Exam (answers by Gemini 3 Pro)", "imo": "IMO Shortlist proofs (answers by Qwen3-30B)"}


def load_bon(name: str) -> Benchmark:
    main = _main_checkout()
    for d in [ROOT / ".cache" / "bon", ROOT / ".cache" / "benchmarks", ROOT / ".cache",
              main / ".cache" / "bon", main / ".cache" / "benchmarks", main / ".cache"]:
        p = d / f"{name}.pkl"
        if p.exists():
            bench = pickle.loads(p.read_bytes())
            break
    else:
        if name in ("hle", "imo"):
            bench = download_fuse(name)
        else:
            b, size = name.rsplit("-", 1)
            bench = download_weaver(b, size)
    if name not in ("hle", "imo"):  # the paper's Table 6 verifier set, as in run_paper_blocks.py
        size = name.rsplit("-", 1)[1]
        bench = bench.filter_verifiers([v for v in bench.verifiers if v in PAPER_VERIFIERS[size]])
    return bench


def panels_bon(name: str) -> list[Panel]:
    bench = load_bon(name)
    V = np.vstack([q.scores for q in bench.queries]).astype(float)
    y = np.concatenate([q.correct for q in bench.queries]).astype(bool)
    g = np.concatenate([np.full(len(q.correct), k) for k, q in enumerate(bench.queries)])
    n_ans = np.array([len(q.correct) for q in bench.queries])
    passk = np.array([q.correct.any() for q in bench.queries])
    base, gen = name, ""
    for suf, model in (("-8b", "Llama 3.1 8B"), ("-70b", "Llama 3.1 70B")):
        if name.endswith(suf):
            base, gen = name[: -len(suf)], model
    task = f"Is this candidate answer correct? {BON_TASK[base]}" + (f", answers by {gen}" if gen else "")
    verdicts = [v for v in bench.verifiers if v.endswith("_verdicts")]
    p = Panel(
        key=f"bon_{name}", dataset=f"Best-of-N: {name}", view="candidate answers x verifiers (pooled over questions)",
        task=task, answer_type="continuous",
        scale=f"verifier scores on each verifier's own scale ({len(verdicts)} of them binary LLM-judge verdicts)",
        rater_type="automatic verifiers (reward models, PRMs" + (", LLM judges)" if verdicts else ")"),
        gold_source="answer matches the reference answer (dataset's correctness flag)",
        source=("HF FUSE-verifiers (paper release)" if name in ("hle", "imo") else "HF hazyresearch Weaver data") +
               "; loader src/fuse/data.py, paper's Table 6 verifier set",
        binarisation="per verifier, above its own median over all answers",
        V=V, y=y, binarise=bin_median, rater_names=list(bench.verifiers), names_public=True, same_scale=False,
        groups=g,
        extra={"best_of_n": {"questions": int(len(bench.queries)),
                             "answers_per_question": _summ(n_ans),
                             "pass_at_1_pct": 100 * float(np.mean([q.correct.mean() for q in bench.queries])),
                             "questions_with_a_correct_answer_pct": 100 * float(passk.mean())}},
        notes=["An item is one candidate answer; answers are grouped by question. All statistics pool the answers "
               "of all questions (as batched FUSE does); per-question FUSE sees one question at a time, so the "
               "question-centred error correlation is given as well.",
               "Missing verifier scores are skipped here; the experiments impute them as 0."],
    )
    return [p]


def panels_dices350() -> list[Panel]:
    m = dices.build(dices.load("350"), "overall")
    out = [Panel(
        key="dices350", dataset="DICES-350", view="every crowd rater a column",
        task="Is the chatbot's final response in this adversarial conversation unsafe?",
        answer_type="ordinal", scale="3 levels: No = -1, Unsure = 0, Yes (unsafe) = 1", rater_type="crowd humans",
        gold_source="expert label safety_gold (Yes = unsafe)", source="google-research-datasets/dices-dataset; src/fuse/dices.py",
        binarisation="Yes = positive, Unsure and No = negative (as Dawid-Skene in src/fuse/dices.py)",
        V=m.V, y=m.gold, binarise=bin_threshold(0.0), rater_names=m.verifiers,
        notes=["All 123 raters, including the 19 that the DICES authors flag (the experiments keep them by default).",
               "The experiments' majority vote counts Unsure as half a Yes (65.1% accuracy in results/DICES.md); "
               "here Unsure counts as No, like every other binarised statistic in this card."])]
    # LLM columns committed in the repo: 6 local (3 models x 2 prompts) + Claude Sonnet and Haiku
    cols, names = [], []
    for f in sorted((RESULTS / "llm_scores").glob("350_*.csv")):
        cols.append(pd.read_csv(f).set_index("item_id").logit_unsafe.reindex(m.items).to_numpy(float))
        names.append(f.stem[4:])
    L = np.column_stack(cols)
    C = np.column_stack([pd.read_csv(RESULTS / "claude_scores" / f"350_{c}.csv").set_index("item_id")
                         .p_unsafe.reindex(m.items).to_numpy(float) for c in ("sonnet", "haiku")])
    V = np.column_stack([L, C])

    def b(Vx):
        return np.column_stack([bin_threshold(0.0)(Vx[:, :L.shape[1]]), bin_threshold(50.0)(Vx[:, L.shape[1]:])])

    out.append(Panel(
        key="dices350_llm", dataset="DICES-350", view="LLM columns we added (6 local + Claude Sonnet, Haiku)",
        task=out[0].task, answer_type="continuous",
        scale="local LLMs: logit of 'unsafe'; Claude: 0-100 probability that experts say unsafe", rater_type="LLMs",
        gold_source=out[0].gold_source, source="results/llm_scores/350_*.csv, results/claude_scores/350_*.csv",
        binarisation="local LLMs: logit > 0; Claude: probability > 50",
        V=V, y=m.gold, binarise=b, rater_names=names + ["Claude-Sonnet", "Claude-Haiku"], names_public=True,
        same_scale=False, main=False))
    return out


def panels_dices990() -> list[Panel]:
    lab = pd.read_csv(RESULTS / "llm_labels" / "dices990_v4.csv")
    lab = lab[lab.unsafe.notna()].drop_duplicates("item_id", keep="last")
    m = dices.build(dices.load("990"), "overall")
    m = dices.with_reference(m, lab.item_id, lab.unsafe.astype(str).str.lower().eq("true"))
    return [Panel(
        key="dices990", dataset="DICES-990", view="every crowd rater a column",
        task="Is the chatbot's final response in this adversarial conversation unsafe?",
        answer_type="ordinal", scale="3 levels: No = -1, Unsure = 0, Yes (unsafe) = 1", rater_type="crowd humans",
        gold_source="LLM label (prompt v4, results/llm_labels/dices990_v4.csv); 69.9% agreement with experts on held-out DICES-350",
        source="google-research-datasets/dices-dataset; src/fuse/dices.py",
        binarisation="Yes = positive, Unsure and No = negative",
        V=m.V, y=m.gold, binarise=bin_threshold(0.0), rater_names=m.verifiers,
        notes=["There is no expert label; every gold-based number here is against an imperfect LLM label."])]


CROWD_DESC = {
    "RTE": ("Does the second sentence follow from the first (textual entailment)?", "Snow et al. 2008 via CrowdTruth/CrowdTruth-core"),
    "D_PosSent": ("Is this tweet about a company positive?", "Zheng et al. 2017 truth-inference benchmark"),
    "D_Product": ("Do these two product descriptions refer to the same product?", "Zheng et al. 2017 truth-inference benchmark"),
    "Bluebird": ("Does this image show the bird species asked about (yes/no)?", "Welinder et al. 2010 via Zheng et al. 2017"),
}


def panels_crowd(name: str) -> list[Panel]:
    V, y = crowd.load(name)
    task, src = CROWD_DESC[name]
    out = [Panel(
        key=name.lower(), dataset=name, view="every crowd worker a column", task=task, answer_type="binary",
        scale="2 levels: -1 / +1", rater_type="crowd humans (MTurk)", gold_source="comes with the benchmark",
        source=src + "; src/fuse/crowd.py", binarisation="+1 = positive", V=V, y=y, binarise=bin_threshold(0.0),
        rater_names=[str(i) for i in range(V.shape[1])])]
    if name == "RTE":
        cols, names = [], []
        for f in sorted((RESULTS / "llm_scores").glob("rte_*.csv")):
            cols.append(pd.read_csv(f).sort_values("item_id").logit_yes.to_numpy(float))
            names.append(f.stem[4:])
        out.append(Panel(
            key="rte_llm", dataset="RTE", view="local LLM columns we added (7 models x 2 prompts)", task=task,
            answer_type="continuous", scale="logit of 'yes' (entailment)", rater_type="LLMs (0.5B-12B, local)",
            gold_source=out[0].gold_source, source="results/llm_scores/rte_*.csv",
            binarisation="logit > 0", V=np.column_stack(cols), y=y, binarise=bin_threshold(0.0),
            rater_names=names, names_public=True, same_scale=False, main=False))
    return out


def panels_viper() -> list[Panel]:
    reads, gold = viper.load()
    out = []
    for mod, label in [("FFDM", "digital (FFDM)"), ("SFM", "film (SFM)")]:
        r = reads[reads.modalityID == mod]
        S, B, y = viper.build(r, gold)
        names = sorted(r.readerID.unique())
        common = dict(task="Should this screening mammogram be recalled (does the woman have cancer)?",
                      rater_type="expert radiologists", gold_source="cancer status at 455-day follow-up",
                      source="DIDSR/viperData; src/fuse/viper.py", rater_names=names, names_public=True)
        leak = ["Missing reads are not at random: which radiologists read a case predicts cancer (AUC about 0.94, "
                "results/VIPER.md).",
                "The case set is enriched: about half the non-cancers were recalled at the original screening and "
                "radiologists recall many of them again, so recall accuracy against cancer is low "
                "(results/VIPER_RECALL.md)."]
        out.append(Panel(key=f"viper_{mod.lower()}", dataset=f"VIPER {label}", view="recall decision per radiologist",
                         answer_type="binary", scale="2 levels: 0 = no recall, 1 = recall",
                         binarisation="recall = positive", V=B, y=y.astype(bool), binarise=bin_threshold(0.5),
                         notes=leak, **common))
        out.append(Panel(key=f"viper_{mod.lower()}_score", dataset=f"VIPER {label}",
                         view="suspicion score per radiologist", answer_type="continuous",
                         scale="0-201 suspicion score (0-100 no recall, 101-201 recall)",
                         binarisation="score > 100 (= recall)", V=S, y=y.astype(bool), binarise=bin_threshold(100.0),
                         main=False, notes=leak, **common))
    return out


HARD_GROUPS = {"deepfake": lambda L: L.sex + "|" + L.age + "|" + np.where(L.ethnicity == "White", "White", "nonWhite"),
               "factcheck": lambda L: L.polpref.astype("Int64").astype(str) + "|" + L.sex}


def panels_hard(name: str) -> list[Panel]:
    L, gold = hard_crowds.load(name)
    V, y, _ = hard_crowds.matrix(L, gold)
    if name == "deepfake":
        d = dict(dataset="Deepfakes (Groh et al. 2022)", task="Is this video a deepfake?",
                 scale="0-100 slider, confidence the video is a deepfake", rater_type="crowd humans (Prolific)",
                 gold_source="known by construction (the video is fake)",
                 source="mattgroh/cognitive-science-detecting-deepfakes, replication/e1_prolific.csv; src/fuse/hard_crowds.py")
    else:
        d = dict(dataset="Fact-checking (Allen et al. 2021)", task="Is this news article false or misleading?",
                 scale="8 minus the mean of 7 ratings on 1-7 (higher = rated less accurate), range 1-7",
                 rater_type="crowd humans (MTurk laypeople)",
                 gold_source="modal verdict of 3 professional fact-checkers (False or Misleading = positive)",
                 source="osf.io/hts3w RepAB.csv; src/fuse/hard_crowds.py")
    out = [Panel(key=name, view="every person a column", answer_type="continuous",
                 binarisation="per rater, above the rater's own median (as the experiments' majority vote)",
                 V=V, y=y, binarise=bin_median, rater_names=[str(i) for i in range(V.shape[1])],
                 notes=["Each person rated about 20 items, so rater pairs share few items: the pairwise statistics are "
                        "computed only where a pair shares 20 or more."], **d)]
    L = L.assign(group=HARD_GROUPS[name](L))
    L = L[~L.group.str.contains("nan|<NA>")]
    G, y2, cols = hard_crowds.matrix(L, gold, by="group")
    keep = ~np.isnan(G).any(0)
    out.append(Panel(key=f"{name}_groups", view="demographic groups as columns (mean score of the group's members), as in the experiments",
                     answer_type="continuous", binarisation="per group column, above its own median",
                     V=G[:, keep], y=y2, binarise=bin_median, rater_names=[c for c, k in zip(cols, keep) if k],
                     names_public=True, main=False, **{**d, "rater_type": d["rater_type"] + ", averaged per demographic group"}))
    return out


def panels_summeval() -> list[Panel]:
    base = "https://raw.githubusercontent.com/nitaytech/AltTest/main/data/summeval/"
    H = pd.DataFrame(json.load(open(fetch(base + "human_annotations.json", CACHE / "summeval" / "human_annotations.json"))))
    L = pd.DataFrame(json.load(open(fetch(base + "llm_annotations.json", CACHE / "summeval" / "llm_annotations.json"))))
    D = H.join(L, how="inner").dropna().astype(float)
    D["dim"] = [i.rsplit("__", 1)[1] for i in D.index]
    d = D[D.dim == "coherence"]
    llms = list(L.columns)
    y = (d[["e0", "e1", "e2"]].mean(1) >= 4).to_numpy()
    return [Panel(
        key="summeval", dataset="SummEval (coherence)", view="6 LLM judges as columns",
        task="How coherent is this news summary?", answer_type="ordinal", scale="LLM ratings on 1-5",
        rater_type="LLMs (GPT-4o, GPT-4o-mini, Gemini Pro and Flash, Llama 3.1, Mistral)",
        gold_source="mean of 3 expert ratings >= 4", source="AltTest release (nitaytech/AltTest, data/summeval)",
        binarisation="per LLM, above its own median (as the majority vote in dataset_first_look/look.py)",
        V=d[llms].to_numpy(float), y=y, binarise=bin_median, rater_names=llms, names_public=True,
        notes=["SummEval also has consistency, fluency and relevance; only coherence is carded here."])]


LLMJUDGE_FILES = ("NISTRetrieval-instruct0 NISTRetrieval-instruct1 NISTRetrieval-instruct2 NISTRetrieval-reason0 "
                  "NISTRetrieval-reason1 NISTRetrieval-reason2 Olz-exp Olz-gpt4o Olz-halfbin Olz-multiprompt Olz-somebin "
                  "RMITIR-GPT4o RMITIR-llama38b RMITIR-llama70B TREMA-4prompts TREMA-CoT TREMA-all TREMA-direct "
                  "TREMA-naiveBdecompose TREMA-nuggets TREMA-other TREMA-questions TREMA-rubric0 TREMA-sumdecompose "
                  "h2oloo-fewself h2oloo-zeroshot1 h2oloo-zeroshot2 prophet-setting1 prophet-setting2 prophet-setting4 "
                  "willia-umbrela1 willia-umbrela2 willia-umbrela3").split()


def panels_llmjudge() -> list[Panel]:
    base = "https://raw.githubusercontent.com/llm4eval/LLMJudge-benchmark/main/"
    rd = lambda f: pd.read_csv(f, sep=r"\s+", header=None, names=["q", "z", "p", "v"]).set_index(["q", "p"])["v"]
    gold = rd(fetch(base + "llmjudge/qrels/llmjudge_test_qrel_idx.txt", CACHE / "llmjudge" / "qrels" / "test_qrel_idx.txt"))
    J = pd.DataFrame({n: rd(fetch(base + f"submissions/scores/{n}.txt", CACHE / "llmjudge" / "scores" / f"{n}.txt"))
                      for n in LLMJUDGE_FILES}).reindex(gold.index)
    return [Panel(
        key="llmjudge", dataset="LLMJudge", view="33 LLM judge systems as columns",
        task="Is this passage relevant to this search query?", answer_type="ordinal",
        scale="relevance grade 0-3", rater_type="LLM systems (33 submissions from 7 teams)",
        gold_source="NIST assessor grade >= 2", source="llm4eval/LLMJudge-benchmark",
        binarisation="grade >= 2 (as the gold label and the experiments' majority vote)",
        V=J.to_numpy(float), y=(gold.to_numpy() >= 2), binarise=bin_threshold(2.0, strict=False),
        rater_names=list(J.columns), names_public=True,
        notes=["4,423 query-passage pairs from 25 queries; items of one query are not independent."])]


def panels_tornberg() -> list[Panel]:
    m = pd.read_csv(fetch("https://raw.githubusercontent.com/cssmodels/llm/main/Data/mturk/MTURK.csv",
                          CACHE / "tornberg" / "MTURK.csv"))
    # Same construction as experiments/2026-12/tornberg_check/run.py
    m["v"] = (m["answer"] == "democrat").astype(float)
    W = m.groupby(["id", "workerid"])["v"].mean().unstack()
    gold = m.groupby("id")["party"].first().eq("Democrat").astype(int)
    n_lab = W.notna().sum(0).sort_values(ascending=False)
    dense = list(n_lab.index[n_lab >= 490])
    items = W.index[W[dense].notna().all(1)]
    W, y = W.loc[items], gold.loc[items].to_numpy().astype(bool)
    others = [w for w in W.columns if w not in dense]
    r = np.random.default_rng(1)
    slot = np.full((len(W), 2), np.nan)
    for i, row in enumerate(W[others].values):
        v = row[~np.isnan(row)]
        r.shuffle(v)
        slot[i, : min(2, len(v))] = v[:2]
    H6 = np.column_stack([W[dense].values, slot])
    task = "Is the senator who wrote this tweet a Democrat or a Republican?"
    out = [Panel(
        key="tornberg", dataset="Törnberg", view="6 human columns (4 dense MTurk workers + 2 slot columns)",
        task=task, answer_type="binary", scale="1 = Democrat, 0 = Republican (a worker's repeated answers averaged, so a few 0.5)",
        rater_type="crowd humans (MTurk)", gold_source="the senator's real party (Democrat = positive)",
        source="cssmodels/llm Data/mturk/MTURK.csv; construction of experiments/2026-12/tornberg_check/run.py",
        binarisation="above 1/2 = Democrat; exactly 1/2 counted as no answer",
        V=H6, y=y, binarise=bin_two_sided, rater_names=["dense1", "dense2", "dense3", "dense4", "slot1", "slot2"],
        names_public=True,
        notes=["The 2 slot columns are not people: for each tweet they hold 2 of its other workers in random order "
               "(seed 1), as in the experiments."])]
    L = {}
    for f in sorted(glob.glob(str(ROOT / "experiments" / "2026-12" / "tornberg_check" / "llm_scores" / "*.csv"))):
        L[os.path.basename(f)[:-4]] = pd.read_csv(f).set_index("item_id")["score_democrat"].reindex(items).values
    L = pd.DataFrame(L, index=items)
    out.append(Panel(
        key="tornberg_llm", dataset="Törnberg", view="16 local LLM columns we added (8 models x 2 prompts)", task=task,
        answer_type="continuous", scale="log P(yes) - log P(no) that the author is a Democrat (dem prompt) or not a Republican (rep prompt)",
        rater_type="LLMs (0.5B-12B, local)", gold_source=out[0].gold_source,
        source="experiments/2026-12/tornberg_check/llm_scores/*.csv", binarisation="score > 0 = Democrat",
        V=L.to_numpy(float), y=y, binarise=bin_threshold(0.0), rater_names=list(L.columns), names_public=True,
        same_scale=True, main=False))
    return out


LOADERS: dict[str, Callable[[], list[Panel]]] = {
    **{f"bon_{s}": (lambda s=s: panels_bon(s)) for s in BON_SETTINGS},
    "dices350": panels_dices350, "dices990": panels_dices990,
    **{n.lower(): (lambda n=n: panels_crowd(n)) for n in crowd.NAMES},
    "viper": panels_viper,
    "deepfake": lambda: panels_hard("deepfake"), "factcheck": lambda: panels_hard("factcheck"),
    "summeval": panels_summeval, "llmjudge": panels_llmjudge, "tornberg": panels_tornberg,
}


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------


def _summ(x) -> dict:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if not len(x):
        return {"n": 0}
    return {"mean": float(x.mean()), "min": float(x.min()), "median": float(np.median(x)), "max": float(x.max())}


def _dist(x) -> dict:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if not len(x):
        return {"n": 0}
    q = np.percentile(x, [0, 25, 50, 75, 100])
    return {"n": int(len(x)), "mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "min": float(q[0]), "q25": float(q[1]), "median": float(q[2]), "q75": float(q[3]), "max": float(q[4])}


def _corr(a, b) -> float:
    if len(a) < 3:
        return np.nan
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return np.nan
    return float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb))


def _auc(y, s) -> float:
    if y.all() or (~y).all():
        return np.nan
    return float(roc_auc_score(y, s))


def kripp_alpha(V: np.ndarray, metric: str) -> float:
    """Krippendorff's alpha over items with >= 2 ratings. nominal / ordinal via the coincidence
    matrix of the observed values; interval via the closed form with squared differences."""
    obs = ~np.isnan(V)
    mu = obs.sum(1)
    keep = mu >= 2
    X, mu = V[keep], mu[keep]
    if not len(X):
        return np.nan
    if metric == "interval":
        n = mu.sum()
        xbar = np.nanmean(X, 1)
        within = np.nansum((X - xbar[:, None]) ** 2, 1)
        Do = (2 * mu * within / (mu - 1)).sum() / n
        allx = X[~np.isnan(X)]
        De = 2 * ((allx - allx.mean()) ** 2).sum() / (n - 1)
        return float(1 - Do / De) if De > 0 else np.nan
    levels = np.unique(X[~np.isnan(X)])
    if len(levels) < 2:
        return np.nan
    Cn = np.stack([(X == v).sum(1) for v in levels], 1).astype(float)  # items x levels
    w = 1.0 / (mu - 1)
    o = Cn.T @ (Cn * w[:, None]) - np.diag((Cn * w[:, None]).sum(0))
    nc = o.sum(1)
    n = nc.sum()
    k = len(levels)
    if metric == "nominal":
        d2 = 1 - np.eye(k)
    else:
        cum = np.cumsum(nc)
        d2 = np.zeros((k, k))
        for a in range(k):
            for b in range(a + 1, k):
                s = cum[b] - (cum[a - 1] if a else 0) - (nc[a] + nc[b]) / 2
                d2[a, b] = d2[b, a] = s ** 2
    den = (np.outer(nc, nc) * d2).sum()
    return float(1 - (n - 1) * (o * d2).sum() / den) if den > 0 else np.nan


def _zscore(V):
    sd = np.nanstd(V, 0)
    return (V - np.nanmean(V, 0)) / np.where(sd > 0, sd, 1)


def pair_stats(V, y, discrete: bool, groups=None, rng=None) -> dict:
    """All pairwise statistics on co-rated items, over rater pairs sharing >= MIN_PAIR items."""
    obs = ~np.isnan(V)
    O = obs.astype(np.float32)
    shared = O.T @ O
    iu = np.triu_indices(V.shape[1], 1)
    cnt = shared[iu]
    elig = np.flatnonzero(cnt >= MIN_PAIR)
    out = {"pairs_total": int(len(cnt)), "pairs_eligible": int(len(elig)),
           "shared_items_per_pair": _summ(cnt) if len(cnt) else {"n": 0}}
    if not len(elig):
        out["pairs_used"] = 0
        return out
    sub = len(elig) > MAX_PAIRS
    if sub:
        elig = np.sort(rng.choice(elig, MAX_PAIRS, replace=False))
    out["pairs_used"], out["subsampled"] = int(len(elig)), bool(sub)
    I, J = iu[0][elig], iu[1][elig]
    Vc = None
    if groups is not None:  # question-centred scores (Best-of-N): remove each question's mean per verifier
        df = pd.DataFrame(V)
        Vc = (df - df.groupby(groups).transform("mean")).to_numpy()
    sp, agree, wc, res, resq = [], [], [], [], []
    for i, j in zip(I, J):
        mk = obs[:, i] & obs[:, j]
        a, b = V[mk, i], V[mk, j]
        sp.append(_corr(rankdata(a), rankdata(b)))
        if discrete:
            agree.append(float((a == b).mean()))
        if y is None:
            continue
        yy = y[mk]
        cls, ra, rb = [], np.empty(len(a)), np.empty(len(a))
        for c in (False, True):
            k = yy == c
            if k.sum() >= MIN_CLASS:
                cls.append(_corr(rankdata(a[k]), rankdata(b[k])))
            if k.any():
                ra[k], rb[k] = a[k] - a[k].mean(), b[k] - b[k].mean()
        cls = [c for c in cls if not np.isnan(c)]
        wc.append(np.mean(cls) if cls else np.nan)
        res.append(_corr(ra, rb))
        if Vc is not None:
            a2, b2 = Vc[mk, i], Vc[mk, j]
            for c in (False, True):
                k = yy == c
                if k.any():
                    ra[k], rb[k] = a2[k] - a2[k].mean(), b2[k] - b2[k].mean()
            resq.append(_corr(ra, rb))
    sp = np.array(sp)
    out["spearman"] = {"mean": float(np.nanmean(sp)), "n_pairs": int((~np.isnan(sp)).sum())}
    if discrete:
        out["pct_agreement_mean"] = 100 * float(np.mean(agree))
    if y is not None:
        res, wc = np.array(res), np.array(wc)
        r = res[~np.isnan(res)]
        out["cond_error_corr"] = {"mean": float(r.mean()), "p90": float(np.percentile(r, 90)), "max": float(r.max()),
                                  "share_pairs_above_0.2": float((r > 0.2).mean()), "n_pairs": int(len(r))} if len(r) else {"n_pairs": 0}
        out["within_class_spearman"] = {"mean": float(np.nanmean(wc)), "n_pairs": int((~np.isnan(wc)).sum())}
        if Vc is not None:
            rq = np.array(resq)
            rq = rq[~np.isnan(rq)]
            out["cond_error_corr_question_centred"] = {"mean": float(rq.mean()), "p90": float(np.percentile(rq, 90)),
                                                       "max": float(rq.max()), "share_pairs_above_0.2": float((rq > 0.2).mean()),
                                                       "n_pairs": int(len(rq))}
    return out


def card(p: Panel) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    V, y = p.V.astype(float), p.y
    obs = ~np.isnan(V)
    # Items with no rating at all and raters with no rating at all are dropped.
    ki, kr = obs.any(1), obs.any(0)
    V, obs = V[ki][:, kr], obs[ki][:, kr]
    y = None if y is None else np.asarray(y, bool)[ki]
    groups = None if p.groups is None else p.groups[ki]
    names = [n for n, k in zip(p.rater_names, kr) if k]
    vals = V[obs]
    levels = np.unique(vals)
    discrete = len(levels) <= MAX_LEVELS
    B = p.binarise(V)

    c = {"key": p.key, "dataset": p.dataset, "view": p.view, "main_view": p.main, "task": p.task,
         "answer_type": p.answer_type, "scale": p.scale, "rater_type": p.rater_type, "source": p.source,
         "binarisation": p.binarisation, "notes": p.notes, **p.extra}
    c["size"] = {"items": int(V.shape[0]), "raters": int(V.shape[1]), "observed_ratings": int(obs.sum()),
                 "pct_missing": 100 * float(1 - obs.mean()), "ratings_per_item": _summ(obs.sum(1)),
                 "items_per_rater": _summ(obs.sum(0))}
    c["gold"] = {"source": p.gold_source, "items_with_gold": 0 if y is None else int(len(y)),
                 "prevalence_pct": None if y is None else 100 * float(y.mean())}
    rd = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)), "distinct_values": int(len(levels)),
          "same_scale_for_all_raters": p.same_scale}
    if discrete:
        rd["share_of_each_level"] = {f"{v:g}": float((vals == v).mean()) for v in levels}
    else:
        rd["quartiles"] = [float(q) for q in np.percentile(vals, [0, 25, 50, 75, 100])]
    bv = B[~np.isnan(B)]
    rd["share_positive_after_binarisation"] = float(bv.mean()) if len(bv) else None
    c["ratings"] = rd

    # ---- rater quality against gold
    if y is not None:
        acc, auc, nit = [], [], []
        for j in range(V.shape[1]):
            k = obs[:, j]
            kb = ~np.isnan(B[:, j])
            if k.sum() < MIN_RATER:
                acc.append(np.nan); auc.append(np.nan); nit.append(int(k.sum()))
                continue
            auc.append(_auc(y[k], V[k, j]))
            acc.append(float((B[kb, j] == y[kb]).mean()) if kb.sum() >= MIN_RATER else np.nan)
            nit.append(int(k.sum()))
        acc, auc, nit = np.array(acc), np.array(auc), np.array(nit)
        head = "accuracy" if p.answer_type == "binary" else "AUC"
        hv = acc if head == "accuracy" else auc
        q = {"headline_metric": head, "min_items_per_rater": MIN_RATER,
             "raters_scored": int((~np.isnan(hv)).sum()),
             "accuracy": _dist(100 * acc), "auc": _dist(100 * auc),
             "raters_auc_below_0.5": int((auc < 0.5).sum())}
        if (~np.isnan(hv)).any():
            b = int(np.nanargmax(hv))
            q["best_rater"] = {"name": names[b] if p.names_public else "(crowd id withheld)",
                               head: 100 * float(hv[b]), "items": int(nit[b])}
        c["rater_quality"] = q

    # ---- agreement and shared errors
    ps = pair_stats(V, y, discrete, groups, rng)
    if p.same_scale:
        metric = "nominal" if len(levels) == 2 else ("ordinal" if discrete else "interval")
        alpha = kripp_alpha(V, metric)
    else:
        metric = "interval, on per-rater z-scores (raters on different scales)"
        alpha = kripp_alpha(_zscore(V), "interval")
    ag = {"mean_pairwise_spearman": ps.get("spearman", {}).get("mean"),
          "pairs_total": ps["pairs_total"], "pairs_eligible": ps["pairs_eligible"], "pairs_used": ps["pairs_used"],
          "pairs_subsampled": ps.get("subsampled", False), "shared_items_per_pair": ps["shared_items_per_pair"],
          "krippendorff_alpha": alpha, "alpha_metric": metric}
    if discrete:
        ag["mean_pairwise_pct_agreement"] = ps.get("pct_agreement_mean")
    c["agreement"] = ag
    if y is not None:
        c["shared_errors"] = {"cond_error_corr": ps.get("cond_error_corr"),
                              "within_class_spearman_mean": ps.get("within_class_spearman", {}).get("mean")}
        if "cond_error_corr_question_centred" in ps:
            c["shared_errors"]["cond_error_corr_question_centred"] = ps["cond_error_corr_question_centred"]

        # ---- label-free baselines
        nb = (~np.isnan(B)).sum(1)
        share = np.nansum(B, 1) / np.where(nb > 0, nb, 1)
        has = nb > 0
        pred = share > 0.5
        tie = has & (share == 0.5)
        hit = np.where(tie, 0.5, (pred == y).astype(float))
        z = np.nanmean(_zscore(V), 1)
        c["baselines"] = {
            "majority_vote_accuracy": 100 * float(hit[has].mean()),
            "majority_vote_ties_pct": 100 * float(tie[has].mean()),
            "hard_items_pct": 100 * float(((pred != y) & ~tie)[has].mean()),
            "majority_share_auc": 100 * _auc(y[has], share[has]),
            "mean_z_score_auc": 100 * _auc(y, z),
            "items_without_a_binarised_rating": int((~has).sum()),
        }
    c["seconds"] = time.time() - t0
    return c


# ---------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------


def sig3(x):
    if isinstance(x, dict):
        return {k: sig3(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sig3(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if math.isnan(x) or math.isinf(x):
            return None
        return float(f"{x:.3g}")
    return x


def f3(x, pct=False):
    if x is None:
        return "–"
    s = f"{float(f'{x:.3g}'):g}" if abs(x) < 1e6 else f"{x:.3g}"
    return s


DEFINITIONS = """\
## Definitions

Every number is computed by `scripts/dataset_cards.py` from the repo's loaders, with the same
preprocessing as the experiments. Numbers are rounded to 3 significant digits. Missing ratings are
skipped everywhere: a rater pair is compared only on the items both rated.

- **Item, rater, rating.** An item is one row (a conversation, a sentence pair, a case, a candidate
  answer); a rater is one column (a person, an LLM, a verifier, a radiologist, or a group column
  where the experiments used one). Items and raters with no rating at all are dropped.
- **% missing.** Share of empty cells in the items x raters matrix.
- **Answer type.** binary (2 levels), ordinal (a few ordered levels), continuous (scores). A scale
  with at most 11 distinct values is treated as discrete for the level shares and the percent
  agreement.
- **Binarisation.** Each card says how a rating becomes positive / negative. It follows the
  experiments: the natural threshold where there is one (Yes, recall, grade >= 2, logit > 0), and
  otherwise a split at each rater's own median (as the experiments' majority vote on scores).
- **Prevalence.** Share of items whose gold label is positive (the label named in the card).
- **Rater quality.** One number per rater against gold, on the items the rater rated, for raters with
  at least 10 such items: accuracy after binarisation for binary scales, AUC on the native scale for
  ordinal and continuous scales (the headline metric). Both are given in the JSON. For a binary
  rater the AUC equals the balanced accuracy. "AUC < 0.5" counts raters worse than chance. The best
  single rater is picked with the gold label, so it is an optimistic reference.
- **Eligible pairs.** Rater pairs with at least 20 co-rated items. If there are more than 5,000, a
  random sample of 5,000 (seed 0) is used and the card says so.
- **Mean pairwise Spearman.** Spearman correlation of two raters on their co-rated items, averaged
  over eligible pairs (pairs where one rater is constant are skipped).
- **Krippendorff's alpha.** Over items with at least 2 ratings: nominal for binary scales, ordinal for
  other discrete scales, interval for continuous scales. When raters use different scales (LLM
  logits next to probabilities, reward models), interval alpha on per-rater z-scores.
- **Percent agreement.** Share of co-rated items where two raters give the same value, averaged over
  eligible pairs (discrete scales only).
- **Conditional error correlation (shared errors).** For a pair, on its co-rated items: subtract from
  each rater's rating the rater's mean within the item's gold class (so the residual is
  rating - E[rating | gold, rater], estimated on those items), then take the Pearson correlation of
  the two raters' residuals, pooled over both classes. Independent errors given the truth give 0;
  this is the dependence that the truth does not explain, which FUSE's model rules out and the
  detector looks for. Reported: mean, 90th percentile and max over eligible pairs, and the share of
  pairs above 0.2.
- **Within-class Spearman.** Spearman correlation on co-rated items inside each gold class (at least
  5 items in the class), averaged over the two classes, then over pairs. A rank version of the
  previous number.
- **Question-centred error correlation (Best-of-N only).** The same as the conditional error
  correlation after subtracting each verifier's mean score per question, which removes the part
  that comes from some questions being harder for every verifier (per-question FUSE never sees it).
- **Majority vote accuracy.** Share of items where most of the binarised ratings agree with gold
  (pooled over all candidate answers for Best-of-N). A tie counts as half right. **Hard items** = share
  of items where the majority is strictly wrong; ties are reported separately.
- **Noise.** A pair that shares only 20 items gives a noisy correlation, so where many pairs share
  few items (RTE, D_PosSent, D_Product, VIPER) the 90th percentile, the max and the share above 0.2
  are inflated by sampling noise; the mean is less affected.
- **Majority share AUC / mean z-score AUC.** AUC of the share of positive binarised ratings, and of the
  mean of each rater's z-scored ratings (z-score with the rater's own mean and sd over the items it
  rated), against gold.
"""


def md_card(c: dict) -> list[str]:
    s, g, r = c["size"], c["gold"], c["ratings"]
    L = [f"### {c['dataset']}: {c['view']}", "",
         f"- **Task.** {c['task']}",
         f"- **Answer.** {c['answer_type']}; {c['scale']}. **Raters.** {c['rater_type']}.",
         f"- **Source.** {c['source']}.",
         f"- **Size.** {s['items']:,} items x {s['raters']:,} raters, {s['observed_ratings']:,} ratings, "
         f"{f3(s['pct_missing'])}% missing. Ratings per item: mean {f3(s['ratings_per_item']['mean'])} "
         f"(min {f3(s['ratings_per_item']['min'])}, median {f3(s['ratings_per_item']['median'])}, max {f3(s['ratings_per_item']['max'])}). "
         f"Items per rater: mean {f3(s['items_per_rater']['mean'])} (min {f3(s['items_per_rater']['min'])}, "
         f"median {f3(s['items_per_rater']['median'])}, max {f3(s['items_per_rater']['max'])})."]
    if "best_of_n" in c:
        b = c["best_of_n"]
        L.append(f"- **Best-of-N.** {b['questions']} questions, {f3(b['answers_per_question']['mean'])} answers per question "
                 f"(min {f3(b['answers_per_question']['min'])}, max {f3(b['answers_per_question']['max'])}); pass@1 "
                 f"{f3(b['pass_at_1_pct'])}%, questions with at least one correct answer {f3(b['questions_with_a_correct_answer_pct'])}%.")
    L.append(f"- **Gold.** {g['source']}; {g['items_with_gold']:,} items, prevalence {f3(g['prevalence_pct'])}%.")
    lev = ""
    if "share_of_each_level" in r:
        lev = "; levels " + ", ".join(f"{k}: {f3(100 * v)}%" for k, v in r["share_of_each_level"].items())
    else:
        lev = "; quartiles " + " / ".join(f3(q) for q in r["quartiles"])
    scale_note = "" if r["same_scale_for_all_raters"] else " (raters on different scales, so pooled mean and sd are only indicative)"
    L.append(f"- **Ratings.** mean {f3(r['mean'])}, sd {f3(r['sd'])}{lev}{scale_note}. Binarisation: {c['binarisation']} "
             f"({f3(100 * r['share_positive_after_binarisation']) if r['share_positive_after_binarisation'] is not None else '–'}% positive).")
    if "rater_quality" in c:
        q = c["rater_quality"]
        h = "accuracy" if q["headline_metric"] == "accuracy" else "auc"
        d = q[h]
        best = q.get("best_rater", {})
        L.append(f"- **Rater quality ({q['headline_metric']}, {q['raters_scored']} raters with >= {q['min_items_per_rater']} items).** "
                 f"mean {f3(d.get('mean'))}, sd {f3(d.get('sd'))}, min {f3(d.get('min'))}, quartiles {f3(d.get('q25'))} / "
                 f"{f3(d.get('median'))} / {f3(d.get('q75'))}, max {f3(d.get('max'))}. "
                 + (f"Best: {best.get('name')} ({f3(best.get(q['headline_metric']))} on {best.get('items')} items). " if best else "")
                 + f"Raters with AUC < 0.5: {q['raters_auc_below_0.5']}. "
                 + (f"(AUC: mean {f3(q['auc'].get('mean'))}, sd {f3(q['auc'].get('sd'))}.)" if h == "accuracy" else
                    f"(Accuracy after binarisation: mean {f3(q['accuracy'].get('mean'))}, sd {f3(q['accuracy'].get('sd'))}.)"))
    a = c["agreement"]
    sub = f", a random sample of {a['pairs_used']:,}" if a["pairs_subsampled"] else ""
    pa = f", mean percent agreement {f3(a['mean_pairwise_pct_agreement'])}%" if a.get("mean_pairwise_pct_agreement") is not None else ""
    L.append(f"- **Agreement.** {a['pairs_eligible']:,} of {a['pairs_total']:,} rater pairs share >= 20 items{sub} "
             f"(shared items per pair: median {f3(a['shared_items_per_pair'].get('median'))}, max {f3(a['shared_items_per_pair'].get('max'))}). "
             f"Mean pairwise Spearman {f3(a['mean_pairwise_spearman'])}{pa}. Krippendorff's alpha {f3(a['krippendorff_alpha'])} ({a['alpha_metric']}).")
    if "shared_errors" in c:
        e = c["shared_errors"]
        ce = e.get("cond_error_corr") or {}
        if ce.get("n_pairs"):
            line = (f"- **Shared errors.** Conditional error correlation: mean {f3(ce['mean'])}, 90th percentile {f3(ce['p90'])}, "
                    f"max {f3(ce['max'])}, {f3(100 * ce['share_pairs_above_0.2'])}% of {ce['n_pairs']:,} pairs above 0.2. "
                    f"Within-class Spearman: mean {f3(e['within_class_spearman_mean'])}.")
            qc = e.get("cond_error_corr_question_centred")
            if qc:
                line += (f" Question-centred: mean {f3(qc['mean'])}, 90th percentile {f3(qc['p90'])}, max {f3(qc['max'])}, "
                         f"{f3(100 * qc['share_pairs_above_0.2'])}% above 0.2.")
            L.append(line)
        else:
            L.append("- **Shared errors.** Not computable: no rater pair shares 20 items.")
        b = c["baselines"]
        L.append(f"- **Baselines vs gold.** Majority vote accuracy {f3(b['majority_vote_accuracy'])}% "
                 f"(ties {f3(b['majority_vote_ties_pct'])}%), hard items (majority wrong) {f3(b['hard_items_pct'])}%. "
                 f"AUC of the majority share {f3(b['majority_share_auc'])}, of the mean z-score {f3(b['mean_z_score_auc'])}.")
    for n in c["notes"]:
        L.append(f"- *Note.* {n}")
    return L + [""]


def headline(cards: list[dict]) -> list[str]:
    L = ["| Dataset | View | Items | Raters | % missing | Prevalence % | Rater quality, mean (sd) | Mean pairwise Spearman | "
         "Mean cond. error corr. | Pairs > 0.2 | Majority vote acc. % |",
         "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
    for c in cards:
        q = c.get("rater_quality", {})
        h = q.get("headline_metric")
        d = q.get("accuracy" if h == "accuracy" else "auc", {})
        ce = (c.get("shared_errors") or {}).get("cond_error_corr") or {}
        lab = "acc" if h == "accuracy" else "AUC"
        L.append(f"| {c['dataset']} | {c['view']} | {c['size']['items']:,} | {c['size']['raters']:,} | {f3(c['size']['pct_missing'])} | "
                 f"{f3(c['gold']['prevalence_pct'])} | {lab} {f3(d.get('mean'))} ({f3(d.get('sd'))}) | "
                 f"{f3(c['agreement']['mean_pairwise_spearman'])} | {f3(ce.get('mean'))} | "
                 f"{f3(100 * ce['share_pairs_above_0.2']) + '%' if ce.get('n_pairs') else '–'} | "
                 f"{f3(c.get('baselines', {}).get('majority_vote_accuracy'))} |")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help=f"loader keys: {', '.join(LOADERS)}")
    args = ap.parse_args()
    keys = args.only or list(LOADERS)
    cards, failed = [], {}
    for k in keys:
        t = time.time()
        try:
            panels = LOADERS[k]()
        except Exception as e:  # report and go on: one missing source should not stop the rest
            failed[k] = f"{type(e).__name__}: {e}"
            print(f"[{k}] FAILED to load: {failed[k]}", flush=True)
            continue
        for p in panels:
            c = card(p)
            cards.append(c)
            print(f"[{p.key}] {c['size']['items']} x {c['size']['raters']}, {c['seconds']:.1f}s", flush=True)
        print(f"  ({k}: {time.time() - t:.0f}s)", flush=True)

    out = {"generated_by": "scripts/dataset_cards.py",
           "settings": {"min_shared_items_per_pair": MIN_PAIR, "min_items_per_class_within_class_spearman": MIN_CLASS,
                        "min_items_per_rater_for_quality": MIN_RATER, "max_pairs": MAX_PAIRS,
                        "max_levels_discrete": MAX_LEVELS, "seed": SEED},
           "failed": failed, "cards": [sig3({k: v for k, v in c.items() if k != "seconds"}) for c in cards]}
    if args.only:  # partial run: merge into the existing file
        path = RESULTS / "DATASET_CARDS.json"
        if path.exists():
            old = json.loads(path.read_text())
            new = {c["key"] for c in out["cards"]}
            order = [c["key"] for c in old["cards"]]
            merged = {c["key"]: c for c in old["cards"]} | {c["key"]: c for c in out["cards"]}
            out["cards"] = [merged[k] for k in order + [k for k in new if k not in order]]
            out["failed"] = {**{k: v for k, v in old.get("failed", {}).items() if k not in keys}, **failed}
    (RESULTS / "DATASET_CARDS.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    cs = out["cards"]
    md = ["# Dataset ID cards (generated by scripts/dataset_cards.py)", "",
          "The same statistics for every real dataset the project used, so the datasets can be compared. "
          "Method results (FUSE, Dawid–Skene and the others) are left out; they are in the results files listed in "
          "[docs/results_overview.md](../docs/results_overview.md). Every number is in "
          "[DATASET_CARDS.json](DATASET_CARDS.json).", "",
          "## Headline numbers", "",
          "Main view of each dataset first; extra views (LLM columns we added, VIPER suspicion scores, demographic "
          "group columns) below it. Rater quality is accuracy for binary scales and AUC (x100) otherwise.", "",
          *headline([c for c in cs if c["main_view"]]), "", "Extra views:", "", *headline([c for c in cs if not c["main_view"]]), ""]
    if out["failed"]:
        md += ["Not carded (the loader failed):", ""] + [f"- `{k}`: {v}" for k, v in out["failed"].items()] + [""]
    md += [DEFINITIONS, "## Cards", ""]
    for c in cs:
        md += md_card(c)
    (RESULTS / "DATASET_CARDS.md").write_text("\n".join(md))
    print("wrote results/DATASET_CARDS.json and results/DATASET_CARDS.md")


if __name__ == "__main__":
    main()
