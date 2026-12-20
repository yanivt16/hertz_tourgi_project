"""Method map: every label-free aggregation method on every real panel, one metric, plus each
panel's conditional error correlation. Feeds the chart "distance from the best method vs error
correlation".

    python experiments/2026-12/method_map/run.py              # all panels + Best-of-N block
    python experiments/2026-12/method_map/run.py --skip-bon   # without the Best-of-N block

Writes output.json, output.txt next to this file. See README.md for the definitions.

Methods (all label-free; gold is used only to score):
  Majority vote     share of binarised votes (per column kind, see `votes`)
  Mean z-score      mean of per-rater z-scores over the raters that rated the item
  Dawid-Skene       the repo implementation the published script for that panel used
  Detector + D&S    fuse.clustering.residual_groups (threshold 0.4), collapse, the same D&S
  Jaffe + D&S       fuse.clustering.jaffe_groups on the covariance of binarised columns
                    (as run_residual_blocks.py), collapse, the same D&S
  Order-free FUSE   FUSE(tci_symmetric=True, tci_search="greedy"); missing="skip" if ratings are missing
Metric: AUC x 100 against the binary gold (Best-of-N: selection accuracy, separate block).
Error correlation and panel descriptors: scripts/dataset_cards.py `card()`, unchanged.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import dataset_cards as DC  # noqa: E402
from fuse import FUSE, crowd, dices, viper  # noqa: E402
from fuse.clustering import jaffe_groups, residual_groups  # noqa: E402
from fuse.metrics import selection_accuracy  # noqa: E402
from fuse.ordinal import dawid_skene_ordinal  # noqa: E402
from fuse.preprocess import impute_missing, minmax_to_unit_interval  # noqa: E402

warnings.filterwarnings("ignore")
np.seterr(all="ignore")

METHODS = ["Majority vote", "Mean z-score", "Dawid-Skene", "Detector + D&S", "Jaffe + D&S", "Order-free FUSE"]
SHORT = {"Majority vote": "MV", "Mean z-score": "Mean z", "Dawid-Skene": "D&S", "Detector + D&S": "Det+D&S",
         "Jaffe + D&S": "Jaffe+D&S", "Order-free FUSE": "OF-FUSE"}
DETECTOR_T = 0.4
MAX_FILL = 2.0  # % missing up to which the detector / Jaffe run on a mean-filled copy for the grouping
TIE = 0.05      # "best or tied": gap below this
HIGH = 0.2      # low / high conditional error correlation split
DS_DESC = {"binary": "binary Dawid-Skene (fuse.dices.dawid_skene; positive = above the rater's midpoint), missing skipped",
           "3class": "three-answer Dawid-Skene (fuse.dices.dawid_skene_3class; No / Unsure / Yes)",
           "ordinal5": "Dawid-Skene on 5 quantile bins per rater (fuse.ordinal.dawid_skene_ordinal(V, 5))",
           "bon": "binary Dawid-Skene on binarised columns (two-valued: above the minimum; else above the median), as run_paper_blocks.py"}


# ---------------------------------------------------------------------------------------------
# Panel specification
# ---------------------------------------------------------------------------------------------


@dataclass
class Spec:
    dataset: str
    panel: str
    kind: str                      # crowd | groups | mixed | bon
    draws: list                    # list of (V, y); one entry for fixed panels
    col_kinds: list                # per column: pm1 | half | ge2 | median
    ds: str                        # binary | 3class | ordinal5 | bon
    answer_type: str               # for the card's headline rater-quality metric
    source: str
    published: dict = field(default_factory=dict)  # method -> (value, "auc" | "acc", source)
    notes: list = field(default_factory=list)
    bon: object = None             # Best-of-N: (bench, card Panel)


def binarize_rb(V):
    """Copied from scripts/run_residual_blocks.py (which runs experiments at import time):
    two-valued columns split at their minimum, the others at the median."""
    two = np.array([len(np.unique(V[:, j])) <= 2 for j in range(V.shape[1])])
    return np.where(two[None, :], np.where(V > V.min(0), 1.0, -1.0), np.where(V > np.median(V, 0), 1.0, -1.0))


def votes(V, kinds):
    """0 / 0.5 / 1 votes, NaN = no vote. pm1: (v + 1) / 2 on a -1..1 scale (binary +-1 votes; DICES
    Unsure = 0 counts as half a Yes, as in every DICES script). half: 0/1 averages, exactly 1/2 = no
    vote (Tornberg, as dataset_cards). ge2: grade >= 2 (LLMJudge). median: above the rater's own
    median (dataset_cards.bin_median)."""
    out = np.full(V.shape, np.nan)
    for j, k in enumerate(kinds):
        c = V[:, j]
        if k == "pm1":
            out[:, j] = (c + 1) / 2
        elif k == "half":
            out[:, j] = np.where(np.isnan(c) | (c == 0.5), np.nan, (c > 0.5).astype(float))
        elif k == "ge2":
            out[:, j] = np.where(np.isnan(c), np.nan, (c >= 2).astype(float))
        else:
            out[:, j] = DC.bin_median(c[:, None])[:, 0]
    return out


def card_binarise(kinds):
    """0/1 binarisation for dataset_cards.card (rater accuracy); Unsure = No as in the cards."""
    def f(V):
        out = np.full(V.shape, np.nan)
        for j, k in enumerate(kinds):
            c = V[:, j:j + 1]
            out[:, j] = {"pm1": DC.bin_threshold(0.0), "half": DC.bin_two_sided, "ge2": DC.bin_threshold(2.0, strict=False),
                         "median": DC.bin_median}[k](c)[:, 0]
        return out
    return f


# ---------------------------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------------------------


def ds_raw(V, variant):
    if variant == "binary":
        return dices.dawid_skene(V)
    if variant == "3class":
        return dices.dawid_skene_3class(V)
    if variant == "ordinal5":
        return dawid_skene_ordinal(V, 5)
    return dices.dawid_skene(binarize_rb(V))


def collapse_nan(V, groups):
    """fuse.clustering.collapse_groups, NaN-aware (identical on a complete matrix): a single member is
    kept as it is, a group becomes the mean of its members' z-scores over the members that rated the item."""
    mu, sd = np.nanmean(V, 0), np.nanstd(V, 0)
    Z = (V - mu) / np.where(sd > 0, sd, 1)
    cols, single = [], []
    for g in groups:
        if len(g) == 1:
            cols.append(V[:, g[0]]); single.append(True)
        else:
            cols.append(np.nanmean(Z[:, g], 1)); single.append(False)
    return np.column_stack(cols), np.array(single)


def ds_collapsed(Vc, single, variant):
    """The panel's D&S on a collapsed matrix. ordinal5 / bon take the collapsed matrix as it is (as the
    December scripts and run_paper_blocks.py). binary / 3class: kept raters stay as they are, a merged
    group column is split at its median into -1 / +1, so with nothing merged this is the plain D&S."""
    if variant in ("ordinal5", "bon"):
        return ds_raw(Vc, variant)
    X = Vc.copy()
    for j in np.flatnonzero(~single):
        c = X[:, j]
        X[:, j] = np.where(np.isnan(c), np.nan, np.where(c > np.nanmedian(c), 1.0, -1.0))
    return ds_raw(X, variant)


def grouped_ds(V, variant, detector):
    """(score, info) for Detector + D&S or Jaffe + D&S, or (None, reason)."""
    m = V.shape[1]
    miss = 100 * np.isnan(V).mean()
    if m < 3:
        return None, f"only {m} raters (needs 3)"
    if miss > MAX_FILL:
        return None, (f"{miss:.0f}% of cells missing: the detector needs a complete matrix (Spearman / covariance "
                      f"over all items); not run above {MAX_FILL:g}% missing")
    Vf = np.where(np.isnan(V), np.nanmean(V, 0), V) if miss > 0 else V
    if detector == "det":
        groups, _, _ = residual_groups(Vf, DETECTOR_T)
    else:
        groups, _, _, _ = jaffe_groups(np.cov(binarize_rb(Vf).T))
    merged = [g for g in groups if len(g) > 1]
    if not merged:
        return ds_raw(V, variant), {"columns": m, "merged": []}
    Vc, single = collapse_nan(V, groups)
    info = {"columns": len(groups), "merged": [list(map(int, g)) for g in merged]}
    if miss > 0:
        info["filled_for_grouping_pct"] = round(miss, 2)
    return ds_collapsed(Vc, single, variant), info


def order_free_fuse(V, rescale=True):
    if np.isnan(V).any():
        r = FUSE(tci_symmetric=True, tci_search="greedy", missing="skip").fit_scores(V, rescale=rescale)
        note = "missing='skip' (masked TCI search is sequential and ignores tci_symmetric/greedy)"
    else:
        r = FUSE(tci_symmetric=True, tci_search="greedy").fit_scores(V, rescale=rescale)
        note = None
    if r.fallback:
        note = (note + "; " if note else "") + r.fallback
    return r.scores, note


def all_methods(V, spec, Vbon=None):
    """method -> (score or None, note). V is the panel matrix; for Best-of-N, Vbon is the per-query
    imputed and min-max scaled stacked matrix that every method sees (run_paper_blocks.py batch mode)."""
    out = {}
    X = V if Vbon is None else Vbon
    vt = votes(X, spec.col_kinds)
    share = np.nanmean(vt, 1)
    out["Majority vote"] = (np.where(np.isnan(share), 0.5, share), None)
    out["Mean z-score"] = (np.nanmean(DC._zscore(X), 1), None)
    out["Dawid-Skene"] = (ds_raw(X, spec.ds), None)
    for name, det in (("Detector + D&S", "det"), ("Jaffe + D&S", "jaffe")):
        try:
            s, info = grouped_ds(X, spec.ds, det)
        except Exception as e:  # noqa: BLE001
            s, info = None, f"failed: {type(e).__name__}: {e}"
        out[name] = (s, info)
    try:
        s, note = order_free_fuse(X, rescale=Vbon is None)
    except Exception as e:  # noqa: BLE001
        s, note = None, f"failed: {type(e).__name__}: {e}"
    out["Order-free FUSE"] = (s, note)
    return out


def accuracy(name, s, y):
    if name == "Mean z-score":
        return None
    if name == "Majority vote":
        return 100 * float(np.where(s == 0.5, 0.5, (s > 0.5) == y).mean())
    return 100 * float(((s > 0.5) == y).mean())


# ---------------------------------------------------------------------------------------------
# Evaluate one panel
# ---------------------------------------------------------------------------------------------


def describe(V, y, spec, bon_panel=None):
    """dataset_cards.card on the panel: size, missingness, rater quality, conditional error correlation."""
    if bon_panel is not None:
        p = bon_panel
    else:
        p = DC.Panel(key="method_map", dataset=spec.dataset, view=spec.panel, task="", answer_type=spec.answer_type,
                     scale="", rater_type="", gold_source="", source="", binarisation="", V=V, y=np.asarray(y, bool),
                     binarise=card_binarise(spec.col_kinds), rater_names=[str(i) for i in range(V.shape[1])])
    c = DC.card(p)
    q = c["rater_quality"]
    head = q["headline_metric"]
    ce = c["shared_errors"]["cond_error_corr"] or {}
    d = {"n_raters": c["size"]["raters"], "n_items": c["size"]["items"], "pct_missing": c["size"]["pct_missing"],
         "quality_metric": head, "quality_sd": q["accuracy" if head == "accuracy" else "auc"].get("sd"),
         "quality_sd_auc": q["auc"].get("sd"), "quality_mean": q["accuracy" if head == "accuracy" else "auc"].get("mean"),
         "cond_err_mean": ce.get("mean"), "cond_err_share_gt_0_2": ce.get("share_pairs_above_0.2"),
         "cond_err_pairs": ce.get("n_pairs", 0)}
    qc = c["shared_errors"].get("cond_error_corr_question_centred")
    if qc:
        d["cond_err_mean_question_centred"] = qc.get("mean")
        d["cond_err_share_gt_0_2_question_centred"] = qc.get("share_pairs_above_0.2")
    return d


def evaluate(spec):
    t0 = time.time()
    per = {m: [] for m in METHODS}
    acc = {m: [] for m in METHODS}
    notes = {m: [] for m in METHODS}
    desc = []
    for V, y in spec.draws:
        if spec.kind == "bon":
            bench, bon_panel = spec.bon
            mats = [minmax_to_unit_interval(impute_missing(q.scores)) for q in bench.queries]
            bounds = np.cumsum([0] + [len(M) for M in mats])
            res = all_methods(V, spec, Vbon=np.vstack(mats))
            ys = [q.correct for q in bench.queries]
            for k, (s, note) in res.items():
                if s is None:
                    per[k].append(None)
                else:
                    per[k].append(100 * float(np.mean([selection_accuracy(s[bounds[i]:bounds[i + 1]], yy) for i, yy in enumerate(ys)])))
                notes[k].append(note)
            desc.append(describe(V, y, spec, bon_panel))
            continue
        res = all_methods(V, spec)
        yb = np.asarray(y, bool)
        if np.isnan(V).any() and any(len(np.unique(c[~np.isnan(c)])) > 2 for c in V.T) and len(spec.draws) == 1:
            # missing='skip' ignores the order-free options; measure how much the column order matters here
            # and what the complete-data order-free FUSE gives with missing = 0 (DICES's neutral 'Unsure').
            orders = [100 * float(roc_auc_score(yb, order_free_fuse(V[:, np.random.default_rng(k).permutation(V.shape[1])])[0]))
                      for k in range(4)]
            zero = 100 * float(roc_auc_score(yb, FUSE(tci_symmetric=True, tci_search="greedy").fit_scores(np.nan_to_num(V)).scores))
            extra_check = {"skip_auc_4_random_orders": [round(o, 2) for o in orders], "order_free_missing_as_0_auc": round(zero, 2)}
        else:
            extra_check = None
        for k, (s, note) in res.items():
            per[k].append(None if s is None else 100 * float(roc_auc_score(yb, s)))
            acc[k].append(None if s is None else accuracy(k, s, yb))
            notes[k].append(note)
        desc.append(describe(V, y, spec))

    rec = {"dataset": spec.dataset, "panel": spec.panel, "kind": spec.kind, "n_draws": len(spec.draws),
           "metric": "selection accuracy" if spec.kind == "bon" else "AUC", "ds_variant": spec.ds,
           "source": spec.source}
    keys = ["n_raters", "n_items", "pct_missing", "quality_sd", "quality_sd_auc", "quality_mean", "cond_err_mean",
            "cond_err_share_gt_0_2", "cond_err_mean_question_centred", "cond_err_share_gt_0_2_question_centred"]
    for k in keys:
        vals = [d.get(k) for d in desc if d.get(k) is not None]
        if vals:
            rec[k] = float(np.mean(vals))
    rec["n_raters"], rec["n_items"] = int(round(rec["n_raters"])), int(round(rec["n_items"]))
    rec["quality_metric"] = desc[0]["quality_metric"]
    scores, reasons, accs, details = {}, {}, {}, {}
    for m in METHODS:
        ok = [v for v in per[m] if v is not None]
        if len(ok) == len(per[m]):
            scores[m] = float(np.mean(ok))
            a = [v for v in acc[m] if v is not None]
            accs[m] = float(np.mean(a)) if a and len(a) == len(acc[m]) else None
            infos = [n for n in notes[m] if n]
            if infos:
                if isinstance(infos[0], dict):
                    cols = [i["columns"] for i in infos]
                    nm = sum(bool(i["merged"]) for i in infos)
                    details[m] = {"columns_after_collapse_mean": float(np.mean(cols)),
                                  "draws_with_a_merge": nm, "draws": len(infos)}
                    if len(infos) == 1:
                        details[m]["merged_groups"] = infos[0]["merged"]
                    if "filled_for_grouping_pct" in infos[0]:
                        details[m]["filled_for_grouping_pct"] = infos[0]["filled_for_grouping_pct"]
                else:
                    reasons[m] = "; ".join(sorted(set(map(str, infos))))
        else:
            scores[m] = None
            accs[m] = None
            bad = sorted({str(n) for v, n in zip(per[m], notes[m]) if v is None})
            reasons[m] = ("not run: " + "; ".join(bad)) + (f" ({len(per[m]) - len(ok)} of {len(per[m])} draws)" if len(per[m]) > 1 else "")
    ran = {m: v for m, v in scores.items() if v is not None}
    best = max(ran.values())
    rec["scores"] = scores
    rec["accuracy"] = accs if spec.kind != "bon" else None
    rec["reasons"] = reasons
    if spec.kind != "bon" and len(spec.draws) == 1 and extra_check:
        details.setdefault("Order-free FUSE", {}).update(extra_check)
    rec["method_details"] = details
    rec["gaps"] = {m: (best - v if v is not None else None) for m, v in scores.items()}
    rec["best_method"] = max(ran, key=ran.get)
    rec["best_methods_tied"] = [m for m, v in ran.items() if best - v < TIE]
    rec["published"] = {m: {"value": v, "metric": mt, "source": src} for m, (v, mt, src) in spec.published.items()}
    comps = []
    for m, (v, mt, src) in spec.published.items():
        meth = m.replace(" acc", "")
        mine = scores.get(meth) if mt in ("auc", "sel") else (accs or {}).get(meth)
        if mine is not None:
            comps.append({"method": meth, "metric": mt, "published": v, "ours": round(mine, 2), "diff": round(mine - v, 2),
                          "source": src})
    rec["published_comparison"] = comps
    rec["differs_from_published"] = [c for c in comps if abs(c["diff"]) > 1]
    rec["notes"] = spec.notes
    rec["seconds"] = round(time.time() - t0, 1)
    print(f"{spec.panel:<44} " + " ".join(f"{SHORT[m]} {'  -  ' if scores[m] is None else f'{scores[m]:5.1f}'}" for m in METHODS)
          + f" | cond_err {rec.get('cond_err_mean', float('nan')):.3f} ({rec['seconds']:.0f}s)", flush=True)
    return rec


# ---------------------------------------------------------------------------------------------
# Panels (definitions copied from the scripts named in each `source`)
# ---------------------------------------------------------------------------------------------


def crowd_panels():
    out = []
    p = DC.panels_dices350()[0]
    out.append(Spec("DICES-350", "DICES-350, all 123 raters", "crowd", [(p.V, p.y)], ["pm1"] * p.V.shape[1], "3class", "ordinal",
                    "scripts/dices_order_free.py (section 1); scripts/run_dices.py",
                    {"Majority vote": (79.0, "auc", "results/DICES.md (MV share, Unsure = 1/2)"),
                     "Dawid-Skene": (78.69, "auc", "results/DICES_ORDER_FREE.md section 1"),
                     "Order-free FUSE": (79.13, "auc", "results/DICES_ORDER_FREE.md section 1")}))

    import dices990_blocks as B
    df = dices.load("990")
    lab = pd.read_csv(ROOT / "results" / "llm_labels" / "dices990_v4.csv").set_index("item_id").unsafe.astype(bool)
    block = B.blocks(df, 5)
    pub = json.loads((ROOT / "results" / "dices990_blocks.json").read_text())["per_block"]
    for b in sorted(block.unique()):
        dfb = df[df.item_id.isin(block.index[block == b])]
        dfb.attrs["variant"] = "990"
        core = B.core_raters(dfb, 0.9)
        d = dfb[dfb.rater_id.isin(core)].copy()
        d.attrs["variant"] = "990"
        m = dices.build(d, "overall")
        y = lab.reindex(m.items).to_numpy()
        pb = next(r for r in pub if r["block"] == int(b) and r["view"] == "core raters")
        src = "results/dices990_blocks.json (core raters)"
        out.append(Spec("DICES-990", f"DICES-990 block {b}, core raters", "crowd", [(m.V, y)], ["pm1"] * m.V.shape[1],
                        "binary", "ordinal", "scripts/dices990_blocks.py --k 5 (core raters, >= 90% of the block)",
                        {"Majority vote": (pb["Majority vote"]["AUC"], "auc", src), "Dawid-Skene": (pb["Dawid-Skene"]["AUC"], "auc", src),
                         "Dawid-Skene acc": (pb["Dawid-Skene"]["Accuracy"], "acc", src),
                         "Majority vote acc": (pb["Majority vote"]["Accuracy"], "acc", src)},
                        ["Gold is an LLM label (prompt v4), not an expert label."]))

    pubm = {"RTE": (90.1, 93.0, 90.1), "D_PosSent": (93.3, 95.9, 95.6), "D_Product": (89.7, 93.8, 92.6), "Bluebird": (75.9, 88.9, 86.1)}
    for name in crowd.NAMES:
        p = DC.panels_crowd(name)[0]
        mv, ds, fu = pubm[name]
        src = "results/MISSING_REAL.md (accuracy)"
        out.append(Spec(name, f"{name}, all workers" + (" (with missing ratings)" if np.isnan(p.V).any() else ""), "crowd",
                        [(p.V, p.y)], ["pm1"] * p.V.shape[1], "binary", "binary", "scripts/run_missing_real.py",
                        {"Majority vote acc": (mv, "acc", src), "Dawid-Skene acc": (ds, "acc", src),
                         "Order-free FUSE acc": (fu, "acc", src + ", 'FUSE skip, triplet posterior'")}))

    reads, vg = viper.load()
    pubv = {("FFDM", 90): (78.7, 77.3, 78.4), ("FFDM", 200): (80.2, 81.4, 79.8),
            ("SFM", 90): (82.3, 83.5, 81.7), ("SFM", 200): (79.4, 81.8, 83.9)}
    for mod in ["FFDM", "SFM"]:
        r = reads[reads.modalityID == mod]
        blocks = viper.dense_blocks(r)
        for lo in (90, 200):
            n, (Rs, cs) = max(((n, b) for n, b in blocks.items() if n >= lo), key=lambda t: len(t[1][0]))
            S, _, yv = viper.build(r[r.readerID.isin(Rs) & r.caseID.isin(cs)], vg)
            mv, ds, z = pubv[(mod, lo)]
            src = "results/CONTINUOUS.md"
            out.append(Spec("VIPER", f"VIPER {mod} {len(Rs)} readers x {n} cases", "crowd", [(S, np.asarray(yv).astype(bool))],
                            ["median"] * S.shape[1], "ordinal5", "continuous",
                            "scripts/run_residual_blocks.py / run_continuous.py dense blocks (suspicion score 0-201)",
                            {"Majority vote": (mv, "auc", src + " (median split)"), "Dawid-Skene": (ds, "auc", src + " (5 bins)"),
                             "Mean z-score": (z, "auc", src)},
                            ["Gold is cancer at follow-up; the case set is enriched (results/VIPER_RECALL.md)."]))
    return out


def group_panels():
    out = []
    pub = {"deepfake": (90.8, 90.5, 91.4), "factcheck": (89.9, 90.3, 91.2)}
    for name, title in (("deepfake", "Deepfakes, 12 demographic groups"), ("factcheck", "Fact-checking, 10 demographic groups")):
        p = DC.panels_hard(name)[1]
        mv, ds, z = pub[name]
        src = "results/HARD_CROWDS.md section 2"
        out.append(Spec(p.dataset, title, "groups", [(p.V, p.y)], ["median"] * p.V.shape[1], "ordinal5", "continuous",
                        "scripts/run_hard_crowds.py (group means; columns with a missing item dropped)",
                        {"Majority vote": (mv, "auc", src + " (median split)"), "Dawid-Skene": (ds, "auc", src + " (5 bins)"),
                         "Mean z-score": (z, "auc", src)}))
    return out


def mixed_panels():
    out = []
    import label_dices_llm as L
    from run_mixed_panel import load_llms
    m = dices.build(dices.load("350"), "overall")
    y = m.gold
    test = np.isin(m.items, L.split_350(L.conversations("350"))["test"])
    H, X = m.V, load_llms(m.items)[0]
    C = np.column_stack([pd.read_csv(ROOT / "results" / "claude_scores" / f"350_{c}.csv").set_index("item_id")
                         .p_unsafe.reindex(m.items).to_numpy(float) for c in ("sonnet", "haiku")])
    A = np.c_[X, C]
    src = "results/FUSE_ORDER_FREE.md section 2"
    pub = {"10 humans + 8 LLMs": (74.8, 71.1, 72.6, 74.6), "10 humans + 6 local LLMs": (73.6, 67.5, 71.2, 73.3),
           "5 humans + 8 LLMs": (72.3, 68.7, 70.6, 67.4), "10 humans only": (75.4, 74.7, 74.3, 74.7)}
    for k, name, extra in [(10, "10 humans + 8 LLMs", A), (10, "10 humans + 6 local LLMs", X), (5, "5 humans + 8 LLMs", A),
                           (10, "10 humans only", None)]:
        draws = []
        for s in range(20):
            Hk = H[:, np.random.default_rng(s).choice(H.shape[1], k, replace=False)]
            draws.append(((Hk if extra is None else np.c_[Hk, extra])[test], y[test]))
        kinds = ["pm1"] * k + ["median"] * (0 if extra is None else extra.shape[1])
        f, ds, z, det = pub[name]
        out.append(Spec("DICES-350", f"DICES {name} (test half, 20 draws)", "mixed", draws, kinds, "ordinal5",
                        "ordinal" if extra is None else "continuous", "scripts/run_fuse_order_free.py section 2",
                        {"Order-free FUSE": (f, "auc", src), "Dawid-Skene": (ds, "auc", src + " (D&S 5 bins)"),
                         "Mean z-score": (z, "auc", src), "Detector + D&S": (det, "auc", src)},
                        ["Test half only (the v4 LLM prompt was tuned on the dev half)."]))

    import run_correlated_block_rte as R
    Hr, gold = crowd.load("RTE")
    yr = gold.astype(bool)
    Xr = {mm: np.column_stack([R.llm(mm, p) for p in ("short", "guide")]) for mm in R.SMALL}
    src = "results/FUSE_ORDER_FREE.md section 3"
    srcmv = "results/CORRELATED_BLOCK_RTE.md"
    pub = {"10 humans + 4 tiny LLMs": (95.9, 91.1, 95.9, 96.7, 95.0), "5 humans + 4 tiny LLMs": (88.5, 84.8, 92.3, 93.6, 90.4),
           "3 humans + 4 tiny LLMs": (84.2, 82.3, 89.1, 86.0, 86.6), "10 humans only": (96.5, 96.5, 96.5, 96.5, 96.6)}
    for name, nh, models in [("10 humans + 4 tiny LLMs", 10, R.TINY), ("5 humans + 4 tiny LLMs", 5, R.TINY),
                             ("3 humans + 4 tiny LLMs", 3, R.TINY), ("10 humans only", 10, [])]:
        draws = []
        for dd in range(20):
            S = R.slots(Hr, np.random.default_rng(dd))[:, :nh]
            draws.append(((np.c_[S, np.column_stack([Xr[mm] for mm in models])] if models else S), yr))
        kinds = ["pm1"] * nh + ["median"] * (2 * len(models))
        f, ds, z, det, mv = pub[name]
        out.append(Spec("RTE", f"RTE {name} (20 shuffles)", "mixed", draws, kinds, "ordinal5",
                        "binary" if not models else "continuous", "scripts/run_fuse_order_free.py section 3",
                        {"Order-free FUSE": (f, "auc", src), "Dawid-Skene": (ds, "auc", src + " (D&S 5 bins)"),
                         "Mean z-score": (z, "auc", src), "Detector + D&S": (det, "auc", src),
                         "Majority vote": (mv, "auc", srcmv + " (LLMs median split, random tie-break)")},
                        ["Human columns: each pair's 10 labels shuffled into 10 slots (different workers per column)."]))

    out += tornberg_panels()

    p = DC.panels_summeval()[0]
    src = "experiments/2026-12/dataset_first_look/output.txt"
    out.append(Spec("SummEval", "SummEval coherence, 6 LLM judges", "mixed", [(p.V, p.y)], ["median"] * p.V.shape[1], "ordinal5",
                    "ordinal", "experiments/2026-12/dataset_first_look/look.py (via dataset_cards.panels_summeval)",
                    {"Majority vote": (76.2, "auc", src), "Mean z-score": (78.1, "auc", src), "Dawid-Skene": (77.4, "auc", src),
                     "Detector + D&S": (77.4, "auc", src), "Order-free FUSE": (78.0, "auc", src)},
                    ["LLMs only (no humans); listed with the mixed panels as in the regret table."]))
    p = DC.panels_llmjudge()[0]
    src = "experiments/2026-12/llmjudge_check/output.txt"
    out.append(Spec("LLMJudge", "LLMJudge, 33 LLM judges", "mixed", [(p.V, p.y)], ["ge2"] * p.V.shape[1], "ordinal5", "ordinal",
                    "experiments/2026-12/llmjudge_check/run.py (via dataset_cards.panels_llmjudge)",
                    {"Majority vote": (80.4, "auc", src + " (with a mean-z tie-break)"), "Mean z-score": (80.4, "auc", src),
                     "Dawid-Skene": (78.7, "auc", src), "Detector + D&S": (79.9, "auc", src), "Order-free FUSE": (80.6, "auc", src)},
                    ["LLMs only (no humans); listed with the mixed panels as in the regret table."]))
    return out


def tornberg_panels():
    """Construction of experiments/2026-12/tornberg_check/run.py, verbatim where it matters."""
    m = pd.read_csv(DC.CACHE / "tornberg" / "MTURK.csv")
    m["v"] = (m["answer"] == "democrat").astype(float)
    W = m.groupby(["id", "workerid"])["v"].mean().unstack()
    gold = m.groupby("id")["party"].first().eq("Democrat").astype(int)
    n_lab = W.notna().sum(0).sort_values(ascending=False)
    dense = list(n_lab.index[n_lab >= 490])
    items = W.index[W[dense].notna().all(1)]
    W, y = W.loc[items], gold.loc[items].values.astype(bool)
    others = [w for w in W.columns if w not in dense]

    def slots(k, seed):
        r = np.random.default_rng(seed); o = np.full((len(W), k), np.nan)
        for i, row in enumerate(W[others].values):
            v = row[~np.isnan(row)]; r.shuffle(v); o[i, : min(k, len(v))] = v[:k]
        return o

    Hd = W[dense].values
    H6 = np.column_stack([Hd, slots(2, 1)])
    L = {}
    for f in sorted(glob.glob(str(ROOT / "experiments" / "2026-12" / "tornberg_check" / "llm_scores" / "*.csv"))):
        L[os.path.basename(f)[:-4]] = pd.read_csv(f).set_index("item_id")["score_democrat"].reindex(items).values
    L = pd.DataFrame(L, index=items)
    small = [c for c in L.columns if any(s in c for s in ("0.5B", "0.6B", "1.5B", "1.7B"))]
    big = [c for c in L.columns if c not in small]
    src = "experiments/2026-12/tornberg_check/output.txt"
    pub = {  # mean z, D&S, Det + D&S, order-free
        "6 humans only": (93.0, 93.4, 93.4, 93.1), "6 humans + strong LLMs": (95.1, 95.7, 95.5, 95.4),
        "6 humans + all 16 LLMs": (92.3, 95.7, 95.0, 94.8), "6 humans + tiny LLMs": (84.1, 94.4, 94.5, 92.9),
        "4 dense humans + all LLMs": (91.8, 95.8, 95.2, 95.6), "LLMs only, all 16": (86.4, 93.6, 93.0, 93.1),
        "LLMs only, strong": (93.3, 93.7, 92.8, 93.7),
        "3 humans + all LLMs": (90.2, 95.0, 94.9, 94.1), "3 humans + strong LLMs": (94.5, 94.8, 95.2, 94.9),
        "3 humans + tiny LLMs": (72.7, 87.7, 58.1, 89.1), "5 humans + all LLMs": (91.7, 95.6, 95.0, 94.6),
        "5 humans + strong LLMs": (95.0, 95.5, 95.4, 95.3), "5 humans + tiny LLMs": (81.3, 94.1, 94.3, 93.0)}
    fixed = [("6 humans only", H6, 6, []), ("6 humans + strong LLMs", H6, 6, big), ("6 humans + all 16 LLMs", H6, 6, list(L.columns)),
             ("6 humans + tiny LLMs", H6, 6, small), ("4 dense humans + all LLMs", Hd, 4, list(L.columns)),
             ("LLMs only, all 16", None, 0, list(L.columns)), ("LLMs only, strong", None, 0, big)]
    specs = []

    def mk(name, draws, nh, cols, nd):
        z, ds, det, f = pub[name]
        specs.append(Spec("Törnberg", f"Törnberg {name}" + (f" ({nd} draws)" if nd > 1 else ""), "mixed", draws,
                          ["half"] * nh + ["median"] * len(cols), "ordinal5", "binary" if not cols else "continuous",
                          "experiments/2026-12/tornberg_check/run.py",
                          {"Mean z-score": (z, "auc", src), "Dawid-Skene": (ds, "auc", src + " (5 bins)"),
                           "Detector + D&S": (det, "auc", src), "Order-free FUSE": (f, "auc", src)},
                          ["Human columns: 4 dense MTurk workers + slot columns holding other workers in random order."]))

    for name, Hm, nh, cols in fixed:
        V = L[cols].values if Hm is None else (np.column_stack([Hm, L[cols].values]) if cols else Hm)
        mk(name, [(V, y)], nh, cols, 1)
    for k in (3, 5):
        for label, cols in (("all LLMs", list(L.columns)), ("strong LLMs", big), ("tiny LLMs", small)):
            draws = []
            for s in range(20):
                rr = np.random.default_rng(100 + s)
                Hk = np.column_stack([Hd, slots(2, 200 + s)])[:, rr.choice(6, k, replace=False)]
                draws.append((np.column_stack([Hk, L[cols].values]), y))
            mk(f"{k} humans + {label}", draws, k, cols, 20)
    return specs


BON_PUB = {"gpqa-70b": (56.6, 58.8), "gpqa-diamond-70b": (54.0, 55.1), "math500-70b": (86.7, 92.6), "mmlu-70b": (85.7, 93.0),
           "mmlu-pro-70b": (77.0, 86.8), "gpqa-8b": (32.1, 39.8), "gpqa-diamond-8b": (32.5, 42.4), "math500-8b": (32.8, 73.2),
           "mmlu-8b": (76.6, 82.6), "mmlu-pro-8b": (55.0, 68.8)}


def bon_panels(skipped):
    out = []
    main = DC._main_checkout()
    for name in DC.BON_SETTINGS:
        cached = any((d / f"{name}.pkl").exists() for d in [ROOT / ".cache", ROOT / ".cache" / "benchmarks", ROOT / ".cache" / "bon",
                                                             main / ".cache", main / ".cache" / "benchmarks", main / ".cache" / "bon"])
        if not cached:
            skipped[name] = "not in the local cache; downloading it was not done in this run"
            continue
        bench = DC.load_bon(name)
        p = DC.panels_bon(name)[0]
        src = "results/PAPER_BLOCKS.md (batched mode)"
        ds, z = BON_PUB[name]
        out.append(Spec("Best-of-N", f"BoN {name} (batched)", "bon", [(p.V, p.y)], ["median"] * p.V.shape[1], "bon", "continuous",
                        "scripts/run_paper_blocks.py batch mode (per-query impute 0 + min-max, stacked)",
                        {"Dawid-Skene": (ds, "sel", src), "Mean z-score": (z, "sel", src)}, bon=(bench, p)))
    return out


# ---------------------------------------------------------------------------------------------
# Summaries and output
# ---------------------------------------------------------------------------------------------


def summarise(recs, title, all_six_only):
    rows = []
    sel = [r for r in recs if (not all_six_only) or all(r["scores"][m] is not None for m in METHODS)]
    lines = [f"\n{title}: {len(sel)} panels" + (" (all six methods ran)" if all_six_only else " (each method over the panels where it ran)")]
    lines.append(f"  {'method':<16} {'panels':>6} {'mean gap':>8} {'median':>7} {'worst':>6} {'sd':>5} {'best/tied':>9} {'gap>2':>6} {'gap>5':>6}")
    for m in METHODS:
        g = np.array([r["gaps"][m] for r in sel if r["gaps"][m] is not None])
        if not len(g):
            lines.append(f"  {m:<16} {0:>6}")
            rows.append({"method": m, "panels": 0})
            continue
        row = {"method": m, "panels": int(len(g)), "mean_gap": float(g.mean()), "median_gap": float(np.median(g)),
               "worst_gap": float(g.max()), "sd_gap": float(g.std()), "best_or_tied": int((g < TIE).sum()),
               "gap_gt_2": int((g > 2).sum()), "gap_gt_5": int((g > 5).sum())}
        rows.append(row)
        lines.append(f"  {m:<16} {row['panels']:>6} {row['mean_gap']:>8.2f} {row['median_gap']:>7.2f} {row['worst_gap']:>6.1f} "
                     f"{row['sd_gap']:>5.2f} {row['best_or_tied']:>9} {row['gap_gt_2']:>6} {row['gap_gt_5']:>6}")
    return lines, rows


def fmt(v, d=1):
    return "–" if v is None else f"{v:.{d}f}"


def write(recs, bon_recs, skipped):
    L = ["Method map (generated by experiments/2026-12/method_map/run.py)", "",
         "AUC x 100 against binary gold (Best-of-N block: selection accuracy %). Draw panels: mean over the same draws as",
         "the published script. gap = best method on the panel - method. '–' = could not run (see reasons).",
         "cond err = mean conditional error correlation over rater pairs (dataset_cards.py); >0.2 = share of pairs above 0.2;",
         "q sd = sd of rater quality (accuracy for binary panels, AUC otherwise, as the cards).", ""]
    head = (f"{'panel':<52} {'kind':<6} {'m':>4} {'n':>6} {'%miss':>5} {'q sd':>5} {'cond err':>8} {'>0.2':>5} | "
            + " ".join(f"{SHORT[m]:>9}" for m in METHODS) + " | best")
    for block, rs in (("Panels", recs), ("Best-of-N block (selection accuracy; not pooled with the panels above)", bon_recs)):
        if not rs:
            continue
        L += [f"## {block}", "", head, "-" * len(head)]
        for r in rs:
            L.append(f"{r['panel']:<52} {r['kind']:<6} {r['n_raters']:>4} {r['n_items']:>6} {r['pct_missing']:>5.1f} "
                     f"{fmt(r.get('quality_sd')):>5} {fmt(r.get('cond_err_mean'), 3):>8} {fmt(100 * r['cond_err_share_gt_0_2'] if r.get('cond_err_share_gt_0_2') is not None else None, 0):>5} | "
                     + " ".join(f"{fmt(r['scores'][m]):>9}" for m in METHODS) + f" | {SHORT[r['best_method']]}")
        L.append("")
        L.append("Gaps to the best method on the panel:")
        for r in rs:
            L.append(f"  {r['panel']:<52} " + " ".join(f"{SHORT[m]} {fmt(r['gaps'][m], 2):>5}" for m in METHODS))
        L.append("")

    summary = {}
    L.append("## Summary per method (gaps in points)")
    for key, title, sub, six in [("all_six", "Panels where all six methods ran", recs, True),
                                 ("each_ran", "All panels", recs, False)]:
        lines, rows = summarise(sub, title, six)
        L += lines
        summary[key] = rows
    for lab, cond in (("low", lambda r: r.get("cond_err_mean") is not None and r["cond_err_mean"] < HIGH),
                      ("high", lambda r: r.get("cond_err_mean") is not None and r["cond_err_mean"] >= HIGH)):
        sub = [r for r in recs if cond(r)]
        name = f"cond err < {HIGH}" if lab == "low" else f"cond err >= {HIGH}"
        for key, six in (("all_six", True), ("each_ran", False)):
            lines, rows = summarise(sub, f"{name}", six)
            L += lines
            summary[f"{key}_{lab}_cond_err"] = rows
    if bon_recs:
        for key, six in (("all_six", True), ("each_ran", False)):
            lines, rows = summarise(bon_recs, "Best-of-N block (selection accuracy)", six)
            L += lines
            summary[f"bon_{key}"] = rows

    L += ["", "## Could not run"]
    for r in recs + bon_recs:
        for m, why in r["reasons"].items():
            if r["scores"][m] is None:
                L.append(f"  {r['panel']}: {m}: {why}")
    for k, v in skipped.items():
        L.append(f"  Best-of-N {k}: skipped: {v}")
    L += ["", "## Notes on methods that ran (fallbacks, missing-data path)"]
    for r in recs + bon_recs:
        for m, why in r["reasons"].items():
            if r["scores"][m] is not None:
                L.append(f"  {r['panel']}: {m}: {why}")
    L += ["", "## Differences from published numbers (> 1 point)"]
    nd = 0
    for r in recs + bon_recs:
        for d in r["differs_from_published"]:
            nd += 1
            L.append(f"  {r['panel']}: {d['method']} ({d['metric']}): ours {d['ours']:.1f}, published {d['published']:.1f} "
                     f"({d['diff']:+.1f}); {d['source']}")
    if not nd:
        L.append("  none")
    comps = [(r["panel"], c) for r in recs + bon_recs for c in r["published_comparison"]]
    if comps:
        pan, worst = max(comps, key=lambda t: abs(t[1]["diff"]))
        L.append(f"  ({len(comps)} published numbers compared; mean |diff| {np.mean([abs(c['diff']) for _, c in comps]):.2f}, "
                 f"{sum(abs(c['diff']) > 0.5 for _, c in comps)} above 0.5; largest: {pan}, {worst['method']} ({worst['metric']}) "
                 f"{worst['diff']:+.2f})")
    L += ["", "## Accuracy (threshold 0.5 on probability outputs; MV ties count half) where write-ups report accuracy"]
    for r in recs:
        if any(v["metric"] == "acc" for v in r["published"].values()):
            L.append(f"  {r['panel']:<52} " + " ".join(f"{SHORT[m]} {fmt(r['accuracy'][m])}" for m in METHODS))
    L += ["", "## Order-free FUSE where missing='skip' meets non-binary ratings (the skip path's TCI search is sequential)"]
    for r in recs:
        d = r["method_details"].get("Order-free FUSE", {})
        if "skip_auc_4_random_orders" in d:
            o = d["skip_auc_4_random_orders"]
            L.append(f"  {r['panel']:<52} as given {fmt(r['scores']['Order-free FUSE'], 2)}; 4 random orders {min(o):.2f}-{max(o):.2f}; "
                     f"order-free with missing = 0: {d['order_free_missing_as_0_auc']:.2f}")
    L += ["", "## Detector / Jaffe groups (columns after collapsing; draws with a merge)"]
    for r in recs + bon_recs:
        parts = []
        for m in ("Detector + D&S", "Jaffe + D&S"):
            d = r["method_details"].get(m)
            if d:
                parts.append(f"{SHORT[m]} {d['columns_after_collapse_mean']:.1f} cols, merge in {d['draws_with_a_merge']}/{d['draws']}")
        if parts:
            L.append(f"  {r['panel']:<52} {r['n_raters']:>4} raters | " + " | ".join(parts))
    text = "\n".join(L) + "\n"
    (HERE / "output.txt").write_text(text)
    def clean(r):
        keep = {k: v for k, v in r.items() if k not in ("seconds", "scores", "gaps", "accuracy")}
        d = DC.sig3(keep)
        rnd = lambda x: None if x is None else round(float(x), 3)  # noqa: E731
        d["scores"] = {m: rnd(v) for m, v in r["scores"].items()}
        d["gaps"] = {m: rnd(v) for m, v in r["gaps"].items()}
        d["accuracy"] = None if r["accuracy"] is None else {m: rnd(v) for m, v in r["accuracy"].items()}
        return d
    out = {"generated_by": "experiments/2026-12/method_map/run.py",
           "settings": {"detector_threshold": DETECTOR_T, "max_missing_pct_for_detector": MAX_FILL, "tie": TIE,
                        "high_cond_err": HIGH, "ds_variants": DS_DESC, "methods": METHODS},
           "records": [clean(r) for r in recs + bon_recs], "bon_skipped": skipped, "summary": DC.sig3(summary)}
    (HERE / "output.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-bon", action="store_true")
    ap.add_argument("--only", nargs="*", help="substrings of panel names to run (for testing; outputs are still written)")
    args = ap.parse_args()
    specs = crowd_panels() + group_panels() + mixed_panels()
    skipped = {}
    bspecs = [] if args.skip_bon else bon_panels(skipped)
    if args.skip_bon:
        skipped["all"] = "--skip-bon"
    if args.only:
        specs = [s for s in specs if any(o in s.panel for o in args.only)]
        bspecs = [s for s in bspecs if any(o in s.panel for o in args.only)]
    recs = [evaluate(s) for s in specs]
    bon_recs = [evaluate(s) for s in bspecs]
    write(recs, bon_recs, skipped)


if __name__ == "__main__":
    main()
