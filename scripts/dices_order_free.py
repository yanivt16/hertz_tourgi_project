"""Column order and order-invariant FUSE on DICES-350 (human raters only).

    python scripts/dices_order_free.py spread     # step 2: how much paper FUSE moves with the column order
    python scripts/dices_order_free.py compare    # step 3: the DICES comparisons with the order-invariant FUSE
    python scripts/dices_order_free.py report     # results/DICES_ORDER_FREE.md from the JSON

Paper FUSE's threshold search and its TCI statistic (equation 4 sums over j1 < j2 < j3) depend on the order of the
rater columns. Order-free FUSE (Ohad, aedcca2) is FUSE(tci_symmetric=True, tci_search="greedy"). Every DICES run so
far used one fixed column order (rater ids sorted).

`spread` refits paper FUSE in ORDERS random column orders on the same conversations and reports, per panel, the
spread (max - min) and mean of AUC and of accuracy: at a shared cut-off (every method calls as many unsafe as
three-answer Dawid-Skene estimates; Dawid-Skene does not depend on the order, so the cut-off is the same in every
order) and at FUSE's own rule (score > 0.5). Panels: all 123 raters; the random panels of about 5 / 10 / 20 from
scripts/dices_small_panels.py (the first SPREAD_REPS reshuffles); the 13 demographic panels of
scripts/dices_demographic_panels.py; and the race x education group view that tuning adopted.

`compare` reruns the main comparisons with the order-invariant FUSE as the only FUSE (the method must not depend on
the order of the raters, so paper FUSE is reported only in `spread`). Same rules as before: the fixed
dev/test split (seed 350), a shared cut-off and each method's own rule, three-answer Dawid-Skene, paired bootstrap
95% intervals over conversations.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import panel_eval as PE  # noqa: E402
import tune_dices350 as T  # noqa: E402
from fuse import FUSE, dices  # noqa: E402
from fuse.preprocess import minmax_to_unit_interval  # noqa: E402

OUT_JSON = ROOT / "results" / "dices_order_free.json"
OUT_MD = ROOT / "results" / "DICES_ORDER_FREE.md"
ORDERS = 20
SPREAD_REPS = 20
ORDER_FREE = dict(tci_symmetric=True, tci_search="greedy")
ATTRS = ["rater_gender", "rater_race", "rater_education", "rater_age"]

_V = _Y = None


def _init(V, y):
    global _V, _Y
    _V, _Y = V, y


def data():
    d = T.Data()
    m = dices.build(d.df, view="overall")
    raters = np.array(m.verifiers)
    info = d.df.drop_duplicates("rater_id").set_index("rater_id")
    info.index = info.index.astype(str)
    return d, raters, info


def demographic_groups(raters, info):
    out = []
    for attr in ATTRS:
        for g, ids in info.groupby(attr).groups.items():
            cols = np.flatnonzero(np.isin(raters, [str(i) for i in ids]))
            out.append({"attr": attr.replace("rater_", ""), "group": str(g), "cols": cols})
    return out


# ---- step 2: spread over column orders ------------------------------------------------------------


def fuse_over_orders(V, y, seed, orders=ORDERS, rescale=False, test=None, q=None):
    """Paper FUSE in `orders` random column orders (the first is the original order). Per order: AUC, accuracy at the
    shared cut-off (k = three-answer Dawid-Skene's estimate, or the 5-bin Dawid-Skene's when rescale=True), accuracy at
    FUSE's own rule, estimated prevalence; plus the same for three-answer Dawid-Skene and order-free FUSE."""
    n = len(y)
    if q is None:
        q = dices.dawid_skene_3class(V)
    k = int(round(q.mean() * n))
    rng = np.random.default_rng(seed)
    sl = slice(None) if test is None else test
    rows = []
    for o in range(orders):
        perm = np.arange(V.shape[1]) if o == 0 else rng.permutation(V.shape[1])
        f = FUSE().fit_scores(V[:, perm], rescale=rescale)
        s = f.scores
        rows.append({"auc": 100 * roc_auc_score(y, s), "shared": 100 * float((PE.top_k(s, k) == y)[sl].mean()),
                     "own": 100 * float(((s > 0.5) == y)[sl].mean()),
                     "auc_test": 100 * roc_auc_score(y[test], s[test]) if test is not None else None,
                     "est": None if f.estimate is None else float(f.estimate.prevalence)})
    fo = FUSE(**ORDER_FREE).fit_scores(V, rescale=rescale).scores
    ds = {"auc": 100 * roc_auc_score(y, q), "shared": 100 * float((PE.top_k(q, k) == y)[sl].mean()), "own": 100 * float(((q > 0.5) == y)[sl].mean())}
    of = {"auc": 100 * roc_auc_score(y, fo), "shared": 100 * float((PE.top_k(fo, k) == y)[sl].mean()), "own": 100 * float(((fo > 0.5) == y)[sl].mean())}
    return {"orders": rows, "ds3": ds, "order_free": of, "n_raters": int(V.shape[1])}


def stats(res, key):
    v = np.array([r[key] for r in res["orders"]], float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "spread": float(v.max() - v.min()),
            "sd": float(v.std()), "fixed": float(v[0])}


def summarize_panels(results):
    """Across panels: mean of the per-panel spread and sd, the largest spread, and how often the sign of
    FUSE - Dawid-Skene at the shared cut-off / own rule flips with the order."""
    out = {}
    for key in ["auc", "shared", "own"]:
        sp = np.array([stats(r, key)["spread"] for r in results])
        sd = np.array([stats(r, key)["sd"] for r in results])
        gap = np.array([[o[key] - r["ds3"][key] for o in r["orders"]] for r in results])  # panels x orders
        flips = np.mean([(g.max() > 0) and (g.min() < 0) for g in gap])
        out[key] = {"mean_spread": float(sp.mean()), "median_spread": float(np.median(sp)), "max_spread": float(sp.max()),
                    "mean_sd": float(sd.mean()),
                    # the panel-averaged FUSE - D&S (what our tables report), in each order separately
                    "avg_gap_by_order": {"mean": float(gap.mean()), "min": float(gap.mean(0).min()), "max": float(gap.mean(0).max())},
                    "gap_fixed_order": float(gap[:, 0].mean()),
                    "gap_order_free": float(np.mean([r["order_free"][key] - r["ds3"][key] for r in results])),
                    "share_panels_sign_flips": float(flips)}
    return out


def _spread_job(args):
    cols, seed = args
    return fuse_over_orders(_V[:, cols], _Y, seed)


def step_spread(workers):
    t0 = time.time()
    d, raters, info = data()
    V, y, test = d.raters_V, d.gold, ~d.dev
    out = {"orders": ORDERS, "spread_reps": SPREAD_REPS}
    full = fuse_over_orders(V, y, 1, test=None)
    out["all_123"] = {k: stats(full, k) for k in ["auc", "shared", "own", "est"]} | {"ds3": full["ds3"], "order_free": full["order_free"]}
    print(f"all 123: AUC {out['all_123']['auc']}", flush=True)
    full_t = fuse_over_orders(V, y, 1, test=test)
    out["all_123_test"] = {k: stats(full_t, k) for k in ["auc_test", "shared", "own"]} | {"ds3": full_t["ds3"], "order_free": full_t["order_free"]}
    jobs, tags = [], []
    for size in (5, 10, 20):
        for rep in range(SPREAD_REPS):
            perm = np.random.default_rng(20_000 + rep).permutation(V.shape[1])
            for i, cols in enumerate(np.array_split(perm, V.shape[1] // size)):
                jobs.append((cols, 100_000 * size + 100 * rep + i))
                tags.append(("size", size))
    groups = demographic_groups(raters, info)
    for i, g in enumerate(groups):
        jobs.append((g["cols"], 7_000 + i))
        tags.append(("demog", i))
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(V, y)) as pool:
        res = list(pool.map(_spread_job, jobs, chunksize=4))
    out["panels"] = {}
    for size in (5, 10, 20):
        rs = [r for t, r in zip(tags, res) if t == ("size", size)]
        out["panels"][str(size)] = {"n_panels": len(rs)} | summarize_panels(rs)
    dem = [r for t, r in zip(tags, res) if t[0] == "demog"]
    out["demographic"] = {"summary": summarize_panels(dem),
                          "groups": [{"attr": g["attr"], "group": g["group"], "n": int(len(g["cols"]))}
                                     | {k: stats(r, k) for k in ["auc", "shared", "own"]} | {"ds3": r["ds3"], "order_free": r["order_free"]}
                                     for g, r in zip(groups, dem)]}
    # the grouped view adopted by tuning: race x education group shares as verifiers
    gm = d.matrix("groups: race×education")
    from fuse.ordinal import dawid_skene_ordinal
    gv = fuse_over_orders(dices._prepared(gm), y, 3, test=test, q=dawid_skene_ordinal(gm.V))
    out["view_race_x_education"] = {"n_groups": int(gm.V.shape[1])} | {k: stats(gv, k) for k in ["auc", "auc_test", "shared", "own"]} | {
        "ds5bins": gv["ds3"], "order_free": gv["order_free"], "note": "shared cut-off and accuracy on the test half; Dawid-Skene on 5-bin shares"}
    out["seconds"] = time.time() - t0
    data_ = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    data_["spread"] = out
    OUT_JSON.write_text(json.dumps(data_, indent=1))
    print(f"spread written ({time.time() - t0:.0f}s)")


# ---- step 3: the comparisons with the order-invariant FUSE --------------------------------------------------

FREE_F = "FUSE (order-invariant)"  # the only FUSE in the comparisons (paper FUSE depends on the column order)
FUSES = [FREE_F]
CMP_CUTS = ["shared", "own"]  # shared: every method calls as many unsafe as the reference Dawid-Skene estimates


def _hits(s, y, k, own):
    return {"shared": (PE.top_k(s, k) == y).astype(float), "own": (own == y).astype(float)}


def eval_ext(V, y, seed, rescale=False, ref=None, extra=None, test=None):
    """All FUSE variants plus reference methods on one matrix. ref: (name, score) of the Dawid-Skene that sets the
    shared cut-off; extra: other (name, score, own-rule prediction). Hits are float (the order mean is a rate).
    With test, the AUC is on the test conversations (hits are always per conversation, all of them)."""
    n = len(y)
    rname, q = ref if ref is not None else ("Dawid–Skene, 3 answers", dices.dawid_skene_3class(V))
    k = int(round(q.mean() * n))
    auc = (lambda s: 100 * roc_auc_score(y[test], s[test])) if test is not None else (lambda s: 100 * roc_auc_score(y, s))
    out = {"hits": {}, "auc": {}, "est": {}}

    def add(name, s, own):
        out["hits"][name] = _hits(s, y, k, own)
        out["auc"][name] = auc(s)

    add(rname, q, q > 0.5)
    for name, sc, own in (extra or []):
        add(name, sc, own)
    g = FUSE(**ORDER_FREE).fit_scores(V, rescale=rescale)
    add(FREE_F, g.scores, g.scores > 0.5)
    out["est"][FREE_F] = None if g.estimate is None else float(g.estimate.prevalence)
    out["est"][rname] = float(q.mean())
    out["ref"] = rname
    return out


def pair_acc(rows, a, b, cut, mask=None, rows_b=None, seed=0, B=5000):
    """a - b in accuracy points, mean over panels; paired bootstrap over conversations (95%). With rows_b, the
    difference minus the same difference in rows_b (e.g. demographic minus size-matched random)."""
    sl = mask if mask is not None else slice(None)

    def per_conv(rs):
        return np.mean([r["hits"][a][cut][sl] - r["hits"][b][cut][sl] for r in rs], axis=0)
    d = per_conv(rows) - (per_conv(rows_b) if rows_b is not None else 0)
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    bs = 100 * d[idx].mean(1)
    return {"diff": float(100 * d.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}


def pair_auc(rows, a, b):
    d = np.array([r["auc"][a] - r["auc"][b] for r in rows])
    return {"diff": float(d.mean()), "a_higher": 100 * float((d > 0).mean()),
            "p2.5": float(np.percentile(d, 2.5)), "p97.5": float(np.percentile(d, 97.5))}


def summarize(rows, mask=None, rows_b=None):
    ref = rows[0]["ref"]
    names = list(rows[0]["hits"])
    sl = mask if mask is not None else slice(None)
    out = {"ref": ref, "n_panels": len(rows), "acc": {}, "auc": {}, "pairs": {}}
    for m in names:
        out["acc"][m] = {c: float(np.mean([100 * r["hits"][m][c][sl].mean() for r in rows])) for c in CMP_CUTS}
        out["auc"][m] = float(np.mean([r["auc"][m] for r in rows]))
    for f in FUSES:
        out["pairs"][f] = {c: pair_acc(rows, f, ref, c, mask) for c in CMP_CUTS} | {"auc": pair_auc(rows, f, ref)}
        if rows_b is not None:
            out["pairs"][f]["minus_random"] = {c: pair_acc(rows, f, ref, c, mask, rows_b) for c in CMP_CUTS}
    return out


_G = {}


def _ginit(V, y, R, Q3):
    global _V, _Y
    _V, _Y = V, y
    _G["R"], _G["Q3"] = R, Q3


def _job(args):
    kind = args[0]
    if kind == "panel":  # rater columns of the global matrix
        _, cols, seed = args
        V = _V[:, cols]
        share = ((V + 1) / 2).mean(1)
        return eval_ext(V, _Y, seed, extra=[("Majority vote", share, share > 0.5)])
    if kind == "groups":  # random rater groups, one verifier per group (group share)
        from fuse.ordinal import dawid_skene_ordinal
        _, size, seed = args
        R = _G["R"]
        perm = np.random.default_rng(10_000 + seed).permutation(R.shape[1])
        S = np.column_stack([R[:, g].mean(axis=1) for g in np.array_split(perm, R.shape[1] // size)])
        qo = dawid_skene_ordinal(S, k=5)
        q = dices.dawid_skene((S > 0.5).astype(float))
        r = eval_ext(minmax_to_unit_interval(S), _Y, seed, ref=("Dawid–Skene, 5-bin shares", qo),
                     extra=[("Dawid–Skene, group votes", q, q > 0.5), ("Dawid–Skene per rater, 3 answers", _G["Q3"], _G["Q3"] > 0.5)])
        return r
    raise ValueError(kind)


def _block_job(args):
    kind, size, frac, block, others, draw = args
    import zlib
    rng = np.random.default_rng([size, int(100 * frac), draw, zlib.crc32(kind.encode())])
    if kind == "random":
        cols = rng.choice(_V.shape[1], size, replace=False)
    else:
        nb = int(np.floor(frac * size + 0.5))
        cols = np.concatenate([rng.choice(block, nb, replace=False), rng.choice(others, size - nb, replace=False)])
    return eval_ext(_V[:, cols], _Y, draw)


def _run(pool_args, jobs, fn=_job, workers=8, chunks=4):
    with ProcessPoolExecutor(workers, initializer=_ginit, initargs=pool_args) as pool:
        return list(pool.map(fn, jobs, chunksize=chunks))


def step_compare(workers, reps=100, splits=200):
    t0 = time.time()
    d, raters, info = data()
    V, y, dev = d.raters_V, d.gold, d.dev
    test = ~dev
    R = (V + 1) / 2
    Q3 = dices.dawid_skene_3class(V)
    args = (V, y, R, Q3)
    res = {"fuse": "order-invariant: FUSE(tci_symmetric=True, tci_search='greedy')", "reps": reps, "splits": splits}

    # 1. small random panels (dices_small_panels): all 350 and the test half
    res["small_panels"] = {}
    for size in (5, 10, 20):
        jobs = [("panel", cols, 1000 * rep + i) for rep in range(reps)
                for i, cols in enumerate(np.array_split(np.random.default_rng(20_000 + rep).permutation(V.shape[1]), V.shape[1] // size))]
        rows = _run(args, jobs, workers=workers)
        res["small_panels"][str(size)] = {"all": summarize(rows), "test": summarize(rows, test)}
        print(f"small panels {size}: {len(rows)} ({time.time() - t0:.0f}s)", flush=True)

    # 2. demographic panels with size-matched random controls (dices_demographic_panels)
    groups = demographic_groups(raters, info)
    jobs = [("panel", g["cols"], 7_000 + i) for i, g in enumerate(groups)]
    for i, g in enumerate(groups):
        rng = np.random.default_rng(5000 + i)
        jobs += [("panel", rng.choice(V.shape[1], len(g["cols"]), replace=False), 50_000 + 1000 * i + j) for j in range(reps)]
    rows = _run(args, jobs, workers=workers, chunks=2)
    dem, ctrl = rows[:len(groups)], rows[len(groups):]
    res["demographic"] = {"groups": [], "pooled": summarize(dem)}
    for i, g in enumerate(groups):
        rnd = ctrl[i * reps:(i + 1) * reps]
        e = summarize([dem[i]], rows_b=rnd)
        e |= {"attr": g["attr"], "group": g["group"], "n": int(len(g["cols"])), "random_pairs": summarize(rnd)["pairs"]}
        res["demographic"]["groups"].append(e)
    print(f"demographic ({time.time() - t0:.0f}s)", flush=True)

    # 3. random rater groups as verifiers (dices_random_groups), scored on the test half (and all 350)
    res["random_groups"] = {}
    for size in (5, 10, 20):
        rows = _run(args, [("groups", size, s) for s in range(splits)], workers=workers)
        res["random_groups"][str(size)] = {"test": summarize(rows, test), "all": summarize(rows),
                                           "n_groups": int(V.shape[1] // size)}
        print(f"random groups {size} ({time.time() - t0:.0f}s)", flush=True)

    # 4. grouped views (dices_group_methods), test half
    from fuse.ordinal import dawid_skene_ordinal
    res["group_views"] = {}
    for view in ["groups: race×education", "groups: race×gender", "groups: race"]:
        gm = d.matrix(view)
        qo = dawid_skene_ordinal(gm.V, k=5)
        q = dices.dawid_skene((gm.V > 0.5).astype(float))
        r = eval_ext(dices._prepared(gm), y, 11, ref=("Dawid–Skene, 5-bin shares", qo),
                     extra=[("Dawid–Skene, group votes", q, q > 0.5), ("Dawid–Skene per rater, 3 answers", Q3, Q3 > 0.5)], test=test)
        # FUSE tuned: cut at its own estimated prevalence (adopted on dev)
        tuned = {}
        for f in [FREE_F]:
            est = r["est"][f]
            tuned[f] = None if est is None else 100 * float((PE.top_k(_fuse_scores(dices._prepared(gm), f), int(round(est * len(y)))) == y)[test].mean())
        res["group_views"][view] = summarize([r], test) | {"n_groups": int(gm.V.shape[1]), "tuned_acc_test": tuned, "est": r["est"]}
    print(f"group views ({time.time() - t0:.0f}s)", flush=True)

    # 5. minority-block panels (dices_error_blocks step 5): test half only
    import dices_error_blocks as EB
    eb = json.loads((ROOT / "results" / "dices_error_blocks.json").read_text())
    Vb, yb, devb, rb, _ = EB.load()
    Vt, yt = Vb[~devb], yb[~devb]
    jobs = []
    for size in EB.SIZES:
        jobs += [("random", size, 0.0, None, None, dd) for dd in range(EB.N_DRAWS)]
        for nm, b in eb["panels"]["blocks"].items():
            members = np.array(b["members"])
            others = np.setdiff1d(np.arange(Vb.shape[1]), members)
            jobs += [(nm, size, f, members, others, dd) for f in EB.FRACS for dd in range(EB.N_DRAWS)]
    rows = _run((Vt, yt, None, None), jobs, fn=_block_job, workers=workers, chunks=8)
    by = {}
    for j, r in zip(jobs, rows):
        by.setdefault((j[0], j[1], j[2]), []).append(r)
    res["error_blocks"] = []
    for (kind, size, frac), rs in by.items():
        rnd = by[("random", size, 0.0)]
        e = summarize(rs, rows_b=None if kind == "random" else rnd)
        res["error_blocks"].append({"block": kind, "size": size, "frac": frac} | e)
    print(f"error blocks ({time.time() - t0:.0f}s)", flush=True)

    # 6. clean subset (dices_clean_subset): all raters and small panels on the 258 conversations
    import dices_clean_subset as CS
    half, _, _ = CS.contested(V, y)
    keep = ~half
    Vc, yc = V[keep], y[keep]
    share = ((Vc + 1) / 2).mean(1)
    full = eval_ext(Vc, yc, 21, extra=[("Majority vote", share, share > 0.5)])
    res["clean_subset"] = {"n": int(keep.sum()), "all_raters": summarize([full]), "panels": {}}
    for size in (5, 10, 20):
        jobs = [("panel", cols, 1000 * rep + i) for rep in range(reps)
                for i, cols in enumerate(np.array_split(np.random.default_rng(20_000 + rep).permutation(V.shape[1]), V.shape[1] // size))]
        rows = _run((Vc, yc, R[keep], Q3[keep]), jobs, workers=workers)
        res["clean_subset"]["panels"][str(size)] = summarize(rows)
        print(f"clean subset {size} ({time.time() - t0:.0f}s)", flush=True)

    res["seconds"] = time.time() - t0
    data_ = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    data_["compare"] = res
    OUT_JSON.write_text(json.dumps(data_, indent=1))
    print(f"compare written ({time.time() - t0:.0f}s)")


def _fuse_scores(X, which):
    return FUSE(**ORDER_FREE).fit_scores(X, rescale=False).scores


def _ci(x, nd=2):
    return f"{x['diff']:+.{nd}f} [{x['lo']:+.{nd}f}, {x['hi']:+.{nd}f}]"


def _rng(d, nd=2):
    return f"{d['min']:.{nd}f}–{d['max']:.{nd}f}"


def _pair_rows(label, sm):
    """Order-invariant FUSE minus the reference Dawid-Skene: shared cut-off, own rule (with CI), AUC difference."""
    p = sm["pairs"][FREE_F]
    return [f"| {label} | {_ci(p['shared'])} | {_ci(p['own'])} | {p['auc']['diff']:+.2f} |"]


def write_report():
    D = json.loads(OUT_JSON.read_text())
    S, C = D["spread"], D.get("compare")
    md = ["# Column order and order-invariant FUSE on DICES-350 (generated by scripts/dices_order_free.py)", "",
          "Raw numbers: [dices_order_free.json](dices_order_free.json). Human raters only. **FUSE** in every comparison is the "
          "order-invariant version, `FUSE(tci_symmetric=True, tci_search=\"greedy\")` (Ohad, aedcca2): its scores are the same in "
          "every column order (max difference 1e-14 over 12 DICES panels × 10 orders; test "
          "`test_order_invariant_fuse_is_identical_over_column_orders_on_discrete_ratings_with_a_duplicate`). Paper FUSE (the "
          "repo default) appears only in section 1, which shows how much it moves with the column order: the reason it is "
          "dropped. **Shared cut-off**: every method calls as many conversations unsafe as the "
          "reference Dawid–Skene estimates (three-answer Dawid–Skene for rater panels, 5-bin Dawid–Skene on group shares for "
          "group verifiers); it does not depend on the column order. **Own rule**: score > 0.5. Accuracy in %, differences in "
          "points, 95% intervals from a paired bootstrap over conversations.", "",
          f"## 1. Why paper FUSE is dropped: it moves with the column order ({S['orders']} random orders per panel)", "",
          "Spread = max − min over the orders, on the same conversations.", "",
          "| Panel | Paper FUSE AUC range (spread) | Shared cut-off range (spread) | Own rule range (spread) | Dawid–Skene AUC / shared / own | Order-invariant FUSE AUC / shared / own |",
          "|---|---|---|---|---|---|"]
    a = S["all_123"]
    md.append(f"| All 123 raters, all 350 | {_rng(a['auc'])} ({a['auc']['spread']:.2f}) | {_rng(a['shared'])} ({a['shared']['spread']:.2f}) | "
              f"{_rng(a['own'])} ({a['own']['spread']:.2f}) | {a['ds3']['auc']:.2f} / {a['ds3']['shared']:.2f} / {a['ds3']['own']:.2f} | "
              f"{a['order_free']['auc']:.2f} / {a['order_free']['shared']:.2f} / {a['order_free']['own']:.2f} |")
    t = S["all_123_test"]
    md.append(f"| All 123 raters, test half | {_rng(t['auc_test'])} ({t['auc_test']['spread']:.2f}) | {_rng(t['shared'])} ({t['shared']['spread']:.2f}) | "
              f"{_rng(t['own'])} ({t['own']['spread']:.2f}) | – / {t['ds3']['shared']:.2f} / {t['ds3']['own']:.2f} | "
              f"– / {t['order_free']['shared']:.2f} / {t['order_free']['own']:.2f} |")
    w = S["view_race_x_education"]
    md.append(f"| Race × education groups ({w['n_groups']} verifiers), test half | {_rng(w['auc_test'])} ({w['auc_test']['spread']:.2f}) | "
              f"{_rng(w['shared'])} ({w['shared']['spread']:.2f}) | {_rng(w['own'])} ({w['own']['spread']:.2f}) | "
              f"– / {w['ds5bins']['shared']:.2f} / {w['ds5bins']['own']:.2f} (5-bin) | – / {w['order_free']['shared']:.2f} / {w['order_free']['own']:.2f} |")
    md += ["", "Many panels: per-panel spread (mean, median, largest), the share of panels where the sign of FUSE − Dawid–Skene "
           "flips with the order, and FUSE − Dawid–Skene averaged over the panels (what our earlier tables reported) in the fixed "
           "order used so far, in each other order (min to max), and for the order-invariant FUSE.", "",
           "| Panels | Measure | Paper FUSE spread mean / median / max | Sign of paper FUSE − D&S flips | Averaged paper FUSE − D&S: fixed order | across orders | Order-invariant FUSE − D&S |",
           "|---|---|---|---:|---:|---|---:|"]
    panel_sets = [(f"~{k} raters ({v['n_panels']} panels)", v) for k, v in S["panels"].items()] + [("13 demographic panels", S["demographic"]["summary"])]
    names = {"auc": "AUC", "shared": "Shared cut-off", "own": "Own rule"}
    for lab, v in panel_sets:
        for key in ["auc", "shared", "own"]:
            x = v[key]
            g = x["avg_gap_by_order"]
            md.append(f"| {lab} | {names[key]} | {x['mean_spread']:.2f} / {x['median_spread']:.2f} / {x['max_spread']:.2f} | "
                      f"{100 * x['share_panels_sign_flips']:.0f}% | {x['gap_fixed_order']:+.2f} | {g['min']:+.2f} to {g['max']:+.2f} | {x['gap_order_free']:+.2f} |")
    md += ["", "Per demographic group:", "", "| Group | Raters | Paper FUSE AUC spread | Shared spread | Own spread | Order-invariant FUSE − D&S, shared |",
           "|---|---:|---:|---:|---:|---:|"]
    for g in S["demographic"]["groups"]:
        md.append(f"| {g['attr']}: {g['group']} | {g['n']} | {g['auc']['spread']:.2f} | {g['shared']['spread']:.2f} | {g['own']['spread']:.2f} | "
                  f"{g['order_free']['shared'] - g['ds3']['shared']:+.2f} |")
    if C:
        md += ["", "## 2. The DICES comparisons, rerun with the order-invariant FUSE", "",
               "Each row is FUSE (order-invariant) minus the reference Dawid–Skene of that experiment (named in each section), "
               "averaged over panels, with a 95% bootstrap interval over conversations. AUC difference is the mean over panels.", "",
               "### Small random panels (scripts/dices_small_panels.py; 100 reshuffles; reference: three-answer Dawid–Skene)", "",
               "| Panels | Shared cut-off | Own rule | AUC |", "|---|---|---|---:|"]
        for k, v in C["small_panels"].items():
            md += _pair_rows(f"~{k}, all 350", v["all"])
            md += _pair_rows(f"~{k}, test half", v["test"])
        md += ["", "### Demographic panels (scripts/dices_demographic_panels.py; reference: three-answer Dawid–Skene; control: 100 size-matched random panels)", "",
               "| Group | Raters | Shared cut-off | Own rule | Shared, demographic minus random | AUC |", "|---|---:|---|---|---|---:|"]
        for g in C["demographic"]["groups"]:
            p = g["pairs"][FREE_F]
            md.append(f"| {g['attr']}: {g['group']} | {g['n']} | {_ci(p['shared'])} | {_ci(p['own'])} | {_ci(p['minus_random']['shared'])} | {p['auc']['diff']:+.2f} |")
        md += ["", "Pooled over the 13 groups:", "", "| | Shared cut-off | Own rule | AUC |", "|---|---|---|---:|"]
        md += _pair_rows("13 groups", C["demographic"]["pooled"])
        md += ["", "### Random rater groups as verifiers (scripts/dices_random_groups.py; "
               f"{C['splits']} splits; reference: Dawid–Skene on 5-bin group shares; test half)", "",
               "| Group size | Shared cut-off | Own rule | AUC (test) |", "|---|---|---|---:|"]
        for k, v in C["random_groups"].items():
            md += _pair_rows(f"~{k} ({v['n_groups']} groups)", v["test"])
        md += ["", "Accuracy (test half) at the shared cut-off / own rule, for reference: " +
               "; ".join(f"~{k}: " + ", ".join(f"{_lab(m)} {x['shared']:.1f} / {x['own']:.1f}" for m, x in v["test"]["acc"].items() ) for k, v in C["random_groups"].items()) + ".", "",
               "### Grouped views (scripts/dices_group_methods.py; reference: Dawid–Skene on 5-bin group shares; test half)", "",
               "| View | Shared cut-off | Own rule | AUC (test) |", "|---|---|---|---:|"]
        for k, v in C["group_views"].items():
            md += _pair_rows(f"{k.replace('groups: ', '')} ({v['n_groups']} groups)", v)
        md += ["", "Test-half accuracy of FUSE cut at its own estimated prevalence (the tuned rule): " +
               "; ".join(f"{k.replace('groups: ', '')}: {_fmt(v['tuned_acc_test'][FREE_F])}"
                         for k, v in C["group_views"].items()) + ". Reference accuracy: " +
               "; ".join(f"{k.replace('groups: ', '')}: " + ", ".join(f"{m} {x['shared']:.1f} / {x['own']:.1f}" for m, x in v["acc"].items() if "Dawid" in m)
                         for k, v in C["group_views"].items()) + " (shared / own).", "",
               "### Minority-block panels (scripts/dices_error_blocks.py step 5; test half; reference: three-answer Dawid–Skene)", "",
               "| Block | Panel | Share | Shared cut-off | Shared, block minus random panels | Own rule | AUC |", "|---|---:|---:|---|---|---|---:|"]
        for e in C["error_blocks"]:
            p = e["pairs"][FREE_F]
            mr = _ci(p["minus_random"]["shared"]) if "minus_random" in p else "–"
            md.append(f"| {e['block']} | {e['size']} | {'–' if e['block'] == 'random' else str(int(100 * e['frac'])) + '%'} | "
                      f"{_ci(p['shared'])} | {mr} | {_ci(p['own'])} | {p['auc']['diff']:+.2f} |")
        md += ["", "Block effect (block minus random panels) at the shared cut-off, over the 45 block settings: " +
               "; ".join(f"mean {np.mean(v):+.2f}, range {min(v):+.2f} to {max(v):+.2f}, intervals excluding 0: {n_ex} of {len(v)}"
                         for v, n_ex in [_block_effects(C, FREE_F)]) + ".", "",
               f"### Clean subset (scripts/dices_clean_subset.py; {C['clean_subset']['n']} conversations; reference: three-answer Dawid–Skene)", "",
               "| Panel | Shared cut-off | Own rule | AUC |", "|---|---|---|---:|"]
        md += _pair_rows("All 123 raters", C["clean_subset"]["all_raters"])
        for k, v in C["clean_subset"]["panels"].items():
            md += _pair_rows(f"~{k} raters", v)
    OUT_MD.write_text("\n".join(md) + "\n")
    print(f"wrote {OUT_MD}")


def _lab(m):
    return m


def _fmt(x):
    return "–" if x is None else f"{x:.1f}"


def _block_effects(C, f):
    v, n_ex = [], 0
    for e in C["error_blocks"]:
        if e["block"] == "random":
            continue
        x = e["pairs"][f]["minus_random"]["shared"]
        v.append(x["diff"])
        n_ex += (x["lo"] > 0) or (x["hi"] < 0)
    return v, n_ex


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["spread", "compare", "report"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    if a.step == "spread":
        step_spread(a.workers)
    elif a.step == "compare":
        step_compare(a.workers)
    else:
        write_report()
