"""Does a label-free threshold fix order-free FUSE's accuracy?

On the method map's panels (Best-of-N excluded), every method's per-item score is turned into a yes/no
decision in four ways, and accuracy is measured against the gold label:

  0.5       the current rule (probability > 0.5; mean z-score has no such rule)
  prev_ds   label-free: estimate the share of "yes" items as Dawid-Skene's class prior (mean D&S
            posterior), and call that share of items with the highest scores "yes"
  prev_mv   label-free: the same, with the share estimated by majority vote
  oracle    NOT label-free: the threshold that maximises accuracy against the gold labels. Only a
            ceiling (how much room the method's ranking leaves), never a method.

Ties at the cut are split in expectation (the tied items are called "yes" with the fraction that makes
the share exact), so the result does not depend on item order.

Same panels and draws as run.py; panels where all six methods ran are summarised (stability.py's set).
Writes threshold.json and threshold.txt. Data: run.py's loaders (scripts/dataset_cards.py cache).
Usage: python threshold.py [--cache PATH]   (PATH: an existing .cache/dataset_cards to avoid downloads)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402

METHODS = run.METHODS
RULES = ["0.5", "prev_ds", "prev_mv", "oracle"]


def acc_share(s, y, share):
    """Expected accuracy when the top `share` of items by score are called yes (ties split)."""
    n = len(s); k = share * n
    order = np.sort(s)[::-1]
    if k <= 0:
        return 100 * float((~y).mean())
    if k >= n:
        return 100 * float(y.mean())
    t = order[int(np.ceil(k)) - 1]
    above, tie = s > t, s == t
    q = (k - above.sum()) / tie.sum()           # fraction of tied items called yes
    hit = (above & y).sum() + (~above & ~tie & ~y).sum() + q * (tie & y).sum() + (1 - q) * (tie & ~y).sum()
    return 100 * float(hit / n)


def acc_05(name, s, y):
    if name == "Mean z-score":
        return None
    return run.accuracy(name, s, y)


def acc_oracle(s, y):
    best = 0.0
    for t in np.unique(s):
        for share in ((s > t).mean(), (s >= t).mean()):
            best = max(best, acc_share(s, y, share))
    return best


def panel(spec):
    out = {m: {r: [] for r in RULES} for m in METHODS}
    prev = {"true": [], "ds": [], "mv": []}
    for V, y in spec.draws:
        y = np.asarray(y, bool)
        res = run.all_methods(V, spec)
        ds = res["Dawid-Skene"][0]; mv = res["Majority vote"][0]
        p_ds = float(np.mean(ds)); p_mv = float(np.mean(np.where(mv == 0.5, 0.5, mv > 0.5)))
        prev["true"].append(float(y.mean())); prev["ds"].append(p_ds); prev["mv"].append(p_mv)
        for m in METHODS:
            s = res[m][0]
            if s is None:
                for r in RULES:
                    out[m][r].append(None)
                continue
            s = np.asarray(s, float)
            out[m]["0.5"].append(acc_05(m, s, y))
            out[m]["prev_ds"].append(acc_share(s, y, p_ds))
            out[m]["prev_mv"].append(acc_share(s, y, p_mv))
            out[m]["oracle"].append(acc_oracle(s, y))
    mean = lambda v: None if any(x is None for x in v) else float(np.mean(v))  # noqa: E731
    return {"dataset": spec.dataset, "panel": spec.panel, "draws": len(spec.draws),
            "prevalence": {k: float(np.mean(v)) for k, v in prev.items()},
            "accuracy": {m: {r: mean(out[m][r]) for r in RULES} for m in METHODS}}


def criteria(recs, rule, methods):
    gaps = {m: [] for m in methods}
    for r in recs:
        a = {m: r["accuracy"][m][rule] for m in methods}
        b = max(a.values())
        for m in methods:
            gaps[m].append(b - a[m])
    return {m: {"mean": float(np.mean(g)), "worst": float(np.max(g)), "within2_pct": 100 * float(np.mean(np.array(g) <= 2))}
            for m, g in gaps.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache")
    args = ap.parse_args()
    if args.cache:
        run.DC.CACHE = Path(args.cache)
    specs = run.crowd_panels() + run.group_panels() + run.mixed_panels()
    recs = []
    for s in specs:
        r = panel(s)
        recs.append(r)
        f = r["accuracy"]["Order-free FUSE"]
        print(f"{s.panel[:55]:55} FUSE 0.5 {f['0.5'] if f['0.5'] is None else round(f['0.5'], 1)}  prev_ds "
              f"{f['prev_ds'] if f['prev_ds'] is None else round(f['prev_ds'], 1)}", flush=True)
    six = [r for r in recs if all(r["accuracy"][m]["prev_ds"] is not None for m in METHODS)]
    five = [m for m in METHODS if m != "Mean z-score"]
    S = {"panels": len(six), "datasets": len({r["dataset"] for r in six}), "records": recs}
    S["criteria"] = {"0.5 (5 methods)": criteria(six, "0.5", five)}
    for rule in ("prev_ds", "prev_mv", "oracle"):
        S["criteria"][f"{rule} (6 methods)"] = criteria(six, rule, METHODS)
    # the comparison that matters: FUSE with a label-free cut vs D&S as it is used (0.5)
    F = np.array([r["accuracy"]["Order-free FUSE"]["prev_ds"] for r in six])
    D = np.array([r["accuracy"]["Dawid-Skene"]["0.5"] for r in six])
    F5 = np.array([r["accuracy"]["Order-free FUSE"]["0.5"] for r in six])
    ds_names = np.array([r["dataset"] for r in six]); names = sorted(set(ds_names))
    rng = np.random.default_rng(0); boots = []
    for _ in range(10000):
        pick = rng.choice(names, len(names))
        idx = np.concatenate([np.where(ds_names == n)[0] for n in pick])
        boots.append(float(np.mean(F[idx] - D[idx])))
    S["fuse_prev_ds_vs_ds_05"] = {"mean_diff": float(np.mean(F - D)), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                 "fuse_better": int((F > D + 1e-9).sum()), "ds_better": int((D > F + 1e-9).sum()),
                                 "fuse_05_mean": float(F5.mean()), "fuse_prev_ds_mean": float(F.mean()), "ds_05_mean": float(D.mean()),
                                 "fuse_gain_from_cut": float(np.mean(F - F5)), "panels_where_cut_hurts_fuse_by_gt1": int((F < F5 - 1).sum())}
    json.dump(S, open(HERE / "threshold.json", "w"), indent=1)

    L = [f"Threshold check on {S['panels']} panels from {S['datasets']} datasets where all six methods ran (accuracy, %).", ""]
    for name, C in S["criteria"].items():
        L += [f"Rule {name}: gap to the best method under the same rule", f"  {'method':18} {'mean':>6} {'worst':>6} {'<=2':>6}"]
        for m, c in sorted(C.items(), key=lambda kv: kv[1]["mean"]):
            L.append(f"  {run.SHORT.get(m, m):18} {c['mean']:6.2f} {c['worst']:6.1f} {c['within2_pct']:5.0f}%")
        L.append("")
    c = S["fuse_prev_ds_vs_ds_05"]
    L += ["Order-free FUSE with the D&S-prior cut vs Dawid-Skene at 0.5 (the way each would be used):",
          f"  mean accuracy: FUSE at 0.5 {c['fuse_05_mean']:.2f}, FUSE with cut {c['fuse_prev_ds_mean']:.2f}, D&S at 0.5 {c['ds_05_mean']:.2f}",
          f"  FUSE with cut minus D&S: {c['mean_diff']:+.2f} points, 95% bootstrap over datasets [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]",
          f"  FUSE better on {c['fuse_better']} panels, D&S better on {c['ds_better']}",
          f"  the cut changes FUSE's accuracy by {c['fuse_gain_from_cut']:+.2f} on average; it lowers it by more than 1 point on {c['panels_where_cut_hurts_fuse_by_gt1']} panels",
          "", "Per panel (accuracy): FUSE 0.5 / FUSE prev_ds / FUSE oracle | D&S 0.5 / D&S prev_ds | true prevalence, D&S estimate"]
    for r in six:
        a = r["accuracy"]; p = r["prevalence"]
        L.append(f"  {r['panel'][:52]:52} {a['Order-free FUSE']['0.5']:5.1f} {a['Order-free FUSE']['prev_ds']:5.1f} {a['Order-free FUSE']['oracle']:5.1f} | "
                 f"{a['Dawid-Skene']['0.5']:5.1f} {a['Dawid-Skene']['prev_ds']:5.1f} | {p['true']:.2f} {p['ds']:.2f}")
    open(HERE / "threshold.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
