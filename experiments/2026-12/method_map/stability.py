"""Is order-free FUSE the least risky method, and on which kinds of panel should each method be used?

Reads output.json (written by run.py) and asks, on the 36 real panels where all six methods ran:
  1. Several stability criteria: mean gap, worst gap, share of panels within 1 and 2 points,
     mean of the 4 worst gaps, and the same with every dataset weighted equally.
  2. Leave one dataset out: does the ranking survive dropping any one dataset?
  3. Bootstrap over datasets (resample the datasets with replacement): how often is each method
     the one with the smallest mean gap / smallest worst gap?
  4. The same criteria on accuracy instead of AUC (five methods: mean z-score has no threshold).
  5. Regimes by panel descriptors: which method has the smallest mean and worst gap in each regime.
A gap is the method's score minus the best score on that panel, in points (best = 0).
No new runs: everything is computed from output.json.

Usage: python experiments/2026-12/method_map/stability.py > experiments/2026-12/method_map/stability.txt
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
D = json.loads((HERE / "output.json").read_text())
METHODS = D["settings"]["methods"]
SHORT = {"Majority vote": "MV", "Mean z-score": "Mean z", "Dawid-Skene": "D&S",
         "Detector + D&S": "Det+D&S", "Jaffe + D&S": "Jaffe+D&S", "Order-free FUSE": "OF-FUSE"}
R = [r for r in D["records"] if r["kind"] != "bon" and all(r["scores"].get(m) is not None for m in METHODS)]


def gaps(recs, methods, key="scores"):
    G = np.array([[r[key][m] for m in methods] for r in recs], float)
    return G.max(1, keepdims=True) - G


def criteria(G, ds):
    """Rows: methods. Columns: mean, worst, within 1, within 2, mean of 4 worst, dataset-weighted mean, dataset-weighted worst."""
    out = []
    names = sorted(set(ds))
    for j in range(G.shape[1]):
        g = G[:, j]
        per_ds = [g[ds == d] for d in names]
        out.append([g.mean(), g.max(), (g <= 1).mean() * 100, (g <= 2).mean() * 100, np.sort(g)[-4:].mean(),
                    np.mean([x.mean() for x in per_ds]), np.mean([x.max() for x in per_ds])])
    return np.array(out)


def table(G, ds, methods, title):
    C = criteria(G, ds)
    print(f"\n{title} ({G.shape[0]} panels, {len(set(ds))} datasets)")
    print(f"  {'method':<10} {'mean':>6} {'worst':>6} {'<=1 %':>6} {'<=2 %':>6} {'4 worst':>8} {'ds-mean':>8} {'ds-worst':>9}")
    for m, c in zip(methods, C):
        print(f"  {SHORT[m]:<10} {c[0]:>6.2f} {c[1]:>6.1f} {c[2]:>6.0f} {c[3]:>6.0f} {c[4]:>8.2f} {c[5]:>8.2f} {c[6]:>9.2f}")
    labels = ["mean", "worst", "<=1 %", "<=2 %", "4 worst", "ds-mean", "ds-worst"]
    best = [int(np.argmax(C[:, k])) if "%" in labels[k] else int(np.argmin(C[:, k])) for k in range(C.shape[1])]
    print("  best on each criterion: " + ", ".join(f"{l} {SHORT[methods[b]]}" for l, b in zip(labels, best)))
    return C


ds = np.array([r["dataset"] for r in R])
G = gaps(R, METHODS)
print("Stability of six label-free methods on the real panels of output.json")
table(G, ds, METHODS, "1. AUC, all six methods")

print("\n2. Leave one dataset out (AUC): method with the smallest mean gap / smallest worst gap / most panels within 2")
wins = {k: {} for k in ("mean", "worst", "within2")}
for d in sorted(set(ds)):
    k = ds != d
    C = criteria(G[k], ds[k])
    w = (SHORT[METHODS[int(np.argmin(C[:, 0]))]], SHORT[METHODS[int(np.argmin(C[:, 1]))]], SHORT[METHODS[int(np.argmax(C[:, 3]))]])
    for key, v in zip(wins, w):
        wins[key][v] = wins[key].get(v, 0) + 1
    print(f"  without {d:<36} ({(~k).sum():>2} panels): mean {w[0]:<9} worst {w[1]:<9} within 2 {w[2]}")
for key, v in wins.items():
    print(f"  {key}: " + ", ".join(f"{m} {c}" for m, c in sorted(v.items(), key=lambda x: -x[1])))

print(f"\n3. Bootstrap over datasets (AUC), 10,000 resamples of the {len(set(ds))} datasets with replacement")
rng = np.random.default_rng(0)
names = sorted(set(ds))
idx = {d: np.flatnonzero(ds == d) for d in names}
B = 10000
cnt_mean = np.zeros(len(METHODS)); cnt_worst = np.zeros(len(METHODS)); cnt_w2 = np.zeros(len(METHODS))
diff = []  # D&S mean gap minus OF-FUSE mean gap
jf, jd = METHODS.index("Order-free FUSE"), METHODS.index("Dawid-Skene")
for _ in range(B):
    pick = rng.choice(names, len(names), replace=True)
    rows = np.concatenate([idx[d] for d in pick])
    g = G[rows]
    cnt_mean[np.argmin(g.mean(0))] += 1
    cnt_worst[np.argmin(g.max(0))] += 1
    cnt_w2[np.argmax((g <= 2).mean(0))] += 1
    diff.append(g[:, jd].mean() - g[:, jf].mean())
lo, hi = np.percentile(diff, [2.5, 97.5])
print(f"  {'method':<10} {'smallest mean':>14} {'smallest worst':>15} {'most within 2':>14}")
for m, a, b, c in zip(METHODS, cnt_mean, cnt_worst, cnt_w2):
    print(f"  {SHORT[m]:<10} {a / B * 100:>13.0f}% {b / B * 100:>14.0f}% {c / B * 100:>13.0f}%")
print(f"  D&S mean gap minus OF-FUSE mean gap: {np.mean(diff):.2f} points, 95% interval [{lo:.2f}, {hi:.2f}]")
print("  (ties on 'smallest worst' go to the first method in the list; resampling panels within a dataset is not done)")

M5 = [m for m in METHODS if m != "Mean z-score"]
R5 = [r for r in R if all((r.get("accuracy") or {}).get(m) is not None for m in M5)]
ds5 = np.array([r["dataset"] for r in R5])
table(gaps(R5, M5, "accuracy"), ds5, M5, "4. Accuracy instead of AUC, five methods (mean z-score has no threshold)")

print("\n5. Regimes by panel descriptors (AUC): mean gap / worst gap per method; * = smallest in the regime")
qsd = np.array([r["quality_sd"] for r in R]); ce = np.array([r["cond_err_mean"] for r in R])
nr = np.array([r["n_raters"] for r in R]); miss = np.array([r["pct_missing"] for r in R])
mixed = np.array([r["kind"] == "mixed" and not r["panel"].startswith(("SummEval", "LLMJudge")) for r in R])
llm_only = np.array([r["panel"].startswith(("SummEval", "LLMJudge")) or "LLMs only" in r["panel"] for r in R])
REG = [
    ("needs no labels", "humans and LLMs in one panel", mixed & ~llm_only),
    ("needs no labels", "humans only (or groups)", ~mixed & ~llm_only),
    ("needs no labels", "LLMs only", llm_only),
    ("needs no labels", "10 raters or fewer", nr <= 10),
    ("needs no labels", "more than 10 raters", nr > 10),
    ("needs labels", "error correlation below 0.2", ce < 0.2),
    ("needs labels", "error correlation 0.2 or more", ce >= 0.2),
    ("needs labels", "quality spread 10 or more", qsd >= 10),
    ("needs labels", "quality spread below 10", qsd < 10),
    ("needs labels", "spread >= 10 and correlation < 0.2", (qsd >= 10) & (ce < 0.2)),
    ("needs labels", "spread < 10 and correlation >= 0.2", (qsd < 10) & (ce >= 0.2)),
    ("needs labels", "spread < 10 and correlation < 0.2", (qsd < 10) & (ce < 0.2)),
]
print(f"  {'regime':<38} {'n':>3}  " + "  ".join(f"{SHORT[m]:>11}" for m in METHODS))
regimes = []
for kind, name, k in REG:
    if k.sum() == 0:
        continue
    g = G[k]; mean, worst = g.mean(0), g.max(0)
    bm, bw = int(np.argmin(mean)), int(np.argmin(worst))
    cells = [f"{mean[j]:>4.1f}{'*' if j == bm else ' '}/{worst[j]:>4.1f}{'*' if j == bw else ' '}" for j in range(len(METHODS))]
    print(f"  {name:<38} {k.sum():>3}  " + "  ".join(f"{c:>11}" for c in cells) + f"   [{kind}]")
    regimes.append(dict(kind=kind, regime=name, n=int(k.sum()), mean={m: round(float(mean[j]), 2) for j, m in enumerate(METHODS)},
                        worst={m: round(float(worst[j]), 2) for j, m in enumerate(METHODS)},
                        best_mean=METHODS[bm], best_worst=METHODS[bw]))

summary = dict(panels=len(R), datasets=len(set(ds)), methods=METHODS,
               criteria_auc={m: dict(zip(["mean", "worst", "within1_pct", "within2_pct", "mean_4_worst", "ds_mean", "ds_worst"],
                                         [round(float(x), 2) for x in c])) for m, c in zip(METHODS, criteria(G, ds))},
               leave_one_out=wins,
               bootstrap=dict(resamples=B, smallest_mean_pct={m: round(float(a / B * 100), 1) for m, a in zip(METHODS, cnt_mean)},
                              smallest_worst_pct={m: round(float(a / B * 100), 1) for m, a in zip(METHODS, cnt_worst)},
                              most_within2_pct={m: round(float(a / B * 100), 1) for m, a in zip(METHODS, cnt_w2)},
                              ds_minus_fuse_mean_gap=dict(mean=round(float(np.mean(diff)), 2), lo=round(float(lo), 2), hi=round(float(hi), 2))),
               criteria_accuracy={m: dict(zip(["mean", "worst", "within1_pct", "within2_pct", "mean_4_worst", "ds_mean", "ds_worst"],
                                              [round(float(x), 2) for x in c])) for m, c in zip(M5, criteria(gaps(R5, M5, "accuracy"), ds5))},
               accuracy_panels=len(R5), regimes=regimes)
(HERE / "stability.json").write_text(json.dumps(summary, indent=1))
