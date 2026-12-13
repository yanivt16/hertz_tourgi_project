"""Why does detector + Dawid-Skene collapse on Tornberg with 3 humans + tiny LLMs?
    python check.py REPO TORNBERG_DIR
"""
import sys, glob, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1] + "/src")
T = Path(sys.argv[2])
from fuse.clustering import residual_groups, collapse_groups
from fuse.ordinal import dawid_skene_ordinal
from sklearn.metrics import roc_auc_score

m = pd.read_csv(T / "data" / "MTURK.csv"); m["v"] = (m["answer"] == "democrat").astype(float)
W = m.groupby(["id", "workerid"])["v"].mean().unstack()
gold = m.groupby("id")["party"].first().eq("Democrat").astype(int)
n_lab = W.notna().sum(0).sort_values(ascending=False); dense = list(n_lab.index[n_lab >= 490])
items = W.index[W[dense].notna().all(1)]; W, y = W.loc[items], gold.loc[items].values
others = [w for w in W.columns if w not in dense]
def slots(k, seed):
    r = np.random.default_rng(seed); out = np.full((len(W), k), np.nan)
    for i, row in enumerate(W[others].values):
        v = row[~np.isnan(row)]; r.shuffle(v); out[i, : min(k, len(v))] = v[:k]
    return out
Hd = W[dense].values
L = pd.DataFrame({os.path.basename(f)[:-4]: pd.read_csv(f).set_index("item_id")["score_democrat"].reindex(items).values
                  for f in sorted(glob.glob(str(T / "llm_scores" / "*.csv")))}, index=items)
small = [c for c in L.columns if any(s in c for s in ("0.5B", "0.6B", "1.5B", "1.7B"))]
auc = lambda s: 100 * roc_auc_score(y, s)
short = lambda c: c.replace("-Instruct-4bit", "").replace("-4bit", "")

print("draw | D&S | det+D&S | flipped(100-AUC) | columns after merge | groups")
rows = []
for s in range(20):
    rr = np.random.default_rng(100 + s)
    Hk = np.column_stack([Hd, slots(2, 200 + s)])[:, rr.choice(6, 3, replace=False)]
    V = np.column_stack([Hk, L[small].values]); names = ["h1", "h2", "h3"] + [short(c) for c in small]
    g, P, u = residual_groups(V, threshold=0.4); Vc = collapse_groups(V, g)
    a, b = auc(dawid_skene_ordinal(V, 5)), auc(dawid_skene_ordinal(Vc, 5))
    grp = [[names[i] for i in gg] for gg in g if len(gg) > 1]
    rows.append((a, b, len(g), grp, u))
    print(f"{s:>2} | {a:5.1f} | {b:5.1f} | {100-b:5.1f} | {len(g)} | {grp}")
A = np.array([r[0] for r in rows]); B = np.array([r[1] for r in rows])
print(f"\nmean D&S {A.mean():.1f}, detector + D&S {B.mean():.1f}; draws with detector + D&S below 50: {(B < 50).sum()} of 20")
print(f"if a flipped result is turned back (max(AUC, 100-AUC)): detector + D&S {np.maximum(B, 100-B).mean():.1f}, D&S {np.maximum(A, 100-A).mean():.1f}")
print("D&S alone below 50 in", (A < 50).sum(), "draws")
print("\nfitted quality u per rater, draw 0:", dict(zip(names, np.round(rows[0][4], 2))))
print("single-rater AUC of the tiny LLM columns:", {short(c): round(auc(L[c].values), 1) for c in small})
