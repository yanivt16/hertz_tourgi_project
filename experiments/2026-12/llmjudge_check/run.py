"""LLMJudge: 33 LLM relevance judges (8 teams) vs NIST gold. Do shared errors hurt label-free aggregation?"""
import sys, glob, os, warnings, time
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
REPO, DATA = sys.argv[1], sys.argv[2]
sys.path.insert(0, REPO + "/src")
from fuse import FUSE
from fuse.clustering import residual_groups, collapse_groups
from fuse.ordinal import dawid_skene_ordinal
from fuse.preprocess import minmax_to_unit_interval
from sklearn.metrics import roc_auc_score

rd = lambda f: pd.read_csv(f, sep=r"\s+", header=None, names=["q", "z", "p", "v"]).set_index(["q", "p"])["v"]
gold = rd(DATA + "/qrels/test_qrel_idx.txt")
J = pd.DataFrame({os.path.basename(f)[:-4]: rd(f) for f in sorted(glob.glob(DATA + "/scores/*.txt"))}).reindex(gold.index)
assert J.notna().all().all() and len(J) == 4423
names = list(J.columns); team = np.array([n.split("-")[0] for n in names])
V = J.values.astype(float); y = (gold.values >= 2).astype(int); qid = gold.index.get_level_values(0).values
auc = lambda s, yy=y: 100 * roc_auc_score(yy, s)
zs = lambda X: (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
print(f"{V.shape[0]} items, {V.shape[1]} judges, {len(set(qid))} queries, positives {y.mean():.1%}")
print("teams:", {t: int((team == t).sum()) for t in sorted(set(team))})
print("label values outside 0-3:", {n: sorted(set(V[:, j]) - {0, 1, 2, 3}) for j, n in enumerate(names) if set(V[:, j]) - {0, 1, 2, 3}})

print("\n## single judges (AUC)")
single = np.array([auc(V[:, j]) for j in range(len(names))])
for t in sorted(set(team)):
    print(f"  {t}: " + ", ".join(f"{names[j].split('-',1)[1]} {single[j]:.1f}" for j in np.flatnonzero(team == t)))

print("\n## shared errors: correlation between judges WITHIN the gold class (uses gold; for diagnosis only)")
R = np.mean([pd.DataFrame(V[y == c]).corr(method="spearman").values for c in (0, 1)], 0)
same = team[:, None] == team[None, :]; off = ~np.eye(len(names), dtype=bool)
print(f"  same team: {R[same & off].mean():.2f}   different teams: {R[~same].mean():.2f}")
for t in sorted(set(team)):
    i = team == t
    if i.sum() > 1: print(f"    {t}: within {R[np.ix_(i, i)][~np.eye(i.sum(), dtype=bool)].mean():.2f}, to others {R[np.ix_(i, ~i)].mean():.2f}")

print("\n## detector (label-free), threshold 0.4")
g, P, u = residual_groups(V, threshold=0.4)
for gg in g:
    if len(gg) > 1: print("  group:", [names[i] for i in gg])
print(f"  {len(g)} columns after merging (from {len(names)}); groups that mix teams: {sum(len(set(team[gg])) > 1 for gg in g)}")

def methods(V, order_free=True, paper_orders=6, seed=0):
    g, _, _ = residual_groups(V, threshold=0.4)
    Vc = collapse_groups(V, g)
    ds = dawid_skene_ordinal(V, 5)
    out = {"Majority vote": (V >= 2).mean(1) + 1e-6 * zs(V).mean(1), "Mean z": zs(V).mean(1), "Dawid-Skene": ds,
           "Detector + mean z": zs(Vc).mean(1), "Detector + Dawid-Skene": dawid_skene_ordinal(Vc, 5)}
    ps = [np.random.default_rng(seed * 100 + k).permutation(V.shape[1]) for k in range(paper_orders)]
    out["FUSE paper (orders)"] = [FUSE().fit_scores(V[:, p]).scores for p in ps]
    if order_free:
        out["FUSE order-free"] = FUSE(tci_symmetric=True, tci_search="greedy").fit_scores(V).scores
    return out

def show(title, V, yy=y, q=qid, **kw):
    t = time.time(); out = methods(V, **kw)
    po = out.pop("FUSE paper (orders)"); pa = [auc(s, yy) for s in po]
    line = " | ".join(f"{k} {auc(s, yy):.1f}" for k, s in out.items())
    print(f"\n## {title} ({V.shape[1]} judges)\n  {line} | FUSE paper over {len(pa)} orders {min(pa):.1f}-{max(pa):.1f} (mean {np.mean(pa):.1f})  [{time.time()-t:.0f}s]")
    return out

full = show("ALL 33 judges", V)
# query-cluster bootstrap for the differences that matter
rng = np.random.default_rng(0); qs = np.unique(qid); idx_by_q = {q: np.flatnonzero(qid == q) for q in qs}
def boot(a, b, B=2000):
    d = []
    for _ in range(B):
        ii = np.concatenate([idx_by_q[q] for q in rng.choice(qs, len(qs))])
        if 0 < y[ii].mean() < 1: d.append(auc(a[ii], y[ii]) - auc(b[ii], y[ii]))
    return np.mean(d), np.percentile(d, 2.5), np.percentile(d, 97.5)
print("\n## differences on all 33, bootstrap over the 25 queries (95%)")
for a, b in [("Detector + Dawid-Skene", "Dawid-Skene"), ("Detector + mean z", "Mean z"), ("FUSE order-free", "Dawid-Skene"), ("FUSE order-free", "Mean z"), ("Mean z", "Dawid-Skene"), ("Detector + Dawid-Skene", "Mean z")]:
    m, lo, hi = boot(full[a], full[b]); print(f"  {a} minus {b}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]")

best1 = [np.flatnonzero(team == t)[np.argmax(single[team == t])] for t in sorted(set(team))]
show("one judge per team (best of each; uses gold to pick, for reference)", V[:, best1])
rng2 = np.random.default_rng(1)
r1 = [rng2.choice(np.flatnonzero(team == t)) for t in sorted(set(team))]
show("one random judge per team", V[:, r1])
for t in ["TREMA", "NISTRetrieval", "Olz"]:
    others = [np.flatnonzero(team == s)[0] for s in sorted(set(team)) if s != t]
    cols = list(np.flatnonzero(team == t)) + others
    show(f"all {t} variants + one judge from each other team", V[:, cols])
weak = np.argsort(single)[:17]
show("the 17 weakest judges", V[:, weak])
print("  teams in it:", {t: int((team[weak] == t).sum()) for t in sorted(set(team[weak]))})
