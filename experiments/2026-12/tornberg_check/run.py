"""Tornberg senator tweets: MTurk workers + local LLM raters, gold = the senator's real party.

    python run.py REPO        # REPO = checkout of hertz_tourgi_project
"""
import sys, glob, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, sys.argv[1] + "/src")
from fuse import FUSE
from fuse.clustering import residual_groups, collapse_groups
from fuse.ordinal import dawid_skene_ordinal
from sklearn.metrics import roc_auc_score

m = pd.read_csv(HERE / "data" / "MTURK.csv")
m["v"] = (m["answer"] == "democrat").astype(float)
W = m.groupby(["id", "workerid"])["v"].mean().unstack()            # repeated answers of a worker are averaged
gold = m.groupby("id")["party"].first().eq("Democrat").astype(int)
n_lab = W.notna().sum(0).sort_values(ascending=False)
dense = list(n_lab.index[n_lab >= 490])
items = W.index[W[dense].notna().all(1)]
W, y = W.loc[items], gold.loc[items].values
others = [w for w in W.columns if w not in dense]
rng = np.random.default_rng(0)
def slots(k, seed):
    """k extra human columns: for each tweet, k of its other workers in random order."""
    r = np.random.default_rng(seed); out = np.full((len(W), k), np.nan)
    for i, row in enumerate(W[others].values):
        v = row[~np.isnan(row)]; r.shuffle(v); out[i, : min(k, len(v))] = v[:k]
    return out
Hd = W[dense].values
print(f"{len(W)} tweets with all {len(dense)} dense workers; other workers per tweet: min {int(W[others].notna().sum(1).min())}, median {int(W[others].notna().sum(1).median())}")
acc = lambda v: (((v > 0.5).astype(int) == y)[v != 0.5]).mean()
print("dense workers accuracy:", [round(acc(Hd[:, j]), 3) for j in range(Hd.shape[1])])

L = {}
for f in sorted(glob.glob(str(HERE / "llm_scores" / "*.csv"))):
    L[os.path.basename(f)[:-4]] = pd.read_csv(f).set_index("item_id")["score_democrat"].reindex(items).values
L = pd.DataFrame(L, index=items)
auc = lambda s, yy=None: 100 * roc_auc_score(y if yy is None else yy, s)
zs = lambda X: (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
if len(L.columns):
    print("\n## single LLM raters: AUC, accuracy at 0, share called Democrat")
    for c in L.columns:
        print(f"  {c}: AUC {auc(L[c].values):.1f}, acc {((L[c].values > 0) == y).mean():.3f}, Democrat {(L[c].values > 0).mean():.2f}")

def methods(V, orders=6):
    g, _, _ = residual_groups(V, threshold=0.4); Vc = collapse_groups(V, g)
    out = {"Mean z": zs(V).mean(1), "Dawid-Skene": dawid_skene_ordinal(V, 5),
           "Detector + mean z": zs(Vc).mean(1), "Detector + D&S": dawid_skene_ordinal(Vc, 5),
           "FUSE order-free": FUSE(tci_symmetric=True, tci_search="greedy").fit_scores(V).scores}
    pa = [auc(FUSE().fit_scores(V[:, np.random.default_rng(k).permutation(V.shape[1])]).scores) for k in range(orders)]
    return out, g, pa

def boot(a, b, B=2000, seed=0):
    r = np.random.default_rng(seed); d = []
    for _ in range(B):
        ii = r.integers(0, len(y), len(y)); d.append(auc(a[ii], y[ii]) - auc(b[ii], y[ii]))
    return f"{np.mean(d):+.1f} [{np.percentile(d, 2.5):+.1f}, {np.percentile(d, 97.5):+.1f}]"

def show(title, V, names, diffs=True):
    out, g, pa = methods(V)
    print(f"\n## {title} ({V.shape[1]} raters)")
    print("  " + " | ".join(f"{k} {auc(s):.1f}" for k, s in out.items()) + f" | FUSE paper, 6 orders {min(pa):.1f}-{max(pa):.1f}")
    grp = [[names[i] for i in gg] for gg in g if len(gg) > 1]
    print("  detector groups:", grp or "none")
    if diffs:
        print(f"  FUSE order-free minus D&S {boot(out['FUSE order-free'], out['Dawid-Skene'])} | Detector + D&S minus D&S {boot(out['Detector + D&S'], out['Dawid-Skene'])}"
              f" | FUSE order-free minus mean z {boot(out['FUSE order-free'], out['Mean z'])} | Detector + D&S minus mean z {boot(out['Detector + D&S'], out['Mean z'])}")
    return out

hn = [f"human{j+1}" for j in range(len(dense))]
H6 = np.column_stack([Hd, slots(2, 1)]); hn6 = hn + ["human_slot1", "human_slot2"]
assert not np.isnan(H6).any()
print(f"\nmajority of the {len(dense)} dense workers: accuracy {acc(Hd.mean(1)):.3f} (ties dropped), AUC {auc(Hd.mean(1)):.1f}; all workers' share: AUC {auc(np.nanmean(W.values, 1)):.1f}")
show("humans only: 4 dense workers + 2 slot columns", H6, hn6)
if not len(L.columns): sys.exit()

small = [c for c in L.columns if any(s in c for s in ("0.5B", "0.6B", "1.5B", "1.7B"))]
big = [c for c in L.columns if c not in small]
C = np.mean([pd.DataFrame(np.column_stack([H6, L.values])[y == c]).corr(method="spearman").values for c in (0, 1)], 0)
nh, k = H6.shape[1], len(L.columns); iu = lambda a: a[np.triu_indices(len(a), 1)]
si = [nh + L.columns.get_loc(c) for c in small]; bi = [nh + L.columns.get_loc(c) for c in big]
print("\n## correlation inside the gold class (shared errors; uses gold, diagnosis only)")
print(f"  human-human {np.nanmean(iu(C[:nh, :nh])):.2f} | LLM-LLM all {np.nanmean(iu(C[nh:, nh:])):.2f} | small-small {np.nanmean(iu(C[np.ix_(si, si)])):.2f} | big-big {np.nanmean(iu(C[np.ix_(bi, bi)])):.2f} | human-LLM {np.nanmean(C[:nh, nh:]):.2f}")
same_model = [(i, j) for i in range(k) for j in range(i + 1, k) if L.columns[i].rsplit("_", 1)[0] == L.columns[j].rsplit("_", 1)[0]]
print(f"  two prompts of the same model {np.mean([C[nh+i, nh+j] for i, j in same_model]):.2f}")

show("LLMs only: all", L.values, list(L.columns))
show("LLMs only: big models", L[big].values, big)
show("6 humans + all LLMs", np.column_stack([H6, L.values]), hn6 + list(L.columns))
show("6 humans + big LLMs", np.column_stack([H6, L[big].values]), hn6 + big)
show("6 humans + small LLMs", np.column_stack([H6, L[small].values]), hn6 + small)
show("4 dense humans + all LLMs", np.column_stack([Hd, L.values]), hn + list(L.columns))

print("\n## fewer humans: k random human columns (20 draws) + LLMs; mean AUC, and mean difference with 95% over draws")
def draws(k, cols, label):
    r = {}
    for s in range(20):
        rr = np.random.default_rng(100 + s)
        Hk = np.column_stack([Hd, slots(2, 200 + s)])[:, rr.choice(6, k, replace=False)]
        V = np.column_stack([Hk, L[cols].values]) if cols else Hk
        out, _, pa = methods(V, orders=2)
        for name, sc in out.items(): r.setdefault(name, []).append(auc(sc))
        r.setdefault("FUSE paper", []).append(np.mean(pa)); r.setdefault("humans alone (mean)", []).append(auc(Hk.mean(1)))
    r = {a: np.array(b) for a, b in r.items()}
    ci = lambda d: f"{d.mean():+.1f} ± {1.96 * d.std() / np.sqrt(len(d)):.1f}"
    print(f"  {k} humans + {label}: " + " | ".join(f"{a} {b.mean():.1f}" for a, b in r.items()))
    print(f"      FUSE order-free minus D&S {ci(r['FUSE order-free'] - r['Dawid-Skene'])} | Detector + D&S minus D&S {ci(r['Detector + D&S'] - r['Dawid-Skene'])} | best of ours minus mean z {ci(np.maximum(r['FUSE order-free'], r['Detector + D&S']) - r['Mean z'])} (optimistic: picks the better one per draw)")
for k in (3, 5):
    draws(k, list(L.columns), "all LLMs"); draws(k, big, "big LLMs"); draws(k, small, "small LLMs")
