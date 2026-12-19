"""Is the detector's fit visibly broken (without labels) in the draws where it collapses?
    python fit_check.py REPO TORNBERG_DIR LLMJUDGE_DIR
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
big = [c for c in L.columns if c not in small]
auc = lambda s, yy=y: 100 * roc_auc_score(yy, s)

def line(tag, V, yy=y):
    g, P, u = residual_groups(V, threshold=0.4); Vc = collapse_groups(V, g)
    a, b = auc(dawid_skene_ordinal(V, 5), yy), auc(dawid_skene_ordinal(Vc, 5), yy)
    merged = sum(len(x) for x in g if len(x) > 1)
    # label-free signs of a broken fit: a quality at the upper clip, many qualities near zero
    return dict(tag=tag, ds=a, det=b, gain=b - a, raters=V.shape[1], merged=merged, cols=len(g),
                u_max=u.max(), near0=(u < 0.1).mean(), u_med=np.median(u))

rows = []
for k, cols, lab in [(3, small, "3h+tiny"), (5, small, "5h+tiny"), (3, list(L.columns), "3h+all"), (3, big, "3h+big")]:
    for s in range(20):
        rr = np.random.default_rng(100 + s)
        Hk = np.column_stack([Hd, slots(2, 200 + s)])[:, rr.choice(6, k, replace=False)]
        rows.append(line(lab, np.column_stack([Hk, L[cols].values])))
H6 = np.column_stack([Hd, slots(2, 1)])
rows += [line("6h+all", np.column_stack([H6, L.values])), line("6h+big", np.column_stack([H6, L[big].values])),
         line("6h+tiny", np.column_stack([H6, L[small].values])), line("LLMs only", L.values), line("6h only", H6)]
# LLMJudge
J = Path(sys.argv[3]) / "data"
q = pd.read_csv(J / "qrels" / "test_qrel_idx.txt", sep=r"\s+", header=None, names=["qid", "it", "did", "rel"]) if (J / "qrels").exists() else None
if q is not None:
    try:
        cols = {}
        for f in sorted(glob.glob(str(J / "scores" / "*.txt"))):
            d = pd.read_csv(f, sep=r"\s+", header=None)
            cols[os.path.basename(f)[:-4]] = d.set_index([0, 2])[3] if d.shape[1] >= 4 else None
        idx = pd.MultiIndex.from_frame(q[["qid", "did"]])
        VJ = np.column_stack([cols[c].reindex(idx).values for c in cols if cols[c] is not None]).astype(float)
        ok = ~np.isnan(VJ).any(1); rows.append(line("LLMJudge 33", VJ[ok], (q["rel"].values[ok] >= 2).astype(int)))
    except Exception as e:
        print("LLMJudge skipped:", repr(e)[:200])
D = pd.DataFrame(rows)
D["bad"] = D["gain"] < -3
print(D.groupby("tag").agg(n=("ds", "size"), ds=("ds", "mean"), det=("det", "mean"), bad=("bad", "sum"),
                           u_max=("u_max", "mean"), near0=("near0", "mean"), u_med=("u_med", "mean")).round(2).to_string())
print("\nper run, split by whether the detector cost more than 3 points:")
print(D.groupby("bad")[["u_max", "near0", "u_med", "merged"]].agg(["min", "median", "max"]).round(2).to_string())
for thr in (0.25, 0.3, 0.4, 0.5):
    flag = D["near0"] >= thr
    print(f"rule: do not merge when at least {int(thr*100)}% of the fitted qualities are below 0.1 -> stops {int((flag & D['bad']).sum())} of {int(D['bad'].sum())} bad runs, and blocks {int((flag & ~D['bad']).sum())} of {int((~D['bad']).sum())} runs that were fine")

for thr in (0.95, 0.97, 0.99):
    flag = D["u_max"] >= thr
    print(f"rule: do not merge when the highest fitted quality is {thr} or more -> stops {int((flag & D['bad']).sum())} of {int(D['bad'].sum())} bad runs, and blocks {int((flag & ~D['bad']).sum())} of {int((~D['bad']).sum())} runs that were fine")
    print("   blocked fine runs by panel:", D[flag & ~D["bad"]].groupby("tag").size().to_dict(), "| mean gain lost there:", round(D[flag & ~D["bad"]]["gain"].mean(), 2) if (flag & ~D["bad"]).any() else 0)
print("3h+tiny runs: detector gain by run:", D[D.tag == "3h+tiny"]["gain"].round(1).tolist())
