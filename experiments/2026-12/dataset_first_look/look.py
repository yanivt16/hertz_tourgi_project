import sys, json, glob, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
REPO, DL = sys.argv[1], sys.argv[2]
sys.path.insert(0, REPO + "/src"); sys.path.insert(0, REPO + "/scripts")
from fuse import FUSE
from fuse.clustering import residual_groups, collapse_groups, spearman_matrix
from fuse.ordinal import dawid_skene_ordinal
from fuse.preprocess import minmax_to_unit_interval
from sklearn.metrics import roc_auc_score

def zs(V):
    sd = V.std(0); return (V - V.mean(0)) / np.where(sd > 0, sd, 1)

def run(V, y, names, title):
    auc = lambda s: 100 * roc_auc_score(y, s)
    print(f"\n## {title}: {V.shape[0]} items x {V.shape[1]} raters, positives {y.mean():.0%}")
    print("  single raters:", ", ".join(f"{n} {auc(V[:, j]):.1f}" for j, n in enumerate(names)))
    g, P, u = residual_groups(V, threshold=0.4)
    print("  detector groups:", [[names[i] for i in gg] for gg in g if len(gg) > 1] or "none")
    ds = dawid_skene_ordinal(V, 5)
    out = {"Majority (median split)": (V > np.median(V, 0)).mean(1), "Mean z": zs(V).mean(1), "Dawid-Skene": ds,
           "Detector + D&S": dawid_skene_ordinal(collapse_groups(V, g), 5),
           "Detector + mean z": zs(collapse_groups(V, g)).mean(1),
           "FUSE paper (given order)": FUSE().fit_scores(V).scores,
           "FUSE order-free": FUSE(tci_symmetric=True, tci_search="greedy").fit_scores(V).scores}
    print("  " + " | ".join(f"{k} {auc(s):.1f}" for k, s in out.items()))
    return P

# ---------- SummEval (AltTest copy): 3 experts + 6 LLMs ----------
H = pd.DataFrame(json.load(open(DL + "/alt/summeval__human_annotations.json")))
L = pd.DataFrame(json.load(open(DL + "/alt/summeval__llm_annotations.json")))
D = H.join(L, how="inner").dropna().astype(float)
D["dim"] = [i.rsplit("__", 1)[1] for i in D.index]
print("SummEval rows after join:", len(D), "| per dimension:", D["dim"].value_counts().to_dict())
llms = list(L.columns)
for dim, d in D.groupby("dim"):
    em = d[["e0", "e1", "e2"]].mean(1)
    y = (em >= 4).astype(int).values
    if 0.1 < y.mean() < 0.9:
        P = run(d[llms].values, y, llms, f"SummEval {dim}, 6 LLMs, gold = expert mean >= 4")
# mixed: 2 experts + 6 LLMs, gold = third expert (noisy, but independent of the panel)
for dim in ["coherence", "relevance"]:
    d = D[D["dim"] == dim]
    y = (d["e2"] >= 4).astype(int).values
    cols = ["e0", "e1"] + llms
    run(d[cols].values, y, cols, f"SummEval {dim}, 2 experts + 6 LLMs, gold = third expert >= 4")

# ---------- LLMJudge: 5 of 33 submissions (the ones sampled) + NIST gold ----------
q = pd.read_csv(DL + "/llmjudge_qrels_llmjudge_test_qrel_idx.txt", sep=r"\s+", header=None)
gold = q.iloc[:, -1].values
cols, names = [], []
for f in sorted(glob.glob(DL + "/submissions_scores_*.txt")):
    s = pd.read_csv(f, sep=r"\s+", header=None)
    cols.append(s.iloc[:, -1].values.astype(float)); names.append(os.path.basename(f)[19:-4])
V = np.column_stack(cols)
print("\nLLMJudge label values per judge:", {n: sorted(set(V[:, j]))[:6] for j, n in enumerate(names)})
run(V, (gold >= 2).astype(int), names, "LLMJudge (5 of 33 LLM judges), gold = NIST relevance >= 2")

# ---------- Tornberg: 10 MTurk workers per tweet, gold = true party ----------
m = pd.read_csv(DL + "/torn/MTURK.csv")
m["v"] = m["answer"].str.lower().str.startswith("d").astype(float)
W = m.pivot_table(index="id", columns="workerid", values="v", aggfunc="first")
gold = m.groupby("id")["party"].first().reindex(W.index).str.startswith("D").astype(int).values
cnt = W.notna().sum(0).sort_values(ascending=False)
print(f"\n## Tornberg: {W.shape[0]} tweets x {W.shape[1]} workers; labels per tweet {W.notna().sum(1).median():.0f}; items per worker: {cnt.values.tolist()}")
acc = {w: ((W[w] == gold)[W[w].notna()]).mean() for w in cnt.index}
print("  worker accuracy:", ", ".join(f"{a:.2f}" for a in acc.values()))
print(f"  majority vote accuracy {(((W.mean(1) > 0.5).astype(int).values == gold).mean()):.3f}, AUC of share voting Democrat {100*roc_auc_score(gold, W.mean(1)):.1f}")
e = pd.read_csv(DL + "/torn/experts.csv"); e["v"] = (e["answer"] == "d").astype(float)
E = e.pivot_table(index="id", columns="expert", values="v").reindex(W.index)
print("  experts accuracy:", [round(float((E[c] == gold).mean()), 3) for c in E.columns])

# ---------- label-free: does the detector see LLM blocks in the AltTest panels? ----------
print("\n## AltTest panels, label-free: mean Spearman within LLMs / within humans / across")
for name in ["framing", "lgbteen", "cebab_stars", "lesion", "10k_prompts", "summeval"]:
    H = pd.DataFrame(json.load(open(f"{DL}/alt/{name}__human_annotations.json")))
    L = pd.DataFrame(json.load(open(f"{DL}/alt/{name}__llm_annotations.json")))
    def num(df):
        vals = pd.unique(df.values.ravel()); vals = [v for v in vals if v == v and v is not None]
        if all(isinstance(v, (int, float)) for v in vals): return df.astype(float)
        mp = {"yes": 1, "no": 0, "partially": 0.5}
        return df.apply(lambda c: c.map(lambda v: mp.get(str(v).lower(), np.nan) if v == v and v is not None else np.nan))
    A = num(H).join(num(L), how="inner")
    C = A.corr(method="spearman", min_periods=30)
    hs, ls = list(H.columns), list(L.columns)
    def mean_off(a, b):
        x = C.loc[a, b].values.astype(float)
        if a is b or a == b: x = x[np.triu_indices(len(a), 1)]
        return np.nanmean(x)
    print(f"  {name}: items {len(A)}, humans {len(hs)}, LLMs {len(ls)} | LLM-LLM {mean_off(ls, ls):.2f} | human-human {mean_off(hs, hs):.2f} | human-LLM {mean_off(hs, ls):.2f}")
