"""Independent checks: is FUSE's order dependence our bug, or in the paper's Eq. 4 / search?"""
import sys, itertools, glob, os
import numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1] + "/src")
from fuse import FUSE
from fuse.tci import tci_statistic, minimize_tci, binarize, candidate_thresholds
from fuse.moments import moment_tensors, mom_estimate
from fuse.posterior import averaged_triplet_posterior
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

def eq4_bruteforce(B, clip=1e-3):
    """Eq. 4 written naively from the paper, no shared code: loops over j3 and pairs j1<j2<j3."""
    n, m = B.shape
    X = B - B.mean(0)
    tot = 0.0
    for j3 in range(2, m):
        ratios = []
        for j1 in range(j3):
            for j2 in range(j1 + 1, j3):
                T = np.mean(X[:, j1] * X[:, j2] * X[:, j3])
                Sg = max(np.mean(X[:, j1] * X[:, j2]), clip)
                ratios.append(T / Sg)
        if len(ratios) > 1:
            tot += np.var(ratios, ddof=1)
    return tot

def stat(B, symmetric=False):
    mt = moment_tensors(B)
    return tci_statistic(mt.sigma, mt.T, symmetric=symmetric)

# ---------- panels ----------
def sim(n=2000, m_ind=5, m_blk=4, rho=0.6, d=1.0, seed=0):
    r = np.random.default_rng(seed)
    y = r.integers(0, 2, n)
    V = d * (2 * y[:, None] - 1) * r.uniform(0.6, 1.2, m_ind + m_blk) + r.normal(size=(n, m_ind + m_blk))
    if m_blk:
        shared = r.normal(size=n)
        V[:, m_ind:] = 0.5 * d * (2 * y[:, None] - 1) + np.sqrt(rho) * shared[:, None] * 1.5 + np.sqrt(1 - rho) * r.normal(size=(n, m_blk))
    return V, y

def rte_llm(repo):
    fs = sorted(glob.glob(repo + "/results/llm_scores/rte_*.csv"))
    d = None
    for f in fs:
        x = pd.read_csv(f)[["item_id", "logit_yes"]].rename(columns={"logit_yes": os.path.basename(f)[4:-4]})
        d = x if d is None else d.merge(x, on="item_id")
    return d.set_index("item_id")

print("=== 1. our tci_statistic == naive Eq. 4 (independent implementation) ===")
for seed in range(3):
    V, y = sim(seed=seed)
    B = binarize(V, np.median(V, 0))
    print(f"  seed {seed}: ours {stat(B):.10f}  naive {eq4_bruteforce(B):.10f}")

print("\n=== 2. Same binarised matrix, fixed thresholds, only the column order changes ===")
for name, (V, y) in {"independent raters": sim(m_blk=0, m_ind=9), "5 independent + 4 sharing errors": sim()}.items():
    B = binarize(V, np.median(V, 0))
    vals_p, vals_s = [], []
    for k in range(200):
        p = np.random.default_rng(k).permutation(B.shape[1])
        vals_p.append(eq4_bruteforce(B[:, p])); vals_s.append(stat(B[:, p], symmetric=True))
    print(f"  {name}: Eq.4 as in paper min {min(vals_p):.4f} max {max(vals_p):.4f} (ratio {max(vals_p)/max(min(vals_p),1e-12):.1f}x) | symmetric min {min(vals_s):.6f} max {max(vals_s):.6f}")

print("\n=== 3. Everything AFTER the thresholds: is it permutation-invariant? (fixed median thresholds) ===")
def downstream(V, tau):
    B = binarize(V, tau)
    est = mom_estimate(B)
    good = np.flatnonzero(est.balanced_accuracy >= 0.5)
    kept = good if good.size >= 3 else np.argsort(-est.balanced_accuracy)[:3]
    if kept.size < B.shape[1]:
        est = mom_estimate(B[:, kept])
    return averaged_triplet_posterior(B[:, kept], est)
for name, (V, y) in {"independent": sim(m_blk=0, m_ind=9), "with block": sim()}.items():
    base = downstream(V, np.median(V, 0))
    worst = 0
    for k in range(50):
        p = np.random.default_rng(k).permutation(V.shape[1])
        worst = max(worst, np.abs(downstream(V[:, p], np.median(V, 0)[p]) - base).max())
    print(f"  {name}: max |posterior difference| over 50 orders = {worst:.2e}")

print("\n=== 4. EXHAUSTIVE search (no coordinate descent at all) on Eq. 4 as written ===")
def exhaustive(V, symmetric, grid=5):
    m = V.shape[1]
    cands = [np.quantile(V[:, j], np.linspace(0.2, 0.8, grid)) for j in range(m)]
    best, arg = np.inf, None
    for combo in itertools.product(range(grid), repeat=m):
        tau = np.array([cands[j][c] for j, c in enumerate(combo)])
        s = stat(binarize(V, tau), symmetric) if symmetric else eq4_bruteforce(binarize(V, tau))
        if s < best - 1e-14:
            best, arg = s, combo
    return np.array(arg), best
V, y = sim(n=1500, m_ind=3, m_blk=2, seed=3)
for symmetric in (False, True):
    sols = set()
    for p in list(itertools.permutations(range(5)))[::10]:
        p = np.array(p)
        arg, best = exhaustive(V[:, p], symmetric)
        inv = np.empty(5, int); inv[p] = np.arange(5)
        sols.add(tuple(arg[inv]))       # thresholds mapped back to the original raters
    print(f"  {'symmetric' if symmetric else 'Eq.4 as in paper'}: {len(sols)} different global optima over 12 column orders: {sorted(sols)[:6]}")

print("\n=== 5. Full FUSE, paper settings vs order-free, 30 orders ===")
def spread(V, y, **kw):
    a = []
    for k in range(30):
        p = np.random.default_rng(k).permutation(V.shape[1])
        a.append(100 * roc_auc_score(y, FUSE(**kw).fit_scores(V[:, p]).scores))
    return min(a), max(a)
panels = {"sim: 9 independent raters": sim(m_blk=0, m_ind=9), "sim: 5 independent + 4 sharing errors": sim(),
          "sim: 3 good + 8 weak sharing errors": sim(m_ind=3, m_blk=8, d=0.7, seed=5)}
for name, (V, y) in panels.items():
    lo, hi = spread(V, y); lo2, hi2 = spread(V, y, tci_symmetric=True); lo3, hi3 = spread(V, y, tci_search="greedy"); lo4, hi4 = spread(V, y, tci_symmetric=True, tci_search="greedy")
    print(f"  {name}: paper {lo:.1f}-{hi:.1f} | symmetric stat + paper search {lo2:.1f}-{hi2:.1f} | paper stat + greedy search {lo3:.1f}-{hi3:.1f} | both fixes {lo4:.2f}-{hi4:.2f}")

print("\n=== 6. Real LLM scores on RTE (14 columns from the repo) - statistic only, no gold needed ===")
D = rte_llm(sys.argv[1]); V = D.values
B = binarize(V, np.median(V, 0))
vals = [eq4_bruteforce(B[:, np.random.default_rng(k).permutation(V.shape[1])]) for k in range(200)]
vs = [stat(B[:, np.random.default_rng(k).permutation(V.shape[1])], True) for k in range(20)]
print(f"  {V.shape}: Eq.4 as in paper over 200 orders: min {min(vals):.3f} max {max(vals):.3f} | symmetric: min {min(vs):.6f} max {max(vs):.6f}")
taus = set()
for k in range(12):
    p = np.random.default_rng(k).permutation(V.shape[1]); inv = np.empty(len(p), int); inv[p] = np.arange(len(p))
    taus.add(tuple(np.round(minimize_tci(V[:, p]).tau[inv], 6)))
taus2 = set()
for k in range(12):
    p = np.random.default_rng(k).permutation(V.shape[1]); inv = np.empty(len(p), int); inv[p] = np.arange(len(p))
    taus2.add(tuple(np.round(minimize_tci(V[:, p], symmetric=True, search="greedy").tau[inv], 6)))
print(f"  thresholds found over 12 orders: paper version {len(taus)} different sets | order-free version {len(taus2)} set(s)")
