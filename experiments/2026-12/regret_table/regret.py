"""How far each method is from the best of the three on each panel (AUC points).
Numbers copied from the result files: order-free FUSE, Dawid-Skene, mean z-score."""
import numpy as np
P = [  # panel, FUSE order-free, Dawid-Skene, mean z
 ("DICES 10 humans + 8 LLMs", 74.8, 71.1, 72.6), ("DICES 10 humans + 6 local LLMs", 73.6, 67.5, 71.2),
 ("DICES 5 humans + 8 LLMs", 72.3, 68.7, 70.6), ("DICES 10 humans only", 75.4, 74.7, 74.3),
 ("RTE 10 humans + 4 tiny", 95.9, 91.1, 95.9), ("RTE 5 humans + 4 tiny", 88.5, 84.8, 92.3),
 ("RTE 3 humans + 4 tiny", 84.2, 82.3, 89.1), ("RTE 10 humans only", 96.5, 96.5, 96.5),
 ("SummEval coherence", 78.0, 77.4, 78.1), ("LLMJudge 33 judges", 80.6, 78.7, 80.4),
 ("Tornberg 6 humans only", 93.1, 93.4, 93.0), ("Tornberg 6 humans + strong", 95.4, 95.7, 95.1),
 ("Tornberg 6 humans + all 16", 94.8, 95.7, 92.3), ("Tornberg 6 humans + tiny", 92.9, 94.4, 84.1),
 ("Tornberg 4 dense humans + all", 95.6, 95.8, 91.8), ("Tornberg LLMs only, all", 93.1, 93.6, 86.4),
 ("Tornberg LLMs only, strong", 93.7, 93.7, 93.3),
 ("Tornberg 3 humans + all (20 draws)", 94.1, 95.0, 90.2), ("Tornberg 3 humans + strong (20 draws)", 94.9, 94.8, 94.5),
 ("Tornberg 3 humans + tiny (20 draws)", 89.1, 87.7, 72.7), ("Tornberg 5 humans + all (20 draws)", 94.6, 95.6, 91.7),
 ("Tornberg 5 humans + strong (20 draws)", 95.3, 95.5, 95.0), ("Tornberg 5 humans + tiny (20 draws)", 93.0, 94.1, 81.3),
]
names = ["FUSE order-free", "Dawid-Skene", "Mean z-score"]
X = np.array([p[1:] for p in P]); R = X.max(1, keepdims=True) - X
def summary(mask, title):
    r = R[mask]; print(f"\n{title}: {mask.sum()} panels")
    print(f"  {'method':<16} {'mean gap':>8} {'median':>7} {'worst':>6} {'std':>5} {'best or tied':>13} {'gap > 2':>8} {'gap > 5':>8}")
    for j, n in enumerate(names):
        print(f"  {n:<16} {r[:, j].mean():>8.2f} {np.median(r[:, j]):>7.2f} {r[:, j].max():>6.1f} {r[:, j].std():>5.2f} {(r[:, j] < 0.05).sum():>13} {(r[:, j] > 2).sum():>8} {(r[:, j] > 5).sum():>8}")
allm = np.ones(len(P), bool)
summary(allm, "All panels")
mixed = np.array([("humans +" in p[0]) for p in P]); summary(mixed, "Mixed panels only (humans + LLMs)")
ds = np.array([p[0].split()[0] for p in P])
print("\nworst gap per dataset:")
for d in dict.fromkeys(ds):
    print(f"  {d:<9}", " | ".join(f"{n} {R[ds == d][:, j].max():.1f}" for j, n in enumerate(names)))
print("\npanel where each method is furthest from the best:")
for j, n in enumerate(names): print(f"  {n}: {P[R[:, j].argmax()][0]} ({R[:, j].max():.1f})")
