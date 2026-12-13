"""Fitted quality of the three humans in each 3h+tiny draw.   python humans_u.py REPO TORNBERG_DIR"""
import sys, runpy
import numpy as np
src = open("check.py").read().split('print("draw | D&S')[0]
exec(src)
for s in range(20):
    rr = np.random.default_rng(100 + s)
    Hk = np.column_stack([Hd, slots(2, 200 + s)])[:, rr.choice(6, 3, replace=False)]
    V = np.column_stack([Hk, L[small].values])
    g, P, u = residual_groups(V, threshold=0.4)
    allh = any(set([0, 1, 2]) <= set(x.tolist()) for x in g)
    print(s, "all humans merged" if allh else "not all merged   ", "humans u:", np.round(u[:3], 2), "| top:", round(u.max(), 2), "at column", int(u.argmax()), "| LLM u:", np.round(u[3:], 2))
