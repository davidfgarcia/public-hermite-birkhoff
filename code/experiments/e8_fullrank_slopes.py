"""E8, values with m = 5: convergence slopes over the resolutions at which every local fit has
enough nodes (paper 1, Section 7.4).

For quintics fitted to values (k = 0, m = 5, dim Pi_5 = 21), a local fit at an evaluation point is
unique only if at least 21 nodes lie in its support. This script reads the saved results
(../results/e8_compact.csv, no recomputation), counts, for each c and N, the grid points whose open
support disk of radius delta = c h contains fewer than 21 Halton nodes, and fits the maximum errors
of u and of its gradient over the resolutions where no grid point is short. It also lists the
short counts for the cubic and quintic value fits at c = 2, the controls of Section 7.4.

Run from code/:  PYTHONPATH=. python3 experiments/e8_fullrank_slopes.py
"""
import csv

import numpy as np

from experiments.e3_convergence import GRIDPTS, halton

DIM = {2: 6, 3: 10, 4: 15, 5: 21}


def short_points(n, c, dim):
    """Number of grid points whose support disk (radius c*h) contains fewer than dim nodes."""
    pts = halton(n, 2)
    h = 1 / np.sqrt(n)
    d = np.linalg.norm(GRIDPTS[:, None, :] - pts[None, :, :], axis=2)
    return int(((d < c * h).sum(axis=1) < dim).sum())


def slope(h, e):
    return np.polyfit(np.log(h), np.log(e), 1)[0]


def main():
    with open("../results/e8_compact.csv") as fh:
        rows = list(csv.DictReader(fh))
    lines = []
    for c in (3.0, 4.0):
        sel = [r for r in rows if r["k"] == "0" and r["degree"] == "5" and float(r["c"]) == c]
        sel.sort(key=lambda r: int(r["nodes"]))
        counts = [(int(r["nodes"]), short_points(int(r["nodes"]), c, DIM[5])) for r in sel]
        ok = [r for r, (_, s) in zip(sel, counts) if s == 0]
        h = np.array([float(r["h"]) for r in ok])
        su = slope(h, np.array([float(r["max_err"]) for r in ok]))
        sg = slope(h, np.array([float(r["grad_max_err"]) for r in ok]))
        lines.append(f"values, m = 5, c = {c:g}: grid points short of 21 nodes per N: {counts}")
        lines.append(f"  fit over N = {int(ok[0]['nodes'])}..{int(ok[-1]['nodes'])} ({len(ok)} resolutions): "
                     f"slope u = {su:.4f}, slope grad = {sg:.4f}")
    for m in (3, 5):
        ns = sorted({int(r["nodes"]) for r in rows if r["k"] == "0" and r["degree"] == str(m)})
        counts = [(n, short_points(n, 2.0, DIM[m])) for n in ns]
        lines.append(f"control, values, m = {m}, c = 2: grid points short of {DIM[m]} nodes per N: {counts}")
    text = "\n".join(lines)
    print(text)
    with open("../results/e8_fullrank_slopes.log", "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
