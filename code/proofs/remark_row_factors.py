"""Exact check of the example in the remark after Definition (SWIMLS) of paper 1 (Remark 3.7):
per-functional weight factors can break the frozen-minimizer conclusions.
d = 1, m = 2, alpha = 2, pure power weights |x - x_j|^(-2).
Node 0 carries p'(0) with datum 0; node 1 carries (p(1), p'(1), p''(1)) with data (0, 1, 0),
weighted by the factors 1, e^x, 1. The full SWIMLS fit is solved exactly and u'(0) is computed.
Expected: u'(0) = -1/8 (the prescribed value is 0). Run from code/:  python3 proofs/remark_row_factors.py   (writes ../results/proofs/remark_row_factors.log)"""
import sympy as sp

x, y, a, b, c = sp.symbols("x y a b c", real=True)
P = a + c * y + b * y**2
dP = sp.diff(P, y)
J = (dP.subs(y, 0) - 0) ** 2 / x**2 + (
    (P.subs(y, 1) - 0) ** 2
    + sp.exp(x) * (dP.subs(y, 1) - 1) ** 2
    + (sp.diff(P, y, 2).subs(y, 1) - 0) ** 2
) / (x - 1) ** 2
sol = sp.solve([sp.diff(J, v) for v in (a, b, c)], [a, b, c], dict=True)[0]
u = P.subs(sol).subs(y, x)
du0 = sp.limit(sp.diff(u, x), x, 0)
print("u'(0) =", du0)
assert du0 == sp.Rational(-1, 8)
# the frozen description in the text: b = e^x / (2 (1 + e^x)), u'(0) = -b'(0)
bf = sp.exp(x) / (2 * (1 + sp.exp(x)))
assert sp.simplify(-sp.diff(bf, x).subs(x, 0) - du0) == 0
print("OK: u'(0) = -1/8, as derived in the text")
import os
os.makedirs("../results/proofs", exist_ok=True)
with open("../results/proofs/remark_row_factors.log", "w") as fh:
    fh.write(f"u'(0) = {du0}\nOK: matches the derivation in the text (b = e^x/(2(1+e^x)), u'(0) = -b'(0))\n")
