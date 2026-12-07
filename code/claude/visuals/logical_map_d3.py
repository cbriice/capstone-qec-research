"""Logical-observable matrices O_X, O_Z and the map l = O c (mod 2) for the d=3 code, in the slide convention.

Run from code/:  .venv/bin/python -m claude.visuals.logical_map_d3
Companion to css_checks_d3.png: same layout, same matrix style. Example errors are the three in surface_code_d3.py.
"""
import matplotlib.pyplot as plt
import numpy as np

from claude.visuals.css_checks_d3 import H, T, matrix, x_names, z_names
from claude.visuals.surface_code_d3 import DATA_LABEL, OUT, X_LINE, Z_LINE, x_l, z_l

N = len(DATA_LABEL)
O = {P: np.array([[int(str(q) in {DATA_LABEL[xy] for xy in sup}) for q in range(N)]])
     for P, sup in (("X", x_l), ("Z", z_l))}
# a Pauli-P error is seen by the opposite-type checks and flips the opposite-type logical
SEEN_BY = {"Z": ("X", x_names), "X": ("Z", z_names)}

EXAMPLES = [("X", [1, 4, 7]), ("X", [0]), ("X", [4])]


def bits(v):
    return " ".join(map(str, v))


fig = plt.figure(figsize=(12, 6.2))
for x0, P, err, color in ((0.02, "X", "Z", X_LINE), (0.53, "Z", "X", Z_LINE)):
    fig.text(x0, 0.94, f"${P}_L$ observable", fontsize=17, color=color, fontweight="bold")
    fig.text(x0 + 0.168, 0.94, f"(flipped by {err} errors)", fontsize=17)
    matrix(fig, x0 + 0.21, 0.83, O[P], [f"${P}_L$"], color, f"O_{P}")
    fig.text(x0 + 0.015, 0.72, f"$l_{P} = O_{P}\\, c_{err}$  (mod 2)", **T)

fig.text(0.02, 0.61, "Logical flip:  $l = O\\,c$  (mod 2)", fontsize=17, fontweight="bold")
fig.text(0.035, 0.53, "•  $l = 1$  ⇔  $c$ overlaps the logical's support an odd number of times "
         "(anticommutes with it)", **T)
fig.text(0.035, 0.455, "•  $c \\notin \\ker O$  ⇒  logical flipped, needs a correction, with or without a syndrome "
         "($H c \\neq 0$ is the decoder's signal)", **T)

cols = [0.035, 0.16, 0.40, 0.585, 0.73]
for x, h in zip(cols, ["error", "$c$", "$H c$", "$O c$", "outcome"]):
    fig.text(x, 0.36, h, fontsize=14, fontweight="bold")
fig.add_artist(plt.Line2D([0.03, 0.98], [0.345, 0.345], color="0.6", lw=0.8))
for i, (P, qs) in enumerate(EXAMPLES):
    y = 0.27 - i * 0.08
    c = np.zeros(N, dtype=int)
    c[qs] = 1
    L, names = SEEN_BY[P]
    s = H[L] @ c % 2
    l = int((O[L] @ c % 2)[0])
    fired = [n for n, b in zip(names, s) if b]
    outcome = (f"detected ({', '.join(fired)})" if fired else "undetected") + \
        (", logical flipped" if l else ", no logical flip")
    fig.text(cols[0], y, "$" + "".join(f"{P}_{{{q}}}" for q in qs) + "$", **T)
    fig.text(cols[1], y, bits(c), fontsize=13, family="monospace", va="baseline")
    fig.text(cols[2], y, f"$H_{L} c_{P}$ = " + bits(s), fontsize=13, va="baseline")
    fig.text(cols[3], y, f"$O_{L} c_{P}$ = {l}", fontsize=13, va="baseline")
    fig.text(cols[4], y, outcome, fontsize=13, va="baseline", color="#e03131" if l else "black")

out = OUT / "logical_map_d3.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
print(f"wrote {out}")
