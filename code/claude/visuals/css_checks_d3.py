"""X-check / Z-check lists, H_X / H_Z, and the CSS commutation check for the d=3 code, in the slide convention.

Run from code/:  .venv/bin/python -m claude.visuals.css_checks_d3
Supports come from the same geometry as surface_code_d3.py (data 0..8 row-major, X0..X3 / Z0..Z3).
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from claude.visuals.surface_code_d3 import ANC_LABEL, D, DATA_LABEL, OUT, X_LINE, Z_LINE, ancillas, coords, support

checks = {ANC_LABEL[coords[a]]: sorted(int(DATA_LABEL[xy]) for xy in support(a)) for a in ancillas}
x_names = sorted(k for k in checks if k[0] == "X")
z_names = sorted(k for k in checks if k[0] == "Z")
H = {P: np.array([[int(q in checks[k]) for q in range(D * D)] for k in names])
     for P, names in (("X", x_names), ("Z", z_names))}

overlaps = {(x, z): sorted(set(checks[x]) & set(checks[z])) for x, z in itertools.product(x_names, z_names)}
assert all(len(s) in (0, 2) for s in overlaps.values())     # neighbours share an edge, others nothing
assert not (H["X"] @ H["Z"].T % 2).any()


def side(name):
    x, y = next(xy for xy, k in ANC_LABEL.items() if k == name)
    return {0: "left", 2 * D: "right"}.get(x) or {0: "top", 2 * D: "bottom"}[y]


def op(name):
    return "".join(f"{name[0]}_{{{q}}}" for q in checks[name])


T = dict(fontsize=15, va="baseline")


def matrix(fig, x0, y0, M, row_labels, color, name, dx=0.022, dy=0.06):
    """Draw binary matrix M in figure coords: column indices on top, colored row labels, square brackets."""
    fig.text(x0 - 0.05, y0 - (len(M) - 1) / 2 * dy, f"${name} =$", fontsize=16, va="center", ha="right")
    for j in range(M.shape[1]):
        fig.text(x0 + j * dx, y0 + 0.75 * dy, str(j), fontsize=10, color="0.5", ha="center")
    for i, label in enumerate(row_labels):
        fig.text(x0 - 0.025, y0 - i * dy, label, fontsize=10, color=color, ha="right", va="center")
        for j, v in enumerate(M[i]):
            fig.text(x0 + j * dx, y0 - i * dy, str(v), fontsize=13, ha="center", va="center",
                     color="black" if v else "0.6")
    top, bot = y0 + 0.4 * dy, y0 - (len(M) - 0.6) * dy
    for xb, s in ((x0 - 0.5 * dx - 0.002, 1), (x0 + (M.shape[1] - 0.5) * dx + 0.002, -1)):
        fig.add_artist(Line2D([xb + s * 0.006, xb, xb, xb + s * 0.006], [top, top, bot, bot], color="black", lw=1.2))


def main():
    fig = plt.figure(figsize=(12, 5.2))
    for x0, P, other, names, color in ((0.02, "X", "Z", x_names, X_LINE), (0.53, "Z", "X", z_names, Z_LINE)):
        bulk = [n for n in names if len(checks[n]) == 4]
        bnd = [n for n in names if len(checks[n]) == 2]
        fig.text(x0, 0.93, f"{P}-checks", fontsize=17, fontweight="bold", color=color)
        fig.text(x0 + 0.115, 0.93, f"(catch {other} errors)", fontsize=17)
        fig.text(x0 + 0.015, 0.83, "•  $" + r",\ \ ".join(op(n) for n in bulk) + "$  (bulk)", **T)
        fig.text(x0 + 0.015, 0.74, "•  " + r",  ".join(f"${op(n)}$ ({side(n)})" for n in bnd), **T)
        matrix(fig, x0 + 0.21, 0.60, H[P], names, color, f"H_{P}")

    fig.text(0.02, 0.27, "CSS check, by example:", fontsize=17, fontweight="bold")
    ex = [("X1", "Z2"), ("X1", "Z0"), ("X0", "Z2")]
    def line(x, z):
        return f"${op(x)}$ vs. ${op(z)}$: share $\\{{{','.join(map(str, overlaps[x, z]))}\\}}$"
    fig.text(0.035, 0.18, "•  " + line(*ex[0]) + " (2 qubits) ✓", **T)
    fig.text(0.035, 0.10, "•  " + line(*ex[1]) + " ✓      " + line(*ex[2]) + " ✓", **T)
    fig.text(0.035, 0.02, "•  Neighboring X- and Z-faces share an edge = 2 qubits; others share nothing.  So "
             r"$H_X H_Z^{\mathsf{T}} = 0$ (mod 2), all " f"{len(overlaps)} pairs.", **T)

    out = OUT / "css_checks_d3.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
