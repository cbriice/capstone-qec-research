"""d=3 rotated surface code layout with Z_L (top row) and X_L (left column) highlighted, plus three error examples.

Run from code/:  .venv/bin/python -m claude.visuals.surface_code_d3
Layout read off Stim's rotated_memory_z (same source as pipeline/generate_dual_memory_data.py); labels use the
slide convention (data 0..8 row-major, X0..X3 / Z0..Z3), not Stim qubit indices. Stim y grows downward, so the plot inverts y: "top row" = y=1.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import stim
from matplotlib.patches import Polygon, Wedge

OUT = Path(__file__).parent
D = 3
X_FILL, Z_FILL = "#bfe3b0", "#b8c8f4"
X_LINE, Z_LINE = "#5aa83c", "#3f6fe0"

circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=D, rounds=1)
coords = {q: tuple(xy) for q, xy in circuit.get_final_qubit_coordinates().items()}
data_at = {xy: q for q, xy in coords.items() if xy[0] % 2 == 1 and xy[1] % 2 == 1}
ancillas = [q for q in coords if coords[q] not in data_at]
x_ancillas = {t.value for inst in circuit if inst.name == "H" for t in inst.targets_copy()}  # memory_z: H only on X

def support(a):
    ax, ay = coords[a]
    return [(ax + dx, ay + dy) for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)) if (ax + dx, ay + dy) in data_at]

# slide labels (not Stim indices): data row-major 0..8; stabilizer names keyed by Stim (x, y) ancilla coords
DATA_LABEL = {xy: str(int((xy[1] - 1) // 2 * D + (xy[0] - 1) // 2)) for xy in data_at}
ANC_LABEL = {(2, 0): "X0", (2, 4): "X1", (4, 2): "X2", (4, 6): "X3",
             (0, 4): "Z0", (4, 4): "Z1", (2, 2): "Z2", (6, 2): "Z3"}

z_l = [(x, 1.0) for x in range(1, 2 * D, 2)]    # top row of data
x_l = [(1.0, y) for y in range(1, 2 * D, 2)]    # left column of data

# sanity: logicals commute with every stabilizer and anticommute with each other
n = max(coords) + 1
def pauli(p, xys):
    s = stim.PauliString(n)
    for xy in xys:
        s[data_at[xy]] = p
    return s
ZL, XL = pauli("Z", z_l), pauli("X", x_l)
for a in ancillas:
    stab = pauli("X" if a in x_ancillas else "Z", support(a))
    assert stab.commutes(ZL) and stab.commutes(XL), a
assert not ZL.commutes(XL)

ERR_FACE, FIRED = "#ffd27f", "#e03131"
LABEL_XY = {v: k for k, v in DATA_LABEL.items()}


def syndrome(errors: dict[int, str]) -> tuple[stim.PauliString, set[int]]:
    """errors: slide data label -> Pauli. Returns the error and the ancillas whose stabilizer anticommutes with it."""
    err = stim.PauliString(n)
    for q, p in errors.items():
        err[data_at[LABEL_XY[str(q)]]] = p
    return err, {a for a in ancillas if not pauli("X" if a in x_ancillas else "Z", support(a)).commutes(err)}


def draw(errors: dict[int, str], title: str, out: Path) -> None:
    fired = syndrome(errors)[1]

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    for a in ancillas:
        pts = support(a)
        fill = X_FILL if a in x_ancillas else Z_FILL
        if len(pts) == 4:
            ax.add_patch(Polygon(pts, closed=True, fc=fill, ec="0.35", lw=1, zorder=1))
        else:   # weight-2 boundary stabilizer: half-disc bulging outward toward its ancilla
            mid = np.mean(pts, axis=0)
            theta = np.degrees(np.arctan2(*(np.array(coords[a]) - mid)[::-1]))
            ax.add_patch(Wedge(mid, 1, theta - 90, theta + 90, fc=fill, ec="0.35", lw=1, zorder=1))
        on = a in fired
        ax.plot(*coords[a], "o", ms=12 if on else 7, mfc=FIRED if on else "white", mec=FIRED if on else "0.35",
                zorder=3)
        ax.annotate(ANC_LABEL[coords[a]], coords[a], xytext=(0, -14), textcoords="offset points", ha="center",
                    fontsize=9, color=FIRED if on else "0.3", fontweight="bold" if on else "normal", zorder=3)

    for xys, color, label in ((z_l, Z_LINE, r"$Z_L$"), (x_l, X_LINE, r"$X_L$")):
        ax.plot(*zip(*xys), "-", color=color, lw=7, solid_capstyle="round", zorder=2, label=label)

    for xy in data_at:
        in_z, in_x = xy in z_l, xy in x_l
        ec = "black" if not (in_z or in_x) else (Z_LINE if not in_x else X_LINE if not in_z else "purple")
        p = errors.get(int(DATA_LABEL[xy]))
        ax.plot(*xy, "o", ms=22, mfc=ERR_FACE if p else "white", mec=ec, mew=2.5 if (in_z or in_x) else 1.5,
                zorder=4)
        ax.text(*xy, DATA_LABEL[xy], ha="center", va="center", fontsize=10, zorder=5)
        if p:
            ax.annotate(p, xy, xytext=(13, 11), textcoords="offset points", fontsize=12, fontweight="bold",
                        color=FIRED, zorder=5)

    ax.set_xlim(-0.6, 2 * D + 0.6)
    ax.set_ylim(2 * D + 0.6, -0.6)     # stim y grows downward
    ax.set_aspect("equal")
    ax.axis("off")
    handles = ax.get_legend_handles_labels()[0] + [
        Polygon([[0, 0]], fc=X_FILL, ec="0.35", label="X stabilizer"),
        Polygon([[0, 0]], fc=Z_FILL, ec="0.35", label="Z stabilizer"),
    ]
    if errors:
        handles += [plt.Line2D([], [], ls="", marker="o", ms=10, mfc=ERR_FACE, mec="black", label="error"),
                    plt.Line2D([], [], ls="", marker="o", ms=8, mfc=FIRED, mec=FIRED, label="fired stabilizer")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False, fontsize=9)
    ax.set_title(title, fontsize=10)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    draw({}, "d=3 rotated surface code\n"
             r"$Z_L$ = top row, $X_L$ = left column; shared qubit outlined purple", OUT / "surface_code_d3.png")

    # (errors, expected (fired, flips X_L, flips Z_L), caption line 2, file); asserted so captions can't lie
    EXAMPLES = [
        ({3: "Z", 4: "Z", 5: "Z"}, ([], True, False),
         r"commutes with all stabilizers $\Rightarrow$ undetected" "\n" r"anticommutes with $X_L$ $\Rightarrow$ logical error",
         "surface_code_d3_err_flip_XL.png"),
        ({1: "X", 4: "X", 7: "X"}, ([], False, True),
         r"commutes with all stabilizers $\Rightarrow$ undetected" "\n" r"anticommutes with $Z_L$ $\Rightarrow$ logical error",
         "surface_code_d3_err_flip_ZL.png"),
        ({4: "X"}, (["Z1", "Z2"], False, False),
         r"anticommutes with Z1, Z2 $\Rightarrow$ detected" "\n" r"commutes with $Z_L$, $X_L$ $\Rightarrow$ no logical error",
         "surface_code_d3_err_correctable.png"),
    ]
    for errors, expected, caption, fname in EXAMPLES:
        err, fired = syndrome(errors)
        got = (sorted(ANC_LABEL[coords[a]] for a in fired), not err.commutes(XL), not err.commutes(ZL))
        assert got == expected, (errors, got)
        ops = ", ".join(f"{p}{q}" for q, p in errors.items())
        draw(errors, f"Error: {ops}\n{caption}", OUT / fname)
