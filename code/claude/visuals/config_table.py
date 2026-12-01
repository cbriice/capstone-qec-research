import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
RED, GRID, ALT = "#A8231B", "#D9D9D9", "#F0F0F0"
SANS, MONO = "Arial", "Courier New"

left = [
    ("distance", "Surface code distance", "3"),
    ("basis", "Memory experiment basis", "Z"),
    ("p", "Physical error rate", "1e-3"),
    ("rounds", "QEC rounds [min, max]", "1 – 10"),
    ("train_val_shots", "Train + val samples", "10M"),
    ("val_fraction", "Held out for validation", "0.1"),
    ("test_shots", "Test samples", "2M"),
    ("train_empty_keep_fraction", "Trivial syndromes kept", "0.333"),
    ("batch_size", "Samples per step", "1000"),
    ("num_epochs", "Passes over train set", "5"),
    ("seed", "RNG seed", "1234"),
]
right = [
    ("d_model", "Embedding dimension", "32"),
    ("nhead", "Number of attention heads", "2"),
    ("num_layers", "Number of encoder layers", "2"),
    ("dim_feedforward", "Hidden dimension of the FFN", "128"),
    ("activation", "Nonlinear activation function", "GELU"),
    ("dropout", "Drops activations during training", "0.05"),
    ("lr", "Peak learning rate (AdamW)", "5e-3"),
    ("lr_scheduler", "Learning rate decay", "cosine"),
    ("warmup_ratio", "Fraction of steps in LR warmup", "0.1"),
    ("weight_decay", "AdamW decoupled L2 penalty", "0.01"),
]

hdr_h, row_h = 0.62, 0.56
col_w = [3.55, 3.75, 1.15]          # parameter, description, value
tw = sum(col_w)
gap = 0.45
n = max(len(left), len(right))
W, H = 2 * tw + gap, hdr_h + n * row_h
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
ax.set_xlim(0, W); ax.set_ylim(H, 0)

def table(x0, rows):
    xs = [x0, x0 + col_w[0], x0 + col_w[0] + col_w[1], x0 + tw]
    ax.add_patch(plt.Rectangle((x0, 0), tw, hdr_h, color=RED, lw=0))
    for x, t in zip(xs, ["Parameter", "Description", "Value"]):
        ax.text(x + 0.15, hdr_h / 2, t, fontsize=15, fontweight="bold", color="white", va="center", family=SANS)
    for i, (p, d, v) in enumerate(rows):
        y = hdr_h + i * row_h
        if i % 2:
            ax.add_patch(plt.Rectangle((x0, y), tw, row_h, color=ALT, lw=0))
        yc = y + row_h / 2
        ax.text(xs[0] + 0.15, yc, p, fontsize=13.5, fontweight="bold", family=MONO, color="#111", va="center")
        ax.text(xs[1] + 0.15, yc, d, fontsize=13.5, family=SANS, color="#5F6B6B", va="center")
        ax.text(xs[2] + 0.15, yc, v, fontsize=13.5, family=SANS, color="#111", va="center")
    bottom = hdr_h + len(rows) * row_h
    for k in range(len(rows) + 1):
        y = hdr_h + k * row_h
        ax.plot([x0, x0 + tw], [y, y], color=GRID, lw=0.8)
    for x in xs:
        ax.plot([x, x], [hdr_h, bottom], color=GRID, lw=0.8)
    for x in xs[1:-1]:
        ax.plot([x, x], [0, hdr_h], color="white", lw=0.8)

table(0, left)
table(tw + gap, right)
fig.savefig(out, dpi=250, facecolor="white", bbox_inches="tight", pad_inches=0.1)
