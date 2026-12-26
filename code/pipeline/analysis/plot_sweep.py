"""Plot top architectures without retraining: python -m pipeline.analysis.plot_sweep."""

import argparse
import csv
import math
from pathlib import Path
import re


def load_top_architectures(csv_path, top=5):
    """Rank complete rows by mean validation LER, breaking ties by model size."""
    with Path(csv_path).open(newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        required = {"d_model", "nhead", "num_layers", "dim_feedforward", "parameters"}
        missing = required - set(fields)
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        round_columns = sorted(
            (int(match.group(1)), field)
            for field in fields
            if (match := re.fullmatch(r"ler_r(\d+)", field))
        )
        if not round_columns:
            raise ValueError("CSV must contain validation columns such as ler_r3.")

        rows = []
        for line, row in enumerate(reader, start=2):
            try:
                architecture = {field: int(row[field]) for field in required}
                lers = [float(row[field]) for _, field in round_columns]
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid or incomplete numeric values on CSV line {line}.") from error
            if any(not math.isfinite(value) or not 0 <= value <= 1 for value in lers):
                raise ValueError(f"LER values on CSV line {line} must be finite and in [0, 1].")
            rows.append({**architecture, "lers": lers, "mean_ler": sum(lers) / len(lers)})

    if not rows:
        raise ValueError("CSV has no completed experiments to plot.")
    rows.sort(key=lambda row: (row["mean_ler"], row["parameters"]))
    return [r for r, _ in round_columns], rows[:top]


def plot_top_architectures(csv_path, output_path, top=5):
    rounds, rows = load_top_architectures(csv_path, top)
    # Import here so CSV ranking and --help do not require plotting dependencies.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(11, 7))
    for rank, row in enumerate(rows, start=1):
        label = (
            f"#{rank}: d={row['d_model']}, heads={row['nhead']}, "
            f"layers={row['num_layers']}, FFN={row['dim_feedforward']} | "
            f"{row['parameters']:,} params | mean LER={row['mean_ler']:.3%}"
        )
        ax.plot(rounds, row["lers"], marker="o", linewidth=2, label=label)
    ax.set_title(f"Top {len(rows)} architectures by mean validation LER")
    ax.set_xlabel("Circuit rounds")
    ax.set_ylabel("Validation logical error rate (lower is better)")
    ax.set_xticks(rounds)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=9)
    fig.text(0.5, 0.02, "Ranking gives each circuit round count equal weight.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("sweep_results.csv"))
    parser.add_argument("--output", type=Path, default=Path("top5_architectures.png"))
    args = parser.parse_args()
    try:
        rows = plot_top_architectures(args.csv, args.output)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"Cannot plot sweep: {error}\n")
    print(f"Saved top {len(rows)} architectures to {args.output}")


if __name__ == "__main__":
    main()
