
"""Plot top configurations without retraining:
python -m pipeline.plot_sweep.
"""

import argparse
import csv
import math
from pathlib import Path
import re


def load_top_architectures(csv_path, top=5):
    """Rank complete rows by mean validation LER,
    breaking ties by model size.
    """

    with Path(csv_path).open(newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []

        required = {
            "d_model",
            "nhead",
            "num_layers",
            "dim_feedforward",
            "parameters",
        }

        missing = required - set(fields)

        if missing:
            raise ValueError(
                f"Missing CSV columns: {', '.join(sorted(missing))}"
            )

        round_columns = sorted(
            (int(match.group(1)), field)
            for field in fields
            if (match := re.fullmatch(r"ler_r(\d+)", field))
        )

        if not round_columns:
            raise ValueError(
                "CSV must contain validation columns such as ler_r3."
            )

        rows = []

        for line, row in enumerate(reader, start=2):
            try:
                architecture = {
                    field: int(row[field])
                    for field in required
                }

                lers = [
                    float(row[field])
                    for _, field in round_columns
                ]

                auxiliary = {}

                if row.get("activation"):
                    auxiliary["activation"] = row["activation"]

                for field in (
                    "dropout",
                    "warmup_ratio",
                    "train_empty_keep_fraction",
                ):
                    if row.get(field):
                        auxiliary[field] = float(row[field])

            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid or incomplete numeric values "
                    f"on CSV line {line}."
                ) from error

            if any(
                not math.isfinite(value) or not 0 <= value <= 1
                for value in lers
            ):
                raise ValueError(
                    f"LER values on CSV line {line} "
                    "must be finite and in [0, 1]."
                )

            rows.append({
                **architecture,
                **auxiliary,
                "sweep_mode": row.get(
                    "sweep_mode", "architecture"
                ),
                "lers": lers,
                "mean_ler": sum(lers) / len(lers),
            })

    if not rows:
        raise ValueError(
            "CSV has no completed experiments to plot."
        )

    rows.sort(
        key=lambda row: (
            row["mean_ler"],
            row["parameters"]
        )
    )

    return [r for r, _ in round_columns], rows[:top]


def plot_top_architectures(csv_path, output_path, top=5):

    rounds, rows = load_top_architectures(csv_path, top)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(12, 8))

    mode = rows[0]["sweep_mode"]

    for rank, row in enumerate(rows, start=1):

        architecture_label = (
            f"d={row['d_model']}, "
            f"heads={row['nhead']}, "
            f"layers={row['num_layers']}, "
            f"FFN={row['dim_feedforward']}"
        )

        auxiliary_label = (
            f"activation={row.get('activation', 'N/A')}, "
            f"dropout={row.get('dropout', 'N/A')}, "
            f"warmup={row.get('warmup_ratio', 'N/A')}, "
            f"empty={row.get('train_empty_keep_fraction', 'N/A')}"
        )

        if mode == "auxiliary":
            label = (
                f"#{rank}: {auxiliary_label} | "
                f"mean LER={row['mean_ler']:.3%}"
            )

        elif mode == "combined":
            label = (
                f"#{rank}: {architecture_label}\n"
                f"{auxiliary_label} | "
                f"mean LER={row['mean_ler']:.3%}"
            )

        else:
            label = (
                f"#{rank}: {architecture_label} | "
                f"{row['parameters']:,} params | "
                f"mean LER={row['mean_ler']:.3%}"
            )

        ax.plot(
            rounds,
            row["lers"],
            marker="o",
            linewidth=2,
            label=label
        )

    ax.set_title(
        f"Top {len(rows)} {mode} configurations "
        "by mean validation LER"
    )

    ax.set_xlabel("Circuit rounds")
    ax.set_ylabel(
        "Validation logical error rate (lower is better)"
    )

    ax.set_xticks(rounds)
    ax.set_ylim(bottom=0)

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=1)
    )

    ax.grid(alpha=0.25)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        fontsize=9
    )

    fig.text(
        0.5,
        0.02,
        "Ranking gives each circuit round count equal weight.",
        ha="center",
        fontsize=9
    )

    fig.tight_layout(rect=(0, 0.06, 1, 1))

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--mode",
        choices=["architecture", "auxiliary", "combined"],
        default="architecture"
    )

    parser.add_argument(
        "--csv",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--top",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if args.top < 1:
        parser.error("--top must be at least 1")

    csv_path = args.csv or Path(
        f"{args.mode}_sweep_results.csv"
    )

    output_path = args.output or Path(
        f"top{args.top}_{args.mode}.png"
    )

    try:
        rows = plot_top_architectures(
            csv_path,
            output_path,
            args.top
        )

    except (OSError, ValueError, ImportError) as error:
        parser.exit(
            1,
            f"Cannot plot sweep: {error}\n"
        )

    print(
        f"Saved top {len(rows)} configurations "
        f"to {output_path}"
    )


if __name__ == "__main__":
    main()
