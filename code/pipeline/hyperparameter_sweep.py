import itertools
import copy
import csv

from pipeline.config import load_config
from pipeline import train
from pipeline.train import run_training

def main():
    cfg = load_config()

    #start with a small search space
    search_space = {
        "d_model": [8, 16, 32],
        "nhead": [1, 2, 4],
        "num_layers": [1, 2, 3, 4],
        "dim_feedforward": [16, 32],
    }

    keys = list(search_space.keys())

    combinations = list(itertools.product(*(search_space[k] for k in keys)))
    results = []

    for i, values in enumerate(combinations):
        params = dict(zip(keys, values))

        if params["d_model"] % params["nhead"] != 0:
            continue

        print(params)

        model_cfg = {
            "encoder": copy.deepcopy(
                cfg["training"]["encoder"]
            ),
            "num_layers": params["num_layers"]
        }

        model_cfg["encoder"].update({
            "d_model": params["d_model"],
            "nhead": params["nhead"],
            "dim_feedforward": params["dim_feedforward"]
        })

        run_name = f"experimentz_{i + 1:03d}"
        _, _, _, summary = run_training(
            model_cfg={"training": model_cfg}, run_name=run_name, return_summary=True
        )

        # Build a separate model to count parameters with the new explicit encoder API.
        count_encoder = train.create_encoder(model_cfg["encoder"], model_cfg["num_layers"])
        count_model = train.Decoder(d=params["d_model"], encoder=count_encoder)
        num_params = sum(p.numel() for p in count_model.parameters())
        del count_model, count_encoder

        row = {
            **params,
            "seed": cfg["seed"],
            "parameters": num_params,
        }

        # Existing ler_r*/loss_r* columns refer to the selected best checkpoint,
        # so plot_sweep ranks all architectures using the same selection rule.
        row["checkpoint"] = "best_model"
        row["output_dir"] = summary["output_dir"]
        for name in ("best", "final"):
            metrics = summary[name]
            row[f"{name}_step"] = metrics["step"]
            row[f"{name}_mean_val_loss"] = metrics["mean_val_loss"]
            prefix = "" if name == "best" else "final_"
            for r, ler in metrics["lers"].items():
                row[f"{prefix}ler_r{r}"] = ler
            for r, loss in metrics["losses"].items():
                row[f"{prefix}loss_r{r}"] = loss

        results.append(row)

        with open("sweep_results.csv", "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=results[0].keys()
            )
            writer.writeheader()
            writer.writerows(results)

    print("\nHyperparameter sweep complete!")


if __name__ == "__main__":
    main()
