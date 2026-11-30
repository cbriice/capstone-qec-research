import itertools
import copy
import csv

from pipeline.config import load_config
from pipeline import train
from pipeline.train import run_training


# ==================================================
# SELECT SWEEP MODE
# Options: "architecture", "auxiliary", "combined"
# ==================================================

SWEEP_MODE = "auxiliary"

DATASET_DIRS = {
    0.333: train.DATA_DIR,
    0.1: "pipeline/data/empty_010/",
    0.2: "pipeline/data/empty_020/",
}


def main():
    cfg = load_config()

    # Architecture hyperparameters
    architecture_space = {
        "d_model": [16, 32],
        "nhead": [1, 2, 4],
        "num_layers": [1, 2, 3, 4],
        "dim_feedforward": [64, 128],
    }

    # Auxiliary hyperparameters
    auxiliary_space = {
        "activation": ["gelu", "relu"],
        "dropout": [0.0, 0.05, 0.1, 0.2],
        "warmup_ratio": [0.0, 0.05, 0.1, 0.2],
        "train_empty_keep_fraction": [0.1, 0.2],
    }

    # Select which hyperparameters to sweep
    if SWEEP_MODE == "architecture":
        search_space = architecture_space

    elif SWEEP_MODE == "auxiliary":
        search_space = auxiliary_space

    elif SWEEP_MODE == "combined":
        search_space = {
            **architecture_space,
            **auxiliary_space,
        }

    else:
        raise ValueError(f"Invalid sweep mode: {SWEEP_MODE}")

    keys = list(search_space.keys())

    combinations = list(
        itertools.product(*(search_space[k] for k in keys))
    )

    results = []

    print(f"\nSweep mode: {SWEEP_MODE}")
    print(f"Total combinations: {len(combinations)}")

    for i, values in enumerate(combinations):
        params = dict(zip(keys, values))

        # Copy the original configuration
        model_cfg = copy.deepcopy(cfg)

        encoder = model_cfg["training"]["encoder"]
        training = model_cfg["training"]
        dataset = model_cfg["dataset"]

        # Update only the parameters included in the sweep
        for key, value in params.items():

            if key in encoder:
                encoder[key] = value

            elif key in training:
                training[key] = value

            elif key in dataset:
                dataset[key] = value

            else:
                raise KeyError(f"Unknown parameter: {key}")

        # Validate architecture compatibility
        if encoder["d_model"] % encoder["nhead"] != 0:
            continue

        print(f"\nExperiment {i + 1}/{len(combinations)}")
        print(params)

        # Give each experiment a unique name within the sweep
        run_name = f"{SWEEP_MODE}_{i + 1:04d}"

        _, _, _, summary = run_training(
            model_cfg=model_cfg,
            run_name=run_name,
            return_summary=True
        )

        # Build a separate model to count parameters
        # with the explicit encoder API
        count_encoder = train.create_encoder(
            encoder,
            training["num_layers"]
        )

        count_model = train.Decoder(
            d=encoder["d_model"],
            encoder=count_encoder
        )

        num_params = sum(
            p.numel() for p in count_model.parameters()
        )

        del count_model, count_encoder

        # Record all hyperparameters, including fixed values
        row = {
            "sweep_mode": SWEEP_MODE,

            # Architecture parameters
            "d_model": encoder["d_model"],
            "nhead": encoder["nhead"],
            "num_layers": training["num_layers"],
            "dim_feedforward": encoder["dim_feedforward"],

            # Auxiliary parameters
            "activation": encoder["activation"],
            "dropout": encoder["dropout"],
            "warmup_ratio": training["warmup_ratio"],
            "train_empty_keep_fraction": (
                dataset["train_empty_keep_fraction"]
            ),

            # Other training parameters
            "batch_size": training["batch_size"],
            "num_epochs": training["num_epochs"],
            "lr": training["lr"],
            "weight_decay": training["weight_decay"],
            "lr_scheduler": training["lr_scheduler"],

            # General information
            "seed": cfg["seed"],
            "parameters": num_params,
        }

        # Existing ler_r*/loss_r* columns refer to the
        # selected best checkpoint, so plot_sweep ranks
        # all models using the same selection rule.
        row["checkpoint"] = "best_model"
        row["output_dir"] = summary["output_dir"]

        for name in ("best", "final"):
            metrics = summary[name]

            row[f"{name}_step"] = metrics["step"]
            row[f"{name}_mean_val_loss"] = (
                metrics["mean_val_loss"]
            )

            prefix = "" if name == "best" else "final_"

            for r, ler in metrics["lers"].items():
                row[f"{prefix}ler_r{r}"] = ler

            for r, loss in metrics["losses"].items():
                row[f"{prefix}loss_r{r}"] = loss

        results.append(row)

        # Save results separately for each sweep mode
        csv_name = f"{SWEEP_MODE}_sweep_results.csv"

        with open(csv_name, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=results[0].keys()
            )
            writer.writeheader()
            writer.writerows(results)

    print("\nHyperparameter sweep complete!")
    print(f"Completed experiments: {len(results)}")
    print(f"Results saved to: {SWEEP_MODE}_sweep_results.csv")


if __name__ == "__main__":
    main()
