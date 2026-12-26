"""Compare the token features [x, y, t, is_final] with and without is_z, on memory-Z and memory-X data.

Built on the team pipeline: generate_data.py makes the data, stim_preprocessing.make_tokens builds the
tokens, and train.py's create_encoder, get_elements and evaluate train the model with the config.py settings.

Run from code/:  python -m pipeline.analysis.compare_is_z           finds or makes the data, trains and tests every run, compares
                 python -m pipeline.analysis.compare_is_z --plot    only redraws the comparison from finished runs
Output: pipeline/data/compare_is_z/  one folder per run (train.log, history.json, best_model, results.json),
        plus compare.png and compare.csv. A run whose results.json has the same settings is not trained again.
"""

import argparse
import copy
import csv
import functools
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import stim
import torch
import torch.nn as nn
from pymatching import Matching

from pipeline import generate_data
from pipeline.config import DATA_DIR, load_config
from pipeline.stim_preprocessing import make_tokens
from pipeline.train import create_encoder, evaluate, get_elements, setup_logger

FEATURE_SETS = [["x", "y", "t", "is_final"],                                                    #event is always in
                ["x", "y", "t", "is_z", "is_final"]]
BASES = ["z", "x"]                                                                              #memory experiment basis
SEEDS = [1234]                                                                                  #training seeds; the data always uses the config.py seed
EVAL_ROUNDS = [3, 5, 7, 10]                                                                     #val rounds checked during training, as in train.py
OUT_DIR = DATA_DIR / "compare_is_z"
COLUMNS = ["event", "x", "y", "t", "is_z", "is_final"]                                          #column order of make_tokens
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]                                           #one per feature set
MARKERS = ["o", "s", "^", "D"]                                                                  #one per seed


def data_settings(cfg: dict) -> dict:
    keys = ("seed", "circuit", "rounds", "dataset")
    return json.loads(json.dumps({k: cfg[k] for k in keys}))                                    #json round trip so it compares equal to a manifest


def find_data(cfg: dict) -> Path | None:
    c, r = cfg["circuit"], cfg["rounds"][0]
    uniform = generate_data.make_circuit(c["distance"], r, c["p"], c["basis"])                  #skips folders made with --dynamic-p
    for manifest in sorted(DATA_DIR.glob("*/manifest.json"), reverse=True):                     #newest data folder first
        folder = manifest.parent
        made_with = json.loads(manifest.read_text(encoding="utf-8"))["config"]
        if data_settings(made_with) == data_settings(cfg) and \
                stim.Circuit.from_file(folder / "circuits" / f"r{r:03d}.stim") == uniform:
            return folder
    return None


def get_data(basis: str) -> Path:
    cfg = load_config()
    cfg["circuit"]["basis"] = basis                                                             #load_config returns config.CONFIG, so generate_data sees this
    folder = find_data(cfg)
    if folder is None:
        print(f"no memory-{basis.upper()} data with the config.py settings yet: generating it")
        sys.argv = sys.argv[:1]                                                                 #generate_data reads the command line: no --dynamic-p
        generate_data.main()
        folder = find_data(cfg)
    print(f"memory-{basis.upper()} data: {folder}")
    return folder


def load_shots(folder: Path, split: str, r: int) -> tuple[torch.Tensor, torch.Tensor]:
    f = np.load(folder / split / f"r{r:03d}.npz")
    dets, n = f["dets"], int(f["num_detectors"])
    if dets.shape[1] != n:                                                                      #older bit-packed runs
        dets = np.unpackbits(dets, axis=1, bitorder="little", count=n)
    return torch.from_numpy(dets), torch.from_numpy(f["obs"][:, 0]).float()                     #[shots, D] uint8 0/1, [shots] labels


def make_batch(dets: torch.Tensor, template: torch.Tensor) -> torch.Tensor:
    tokens = template.expand(len(dets), -1, -1).clone()                                         #copies the fixed columns to every shot
    tokens[:, :, 0] = dets                                                                      #event column
    return tokens                                                                               #[shots, D, 6]


def token_template(folder: Path, r: int, features: list[str]) -> torch.Tensor:
    basis = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["config"]["circuit"]["basis"]
    circuit = stim.Circuit.from_file(folder / "circuits" / f"r{r:03d}.stim")
    empty = np.zeros((1, circuit.num_detectors), dtype=bool)
    template = torch.from_numpy(make_tokens(circuit, empty, basis))                             #[1, D, 6], event column all 0
    shots = np.random.default_rng(0).random((64, circuit.num_detectors)) < 0.1
    assert torch.equal(make_batch(torch.from_numpy(shots), template),                           #only the event column may change from shot to shot
                       torch.from_numpy(make_tokens(circuit, shots, basis)))
    for k, name in enumerate(COLUMNS):
        if name != "event" and name not in features:
            template[:, :, k] = 0                                                               #a column of zeros adds nothing: same as removing it
    return template


def validate(model: nn.Module, loss_fn: nn.Module, val: dict, log) -> dict:
    out = {"ler": {}, "loss": {}}
    for r, (x, y) in val.items():
        out["ler"][r], out["loss"][r], _, _ = evaluate(model, loss_fn, x, y, log)               #train.py's evaluate
    out["val_loss"] = sum(out["loss"].values()) / len(val)                                      #train.py keeps the model with the lowest mean
    return out


def train_run(folder: Path, features: list[str], seed: int, run_dir: Path) -> tuple[nn.Module, dict]:
    cfg = load_config()
    t, (lo, hi) = cfg["training"], cfg["rounds"]
    B, E = t["batch_size"], t["num_epochs"]
    random.seed(seed)
    torch.manual_seed(seed)                                                                     #same order as train.run_training: same start weights
    encoder = create_encoder(t["encoder"], t["num_layers"])
    rounds = range(lo, hi + 1)
    train = {r: load_shots(folder, "train", r) for r in rounds}                                 #bytes, ~0.5 GB for 9M shots (float tokens: ~11 GB)
    chunks = [(r, i) for r in rounds for i in range(0, len(train[r][0]), B)]                    #same batches as train.py: one r per batch
    device, model, opt, scheduler, loss_fn = get_elements(t, E * len(chunks), t["encoder"], t["lr"], encoder)
    templates = {r: token_template(folder, r, features).to(device) for r in rounds}
    val = {}
    for r in [r for r in EVAL_ROUNDS if lo <= r <= hi]:
        dets, y = load_shots(folder, "val", r)
        val[r] = (make_batch(dets.to(device), templates[r]), y.to(device))
    every = 100 if cfg["dataset"]["train_val_shots"] <= 1e6 else 1000                           #validation interval from train.py
    log = setup_logger(str(run_dir / "train.log"))
    log.info("%s | data %s | tokens event, %s | seed %d | %d steps on %s",
             run_dir.name, folder.name, ", ".join(features), seed, E * len(chunks), device)
    history, best, best_state = [], None, None
    start = time.time()
    for epoch in range(E):
        random.shuffle(chunks)
        for i, (r, s) in enumerate(chunks):
            model.train()
            dets, y = train[r]
            loss = loss_fn(model(make_batch(dets[s:s + B].to(device), templates[r])), y[s:s + B].to(device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            scheduler.step()
            if i % every == 0 or (epoch == E - 1 and i == len(chunks) - 1):                     #train.py's checks plus the final weights
                m = validate(model, loss_fn, val, log) | {"step": epoch * len(chunks) + i + 1}
                history.append(m)
                log.info("step %6d | val loss %.5f | LER %s", m["step"], m["val_loss"],
                         "  ".join(f"r{r} {100 * v:.3f}%" for r, v in m["ler"].items()))
                if best is None or m["val_loss"] < best["val_loss"]:
                    best, best_state = m, copy.deepcopy(model.state_dict())
        log.info("epoch %d of %d done | %.1f min", epoch + 1, E, (time.time() - start) / 60)
    minutes = (time.time() - start) / 60
    model.load_state_dict(best_state)                                                           #test the best val checkpoint, like train.py's best_model
    torch.save({"config": json.dumps(t | {"seed": seed}, indent=2, default=str), "model": best_state,
                "validation": best}, run_dir / "best_model")
    (run_dir / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    log.info("best step %d | val loss %.5f | %.1f min", best["step"], best["val_loss"], minutes)
    return model, {"best_step": best["step"], "val_loss": best["val_loss"], "train_minutes": minutes}


@functools.lru_cache(maxsize=None)
def mwpm_ler(folder: Path, r: int) -> float:
    dem = stim.DetectorErrorModel.from_file(folder / "circuits" / f"r{r:03d}.dem")
    dets, y = load_shots(folder, "test", r)
    guess = Matching.from_detector_error_model(dem).decode_batch(dets.numpy())                  #same test shots as the transformer
    return float((guess[:, 0] != y.numpy()).mean())


@torch.no_grad()
def test_run(model: nn.Module, folder: Path, features: list[str]) -> list[dict]:
    model.eval()
    device = next(model.parameters()).device
    lo, hi = load_config()["rounds"]
    rows = []
    for r in range(lo, hi + 1):
        dets, y = load_shots(folder, "test", r)
        template = token_template(folder, r, features).to(device)
        logits = torch.cat([model(make_batch(d.to(device), template)) for d in dets.split(10000)])
        rows.append({"r": r, "shots": len(y), "ler": float(((logits.cpu() > 0).float() != y).float().mean()),
                     "mwpm": mwpm_ler(folder, r), "always0": float(y.mean())})
        print(f"  test r={r:3d} | transformer {100 * rows[-1]['ler']:.3f}% | MWPM {100 * rows[-1]['mwpm']:.3f}%")
    return rows


def run_name(basis: str, features: list[str], seed: int) -> str:
    return f"mem{basis.upper()}_{'_'.join(features)}_seed{seed}"                                #e.g. memZ_x_y_t_is_final_seed1234


def run_one(basis: str, folder: Path, features: list[str], seed: int) -> dict:
    cfg = load_config()
    settings = json.loads(json.dumps({"data": folder.name, "features": features, "seed": seed,
                                      "rounds": cfg["rounds"], "training": cfg["training"]}, default=str))
    run_dir = OUT_DIR / run_name(basis, features, seed)
    done = run_dir / "results.json"
    if done.exists() and json.loads(done.read_text(encoding="utf-8"))["settings"] == settings:
        print(f"{run_dir.name}: already trained and tested with these settings, skipping")
        return json.loads(done.read_text(encoding="utf-8"))
    run_dir.mkdir(parents=True, exist_ok=True)
    model, summary = train_run(folder, features, seed, run_dir)
    result = {"settings": settings, "basis": basis, "features": features, "seed": seed, **summary,
              "rounds": test_run(model, folder, features)}
    done.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def per_round(ler: float, r: int) -> float:
    return (1 - max(1 - 2 * ler, 1e-12) ** (1 / r)) / 2                                         #eps from LER = (1 - (1 - 2 eps)^r) / 2


def x_mwpm(row: dict) -> float:
    eps_mwpm = per_round(row["mwpm"], row["r"])
    return per_round(row["ler"], row["r"]) / eps_mwpm if eps_mwpm > 0 else float("nan")         #nan if MWPM made no errors


def pooled(res: dict, key: str) -> float:
    rows = res["rounds"]
    return sum(x[key] * x["shots"] for x in rows) / sum(x["shots"] for x in rows)


def label(res: dict) -> str:
    seed = f" (seed {res['seed']})" if len(SEEDS) > 1 else ""
    return ", ".join(res["features"]) + seed


def print_table(results: list[dict]) -> None:
    print(f"\n{'memory':<7}{'tokens: event +':<30}{'seed':>6}{'best step':>11}{'val loss':>10}{'test LER':>10}"
          f"{'MWPM':>9}{'always-0':>10}{'xMWPM mean':>12}{'worst':>12}{'within 2x':>11}{'vs 1st':>8}{'min':>7}")
    for res in results:
        x = np.array([x_mwpm(row) for row in res["rounds"]])
        worst = int(np.nanargmax(x)) if not np.isnan(x).all() else 0
        first = next(f for f in results if f["basis"] == res["basis"] and f["seed"] == res["seed"])
        worst_at = f"{x[worst]:.2f} (r{res['rounds'][worst]['r']})"
        within = f"{sum(v <= 2 for v in x)}/{len(x)}"
        print(f"{res['basis'].upper():<7}{', '.join(res['features']):<30}{res['seed']:>6}{res['best_step']:>11}"
              f"{res['val_loss']:>10.5f}{100 * pooled(res, 'ler'):>9.3f}%{100 * pooled(res, 'mwpm'):>8.3f}%"
              f"{100 * pooled(res, 'always0'):>9.2f}%{np.nanmean(x):>12.2f}"
              f"{worst_at:>12}{within:>11}"
              f"{pooled(res, 'ler') / pooled(first, 'ler'):>8.2f}{res['train_minutes']:>7.1f}")
    n = sum(row["shots"] for row in results[0]["rounds"])
    p = pooled(results[0], "ler")
    print(f"\ntest LER is pooled over r; its test-set noise is about +-{100 * np.sqrt(p * (1 - p) / n) / p:.0f}% (1 SE)."
          f" xMWPM = per-round error / MWPM's. 'vs 1st' = test LER / the first feature set's (same basis, seed).")
    print("one training seed per line: seed-to-seed spread is usually larger than test noise, so add SEEDS to check a gap.")


def write_csv(results: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["basis", "features", "seed", "r", "shots", "ler", "mwpm", "always0", "eps", "eps_mwpm", "x_mwpm"])
        for res in results:
            for row in res["rounds"]:
                w.writerow([res["basis"], " ".join(res["features"]), res["seed"], row["r"], row["shots"], row["ler"],
                            row["mwpm"], row["always0"], per_round(row["ler"], row["r"]),
                            per_round(row["mwpm"], row["r"]), x_mwpm(row)])


def plot(results: list[dict], path: Path) -> None:
    bases = [b for b in BASES if any(res["basis"] == b for res in results)]
    fig, axes = plt.subplots(2, len(bases), figsize=(6 * len(bases), 7.5), sharex=True, squeeze=False)
    for col, basis in enumerate(bases):
        top, bottom = axes[0, col], axes[1, col]
        mine = [res for res in results if res["basis"] == basis]
        for res in mine:
            k = FEATURE_SETS.index(res["features"]) if res["features"] in FEATURE_SETS else 0
            style = {"color": COLORS[k % len(COLORS)], "marker": MARKERS[SEEDS.index(res["seed"]) % len(MARKERS)]
                     if res["seed"] in SEEDS else "o", "ms": 5, "lw": 2, "label": label(res)}
            r = np.array([row["r"] for row in res["rounds"]])
            ler = np.array([row["ler"] for row in res["rounds"]])
            n = np.array([row["shots"] for row in res["rounds"]])
            top.errorbar(r, 100 * ler, yerr=100 * np.sqrt(ler * (1 - ler) / n), capsize=3, **style)
            bottom.plot(r, [x_mwpm(row) for row in res["rounds"]], **style)
        rows = mine[0]["rounds"]
        top.plot([row["r"] for row in rows], [100 * row["mwpm"] for row in rows], color="#191919", ls="--", lw=1.5,
                 label="MWPM")
        bottom.axhline(1, color="#191919", ls="--", lw=1.5, label="MWPM")
        bottom.axhline(2, color="#999999", ls=":", lw=1.5, label="2x MWPM")
        top.set_title(f"Memory {basis.upper()}")
        top.set_ylabel("logical error rate (%)")
        bottom.set_ylabel("per-round error / MWPM")
        bottom.set_xlabel("rounds r")
        bottom.set_ylim(bottom=0)
        for ax in (top, bottom):
            ax.grid(color="#e5e5e5", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
    handles = {}
    for ax in (axes[0, 0], axes[1, 0]):
        for h, name in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(name, h)
    names = sorted(handles, key=lambda name: name in ("MWPM", "2x MWPM"))                       #feature sets first, references last
    fig.legend([handles[name] for name in names], [name if name in ("MWPM", "2x MWPM") else f"event, {name}" for name in names],
               loc="lower center", ncol=min(len(handles), 4), frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def compare(results: list[dict]) -> None:
    if not results:
        print(f"no finished runs in {OUT_DIR}")
        return
    print_table(results)
    write_csv(results, OUT_DIR / "compare.csv")
    plot(results, OUT_DIR / "compare.png")
    print(f"saved {OUT_DIR / 'compare.png'} and {OUT_DIR / 'compare.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot", action="store_true", help="only redraw the comparison from finished runs")
    plot_only = parser.parse_args().plot
    for features in FEATURE_SETS:
        assert all(name in COLUMNS[1:] for name in features), f"unknown feature in {features}, use {COLUMNS[1:]}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for basis in BASES:
        folder = None if plot_only else get_data(basis)
        for seed in SEEDS:
            for features in FEATURE_SETS:
                done = OUT_DIR / run_name(basis, features, seed) / "results.json"
                if not plot_only:
                    results.append(run_one(basis, folder, features, seed))
                elif done.exists():
                    results.append(json.loads(done.read_text(encoding="utf-8")))
    compare(results)


if __name__ == "__main__":
    main()
