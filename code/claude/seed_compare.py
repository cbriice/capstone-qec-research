"""Test several trained models (e.g. different training seeds) on one dataset and plot them against MWPM.

Same evaluation as pipeline/test.py (test split, model built from config.py, plain MWPM on the same shots),
but MWPM and the tokens are computed once per round count and shared by every model.
Run from code/:  .venv/bin/python -m claude.seed_compare
Output: OUT.png (left: LER vs rounds, right: transformer LER / MWPM LER) and OUT.json (all numbers).
Printed z per round is the paired test on shots where exactly one decoder is wrong: z > 0 means the
transformer is better than MWPM, |z| > 2 is the rough significance line.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import stim
import torch
from pymatching import Matching

from pipeline.config import load_config
from pipeline.stim_preprocessing import load_tokens
from pipeline.train import Decoder, create_encoder

DATASET = Path("pipeline/data/2026-11-30_171923")
MODELS = [
    "pipeline/data/train/2026-11-30_214719/best_model",     # seed 1234
    "pipeline/data/train/2026-12-01_000832/best_model",     # seed 42
    "pipeline/data/train/2026-12-01_002419/best_model",     # seed 420
    "pipeline/data/train/2026-12-01_003043/best_model",     # seed 22                                          
]
OUT = Path("claude/visuals/seed_compare")


def load_model(path: str, device: str) -> tuple[Decoder, int, bool]:
    ckpt = torch.load(path, map_location=device)
    saved = json.loads(ckpt["config"])
    t = load_config()["training"]
    current = json.loads(json.dumps(t, default=str))
    for k in ["encoder", "num_layers"]:                     # same check as test.py: Decoder is built from config.py
        assert saved[k] == current[k], f"{path}: {k} differs from config.py\n saved:   {saved[k]}\n current: {current[k]}"
    model = Decoder(d=t["encoder"]["d_model"], encoder=create_encoder(t["encoder"], t["num_layers"]),
                    n_features=ckpt["model"]["embed.weight"].shape[1]).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), saved.get("seed"), saved.get("include_t", True)   # no key: trained before --no-t, used t


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = [(p, *load_model(p, device)) for p in MODELS if p]
    lo, hi = load_config()["rounds"]
    rounds = list(range(lo, hi + 1))
    res = {"dataset": str(DATASET), "rounds": rounds, "shots": [], "mwpm": [],
           "models": [{"path": p, "seed": s, "include_t": it, "ler": [], "z_vs_mwpm": []} for p, _, s, it in models]}

    for r in rounds:
        f = np.load(DATASET / "test" / f"r{r:03d}.npz")
        obs = f["obs"][:, 0].astype(bool)
        dem = stim.DetectorErrorModel.from_file(DATASET / "circuits" / f"r{r:03d}.dem")
        m_wrong = Matching.from_detector_error_model(dem).decode_batch(f["dets"])[:, 0].astype(bool) != obs
        X = {it: load_tokens(DATASET, "test", r, include_t=it)[0] for it in {m[3] for m in models}}
        res["shots"].append(len(obs))
        res["mwpm"].append(float(m_wrong.mean()))
        line = f"r={r:2d} | MWPM {100 * m_wrong.mean():.3f}%"
        for (_, model, seed, it), out in zip(models, res["models"]):
            with torch.no_grad():
                logits = torch.cat([model(x.to(device)) for x in X[it].split(10000)]).cpu().numpy()
            t_wrong = (logits > 0) != obs
            b, c = int((t_wrong & ~m_wrong).sum()), int((~t_wrong & m_wrong).sum())
            z = (c - b) / np.sqrt(b + c) if b + c else 0.0
            out["ler"].append(float(t_wrong.mean()))
            out["z_vs_mwpm"].append(float(z))
            line += f" | seed {seed}: {100 * t_wrong.mean():.3f}% (z {z:+.1f})"
        print(line)
        del X

    n = np.array(res["shots"])
    mw = np.array(res["mwpm"])
    se = lambda p: np.sqrt(p * (1 - p) / n)
    basis = json.loads((DATASET / "manifest.json").read_text())["config"]["circuit"]["basis"].upper()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    a1.errorbar(rounds, mw, yerr=se(mw), color="k", lw=2, capsize=3, label="MWPM")
    for out in res["models"]:
        ler = np.array(out["ler"])
        a1.errorbar(rounds, ler, yerr=se(ler), capsize=3, label=f"transformer, seed {out['seed']}")
        a2.plot(rounds, ler / mw, label=f"seed {out['seed']}")
    a1.set(yscale="log", xlabel="rounds", ylabel="LER (log scale)", title=f"memory-{basis} test LER")
    a2.axhline(1, color="k", ls="--", lw=1)
    a2.set(xlabel="rounds", ylabel="transformer LER / MWPM LER", title="below 1 = transformer beats MWPM")
    for a in (a1, a2):
        a.set_xticks(rounds)
        a.grid(which="both", alpha=0.3)
        a.legend()
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    OUT.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(f"saved {OUT.with_suffix('.png')} and {OUT.with_suffix('.json')}")


if __name__ == "__main__":
    main()
