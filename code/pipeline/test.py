"""
hand written and maintained testing script. includes MWPM baseline for same dataset as was trained on
hardcoded:
- training and dataset paths    :18-19
- path to save plot              :76
"""
import torch, json
from pipeline.train import Decoder, create_encoder
from pipeline.stim_preprocessing import load_tokens
from pipeline.config import load_config
import matplotlib.pyplot as plt
from pathlib import Path
import stim
import numpy as np
from pymatching import Matching

def test():
    DATASET = Path("pipeline/data/2026-12-02_z_si1000_1e-3_1-21")
    MODEL_PATH = "pipeline/data/train/2026-12-02_235812/best_model"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    print(f"Testing {MODEL_PATH}")

    train_cfg = json.loads(checkpoint["config"])
    # pull current config and match. if current config not the same as saved, then model.load_state_dict() fails because Decoder() pulls module-level config
    current_cfg = json.loads(json.dumps(load_config()["training"], default=str))
    arch_keys = ["encoder", "num_layers"]   # the keys that determine architecture / state_dict shapes
    for k in arch_keys:
        assert train_cfg[k] == current_cfg[k], f"{k} mismatch:\n saved:   {train_cfg[k]}\n current: {current_cfg[k]}"

    # get rounds from config
    cfg = load_config()
    r_low, r_hi = cfg["rounds"]
    t = cfg["training"]
    include_t = train_cfg.get("include_t", True)     # checkpoints from before --no-t have no key and used t
    n_features = checkpoint["model"]["embed.weight"].shape[1]
    model = Decoder(d=t["encoder"]["d_model"], encoder=create_encoder(t["encoder"], t["num_layers"]), n_features=n_features).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    lers = []
    mwpm_lers = []
    ns = []
    for r in range(r_low, r_hi + 1):
        # transformer test
        X, y = load_tokens(DATASET, "test", r, include_t=include_t)
        X, y = X.to(device), y.to(device)
        with torch.no_grad():
            logits = torch.cat([model(xc) for xc in X.split(10000)])
            preds = (logits > 0).float()
            ler = (preds != y).float().mean() 
            lers.append(ler.item())
        ns.append(len(y))
        del X, y
        # MWPM comparison
        dem = stim.DetectorErrorModel.from_file(DATASET / "circuits" / f"r{r:03d}.dem")
        f = np.load(DATASET / "test" / f"r{r:03d}.npz")
        pred = Matching.from_detector_error_model(dem).decode_batch(f["dets"])
        mwpm_ler = (pred[:, 0] != f["obs"][:, 0]).mean()
        del f
        mwpm_lers.append(mwpm_ler)
        print(f"r={r} | TRANSFORMER={ler:.4f}, MWPM={mwpm_ler:.4f}")

    # function to take standard error of logical error rate over n shots. p=LER n=num_shots at given r
    def se(p, n):
        p, n = np.asarray(p), np.asarray(n)
        return np.sqrt(p * (1 - p) / n)

    # normalize per-shot LER to per-round LER: eps = (1 - (1 - 2 LER)^(1/r)) / 2  (see research_log/mwpm_headroom.md)
    # SE propagated through d eps / d LER = (1 - 2 LER)^(1/r - 1) / r
    rs = np.arange(r_low, r_hi + 1)
    def per_round(p, n):
        p = np.asarray(p)
        return (1 - (1 - 2 * p) ** (1 / rs)) / 2, se(p, n) * (1 - 2 * p) ** (1 / rs - 1) / rs

    eps, eps_se = per_round(lers, ns)
    mwpm_eps, mwpm_eps_se = per_round(mwpm_lers, ns)

    fig, ax = plt.subplots()
    ax.errorbar(rs, eps, yerr=eps_se, capsize=3, label="Transformer")
    ax.errorbar(rs, mwpm_eps, yerr=mwpm_eps_se, capsize=3, label="MWPM", color='r')
    ax.legend()
    plt.title("Z memory LERs for each round count 1-10 at p=1e-3 dynamic p (AQ1 Table S1 ratios)")
    plt.xlabel("rounds")
    ax.set_yscale("log", nonpositive="clip")   # clip: an error bar reaching <= 0 runs to the axis edge instead of vanishing
    ax.grid(axis="y", which="both", alpha=0.3)
    plt.ylabel("per-round LER ε (log scale)")
    path = Path("train_plots/2026-12-03_001838/test_p=1e-3_normalized.png")
    fig.savefig(path)
    print(f"Saved plot to {path}")

if __name__ == "__main__":
    test()
