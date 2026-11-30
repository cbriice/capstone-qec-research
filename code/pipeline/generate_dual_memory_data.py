"""Generate train / val / test data where every shot carries BOTH logical labels (Z_L and X_L) from the same errors.

Circuit: Stim's rotated_memory_z noisy rounds, unchanged. The one-basis data reset / data readout at the two ends is
replaced by a noiseless MPP of every stabilizer (a perfect time boundary for X and Z alike), and both logicals are
declared as Pauli-target observables at both boundaries: obs k = "did the noise flip logical k between start and end".

Run like generate_data.py:  .venv/bin/python pipeline/generate_dual_memory_data.py [--dynamic-p]
Output: code/pipeline/data/<YYYY-MM-DD_HHMMSS>_dual/, same layout as generate_data.py except
obs is [n, 2]: column 0 = Z_L flip, column 1 = X_L flip
(--per-round: [n, 2r], one (Z_L, X_L) frame-flip pair per round, XOR over rounds = block label). dets is [n, 8 * (r + 1)] at d=3 (every layer has all stabilizers).
"""

import argparse
import json
import time
from datetime import datetime, timezone
from importlib.metadata import version
from typing import Any

import numpy as np
import stim

from pipeline.config import DATA_DIR, load_config
from pipeline.generate_data import SPLIT_IDS, SPLITS, sample_round, shots_per_round

OBS_NAMES = ("Z_L", "X_L")   # observable index -> logical


def noise_kwargs(p: float, dynamic_p: bool) -> dict[str, float]:
    # Same mapping as generate_data.make_circuit. dynamic_p: relative strengths from AQ1 Table S1 (SI1000),
    # as far as Stim's four generator channels can express them.
    if not dynamic_p:
        return dict(after_clifford_depolarization=p, before_round_data_depolarization=p,
                    before_measure_flip_probability=p, after_reset_flip_probability=p)
    return dict(after_clifford_depolarization=p, before_round_data_depolarization=2 * p,
                before_measure_flip_probability=5 * p, after_reset_flip_probability=2 * p)


def make_dual_circuit(distance: int, rounds: int, p: float, dynamic_p: bool = False,
                      per_round: bool = False) -> stim.Circuit:
    """per_round=False: 2 observables, (Z_L, X_L) flip between the start and end boundaries.
    per_round=True: 2 * rounds observables; obs 2t / 2t+1 = Z_L / X_L frame flip between cut t and cut t+1, where
    cut 0 = start boundary and cut t = right after round t's ancilla readout. XOR over t = the block label."""
    gen = stim.Circuit.generated("surface_code:rotated_memory_z", distance=distance, rounds=rounds,
                                 **noise_kwargs(p, dynamic_p))
    ins = list(gen.flattened())            # REPEAT unrolled, SHIFT_COORDS baked into detector coordinates
    coords = gen.get_final_qubit_coordinates()

    # --- read the layout off Stim's circuit ---------------------------------------------------------------------
    mr = [i for i, x in enumerate(ins) if x.name == "MR"]                  # one MR per round, all ancillas
    first_tick = next(i for i, x in enumerate(ins) if x.name == "TICK")    # end of the initial reset block
    data_m = next(i for i, x in enumerate(ins) if x.name == "M")           # final data readout (Z basis)
    round1_end = next((i for i in range(mr[0], data_m) if ins[i].name == "TICK"), data_m)  # r=1: no TICK
    ancillas = [t.value for t in ins[mr[0]].targets_copy()]                # MR record order
    x_ancillas = {t.value for x in ins[:mr[0]] if x.name == "H" for t in x.targets_copy()}  # memory_z: H only on X ancillas
    data_at = {tuple(xy): q for q, xy in coords.items() if xy[0] % 2 == 1 and xy[1] % 2 == 1}

    def support(a: int) -> list[int]:                                       # data qubits diagonal to ancilla a
        ax, ay = coords[a]
        return [data_at[(ax + dx, ay + dy)] for dx in (-1, 1) for dy in (-1, 1) if (ax + dx, ay + dy) in data_at]

    # --- the pieces we add ----------------------------------------------------------------------------------
    n = len(ancillas)
    stabs = " ".join("*".join(f"{'X' if a in x_ancillas else 'Z'}{q}" for q in support(a)) for a in ancillas)
    perfect_round = stim.Circuit(f"MPP {stabs}")                            # noiseless: nothing attaches noise to it
    z_l = " ".join(f"Z{data_at[(x, 1.0)]}" for x in range(1, 2 * distance, 2))   # top row of data
    x_l = " ".join(f"X{data_at[(1.0, y)]}" for y in range(1, 2 * distance, 2))   # left column of data
    def cut(k: int) -> stim.Circuit:                                        # open / close observable pair k
        return stim.Circuit(f"OBSERVABLE_INCLUDE({2 * k}) {z_l}\nOBSERVABLE_INCLUDE({2 * k + 1}) {x_l}")

    def boundary_detectors(t: int) -> stim.Circuit:
        # ancilla j: latest n measurements vs the n before them (MPP <-> MR, same ancilla order in both)
        return stim.Circuit("\n".join(f"DETECTOR({coords[a][0]}, {coords[a][1]}, {t}) rec[{j - n}] rec[{j - 2 * n}]"
                                      for j, a in enumerate(ancillas)))

    # --- splice ---------------------------------------------------------------------------------------------
    out = stim.Circuit()
    for i, x in enumerate(ins[:data_m - 1]):        # stop before the data readout and its X_ERROR
        if i == first_tick:                         # after reset (+ reset noise), before round-1 noise
            out += perfect_round
            out += cut(0)
        if x.name == "DETECTOR" and mr[0] < i < round1_end:
            continue                                # drop Stim's round-1 detectors (Z stabilizers only)
        out.append(x)
        if i == mr[0]:
            out += boundary_detectors(0)            # round 1 vs start boundary, X and Z
        if per_round and i in mr:                   # cut after round t's readout: close pair t-1, open pair t
            t = mr.index(i) + 1
            out += cut(t - 1)
            if t < rounds:
                out += cut(t)
    out += perfect_round
    out += boundary_detectors(rounds)               # end boundary vs round r
    if not per_round:
        out += cut(0)

    assert ins[data_m - 1].name == "X_ERROR"        # the before-measure flip we dropped with the readout
    assert out.num_detectors == n * (rounds + 1) and out.num_observables == (2 * rounds if per_round else 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dynamic-p", action="store_true", help="SI1000-style relative strengths (AQ1 Table S1)")
    parser.add_argument("--per-round", action="store_true",
                        help="obs [n, 2r]: per-round frame-flip labels (rolling-window work); XOR over rounds = block label")
    args = parser.parse_args()
    cfg = load_config()
    c = cfg["circuit"]

    run_dir = DATA_DIR / (datetime.now().strftime("%Y-%m-%d_%H%M%S") + ("_dual_per_round" if args.per_round else "_dual"))
    for sub in ("circuits", *SPLITS):
        (run_dir / sub).mkdir(parents=True)

    plans = {split: shots_per_round(cfg, split) for split in SPLITS}
    all_rounds = sorted({r for plan in plans.values() for r, k in plan.items() if k > 0})
    manifest: dict[str, Any] = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {pkg: version(pkg) for pkg in ("stim", "numpy")},
        "config": cfg,                              # circuit.basis is ignored here: both logicals are labelled
        "circuit_type": "dual_memory",
        "dynamic_p": args.dynamic_p,
        "per_round": args.per_round,
        "noise": noise_kwargs(c["p"], args.dynamic_p),
        "format": ("dets [n, num_detectors], obs [n, 2r]: obs[:, 2t] / obs[:, 2t+1] = Z_L / X_L frame flip in round t+1"
                   if args.per_round else "dets [n, num_detectors], obs [n, 2] = (Z_L flip, X_L flip)")
                  + ", uint8 0/1, not bit-packed",
        "splits": {split: {} for split in SPLITS},
    }

    t0 = time.perf_counter()
    for r in all_rounds:
        circuit = make_dual_circuit(c["distance"], r, c["p"], args.dynamic_p, args.per_round)
        dem = circuit.detector_error_model(decompose_errors=True)   # raises if any detector/observable is non-deterministic
        circuit.to_file(run_dir / "circuits" / f"r{r:03d}.stim")
        dem.to_file(run_dir / "circuits" / f"r{r:03d}.dem")

        for split in SPLITS:
            k = plans[split].get(r, 0)
            if k == 0:
                continue
            empty_keep = cfg["dataset"]["train_empty_keep_fraction"] if split == "train" else 1.0
            rng = np.random.default_rng([cfg["seed"], SPLIT_IDS[split], r])
            dets, obs, empty_before = sample_round(dem, k, empty_keep, rng)
            block = obs.reshape(len(obs), -1, 2).sum(1) % 2            # (Z_L, X_L) block label; = obs if not per_round
            np.savez_compressed(run_dir / split / f"r{r:03d}.npz", dets=dets, obs=obs,
                                rounds=np.int64(r), num_detectors=np.int64(circuit.num_detectors))
            manifest["splits"][split][str(r)] = {
                "shots": k,
                "num_detectors": circuit.num_detectors,
                **{f"label_rate_{name}": float(block[:, j].mean()) for j, name in enumerate(OBS_NAMES)},
                "label_rate_both": float(block.all(axis=1).mean()),
                "empty_fraction": float((~dets.any(axis=1)).mean()),
                "empty_fraction_before_drop": empty_before,
            }
        print(f"r={r:3d} | " + " | ".join(f"{s} {plans[s].get(r, 0):>7,}" for s in SPLITS)
              + f" | {time.perf_counter() - t0:6.1f} s", flush=True)

    with open(run_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print(f"done in {time.perf_counter() - t0:.0f} s -> {run_dir}")


if __name__ == "__main__":
    main()
