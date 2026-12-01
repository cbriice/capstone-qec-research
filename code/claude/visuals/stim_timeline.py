"""Timeline diagrams of the d=3 rotated memory-Z circuit, for slides.

Run from code/:  .venv/bin/python -m claude.visuals.stim_timeline
Writes SVG + PNG (PNG via ImageMagick `convert`) next to this file.
Qubits are renumbered 0..16 so the diagram has no empty rows for unused Stim indices;
QUBIT_COORDS still labels each row with its lattice position.
"""
import subprocess
from pathlib import Path

import stim

from pipeline.generate_data import make_circuit

OUT = Path(__file__).parent
D, ROUNDS, P = 3, 3, 1e-3       # rounds=3 shows first round, the REPEAT body, and final data readout


def compact(c: stim.Circuit, m: dict[int, int]) -> stim.Circuit:
    out = stim.Circuit()
    for inst in c:
        if isinstance(inst, stim.CircuitRepeatBlock):
            out.append(stim.CircuitRepeatBlock(inst.repeat_count, compact(inst.body_copy(), m)))
        else:
            ts = [stim.GateTarget(m[t.value]) if t.is_qubit_target else t for t in inst.targets_copy()]
            out.append(stim.CircuitInstruction(inst.name, ts, inst.gate_args_copy()))
    return out


for name, circuit in {
    "rotated_memory_z_d3_timeline": make_circuit(D, ROUNDS, P, "z", dynamic_p=True),   # noise as in our dynamic-p data
    "rotated_memory_z_d3_timeline_noiseless": stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=D, rounds=ROUNDS),
}.items():
    m = {q: i for i, q in enumerate(sorted(circuit.get_final_qubit_coordinates()))}
    svg = OUT / f"{name}.svg"
    svg.write_text(str(compact(circuit, m).diagram("timeline-svg")))
    subprocess.run(["convert", "-density", "200", "-background", "white", "-flatten", svg, svg.with_suffix(".png")],
                   check=True)
    print(f"wrote {svg.with_suffix('.png')}")
