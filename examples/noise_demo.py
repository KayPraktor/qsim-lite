"""How fast does a GHZ state lose fidelity under gate noise?

Simulates GHZ preparation for 2-6 qubits with a depolarizing noise model
(two-qubit error rate = 10x single-qubit rate) and with T1/T2 relaxation.
Saves docs/noise.png.
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from qsim import DensityMatrixSimulator, NoiseModel, StatevectorSimulator, algorithms, noise  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "noise.png"
p1_values = np.linspace(0, 0.01, 21)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))

for n in range(2, 7):
    circuit = algorithms.ghz(n)
    ideal = StatevectorSimulator().run(circuit).state
    fids = [
        DensityMatrixSimulator(NoiseModel.depolarizing(p)).run(circuit).state.fidelity_with_pure(ideal)
        for p in p1_values
    ]
    ax1.plot(p1_values * 100, fids, label=f"{n} qubits")
ax1.set_xlabel("single-qubit depolarizing rate p₁ (%)   [p₂ = 10·p₁]")
ax1.set_ylabel("GHZ fidelity")
ax1.set_title("GHZ fidelity vs gate error")
ax1.legend()
ax1.grid(alpha=0.3)

# T1/T2 relaxation: typical superconducting-qubit numbers
gate_times = np.linspace(0, 2e-6, 21)
for t1, t2 in [(100e-6, 150e-6), (50e-6, 70e-6), (20e-6, 20e-6)]:
    circuit = algorithms.ghz(4)
    ideal = StatevectorSimulator().run(circuit).state
    fids = []
    for tg in gate_times:
        chans = noise.thermal_relaxation(t1, t2, tg) if tg > 0 else []
        nm = NoiseModel(single_qubit=chans, two_qubit=chans)
        fids.append(DensityMatrixSimulator(nm).run(circuit).state.fidelity_with_pure(ideal))
    ax2.plot(gate_times * 1e6, fids, label=f"T1={t1 * 1e6:.0f}µs, T2={t2 * 1e6:.0f}µs")
ax2.set_xlabel("time per gate (µs)")
ax2.set_ylabel("GHZ-4 fidelity")
ax2.set_title("Effect of T1/T2 relaxation on a 4-qubit GHZ state")
ax2.legend()
ax2.grid(alpha=0.3)

fig.tight_layout()
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=140)
print(f"Saved {OUT}")
