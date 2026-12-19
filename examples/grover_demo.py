"""Grover search on 5 qubits: final distribution and success probability vs. iterations.

Saves docs/grover.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from qsim import StatevectorSimulator, algorithms  # noqa: E402

N_QUBITS = 5
TARGET = "10110"
OUT = Path(__file__).resolve().parents[1] / "docs" / "grover.png"

sim = StatevectorSimulator(seed=0)
k_opt = algorithms.optimal_grover_iterations(N_QUBITS)
result = sim.run(algorithms.grover(N_QUBITS, TARGET), shots=2000)
probs = result.state.probabilities()

iters = list(range(0, 13))
success = [sim.run(algorithms.grover(N_QUBITS, TARGET, iterations=k)).probabilities().get(TARGET, 0) for k in iters]
# iterations=0 still builds a valid circuit (just the uniform superposition)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
labels = [format(i, f"0{N_QUBITS}b") for i in range(2**N_QUBITS)]
colors = ["#d1495b" if lab == TARGET else "#8da9c4" for lab in labels]
ax1.bar(range(len(probs)), probs, color=colors)
ax1.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
ax1.set_ylabel("Probability")
ax1.set_title(f"Grover, n={N_QUBITS}, target |{TARGET}⟩, {k_opt} iterations")

ax2.plot(iters, success, "o-", color="#2e4057")
ax2.axvline(k_opt, ls="--", color="#d1495b", label=f"optimal k = {k_opt}")
ax2.set_xlabel("Grover iterations")
ax2.set_ylabel("P(target)")
ax2.set_title("Success probability oscillates with iteration count")
ax2.legend()
ax2.grid(alpha=0.3)

fig.tight_layout()
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=140)
print(f"P(target) after {k_opt} iterations = {probs[int(TARGET, 2)]:.4f}")
print(f"Most frequent of {result.shots} shots: {result.most_frequent()}")
print(f"Saved {OUT}")
