"""Build a circuit, draw it, simulate it and read out results."""

import numpy as np

from qsim import Circuit, StatevectorSimulator

circuit = Circuit(3, "demo").h(0).cx(0, 1).cx(1, 2).rz(np.pi / 4, 2).h(2)

print(circuit.draw())
print(circuit)

result = StatevectorSimulator(seed=7).run(circuit, shots=1024)
print("\nState:", result.state.to_ket())
print("Counts:", dict(sorted(result.counts.items())))
print("<Z0 Z1> =", round(result.state.expectation("ZZI"), 4))
