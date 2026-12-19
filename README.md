# qsim-lite

A quantum circuit simulator written from scratch in Python with only NumPy as a dependency.
It has an exact **state-vector** backend and a **density-matrix** backend with realistic noise
(depolarizing, T1/T2 relaxation, readout error). Textbook algorithms (QFT, Grover, Bernstein–Vazirani,
Deutsch–Jozsa, GHZ) are included and checked against known results in the tests.

I built this to understand what Qiskit or Cirq do under the hood. The goal was a simulator small enough
to read in one sitting but fast enough to be useful.

```text
q0: ─[H]────●───────────────────────────
q1: ───────[X]────●─────────────────────
q2: ─────────────[X]───[RZ(π/4)]───[H]──
```

## Features

- **Circuit builder** with a chaining API: `H, X, Y, Z, S, T, √X, RX, RY, RZ, P, U`, `CX, CY, CZ, CP, CRZ, SWAP`,
  Toffoli, multi-controlled X/Z, arbitrary unitaries and diagonal phase oracles.
- **State-vector simulator:** gates are applied by tensor contraction (`O(2ⁿ)` per gate) instead of
  building `2ⁿ × 2ⁿ` matrices. It runs 22 qubits on a laptop.
- **Diagonal fast path:** Z, S, T, RZ, CZ, CP and oracles are applied as an element-wise multiply.
- **Density-matrix simulator** with Kraus-operator noise channels and a configurable `NoiseModel`.
- Measurement sampling, marginal probabilities, projective mid-circuit measurement, Pauli expectation values.
- Circuit utilities: `inverse()`, `compose()`, `depth()`, `count_ops()`, `to_unitary()`, and an ASCII `draw()`.
- **72 unit tests**, including a check that QFT equals the DFT matrix and a comparison of every
  contraction against a brute-force dense reference.

## Install

```bash
git clone https://github.com/KayPraktor/qsim-lite.git
cd qsim-lite
pip install -e ".[dev]"
pytest
```

## Quick start

```python
import numpy as np
from qsim import Circuit, StatevectorSimulator

circuit = Circuit(3).h(0).cx(0, 1).cx(1, 2).rz(np.pi / 4, 2).h(2)
print(circuit.draw())

result = StatevectorSimulator(seed=7).run(circuit, shots=1024)
print(result.counts)                       # {'000': 265, '001': 252, '110': 250, '111': 257}
print(result.state.expectation("ZZI"))     # 1.0
```

Noisy simulation:

```python
from qsim import DensityMatrixSimulator, NoiseModel, noise, algorithms

nm = NoiseModel(
    single_qubit=noise.thermal_relaxation(t1=50e-6, t2=70e-6, gate_time=50e-9),
    two_qubit=[noise.depolarizing(0.01)],
    readout_error=0.02,
)
result = DensityMatrixSimulator(nm, seed=1).run(algorithms.ghz(4), shots=4000)
print(result.counts, result.state.purity())
```

## Results

### Grover search
With 5 qubits and one marked item, the optimal 4 iterations find the target with probability 0.999.
Adding more iterations overshoots, and the success probability oscillates
(`python examples/grover_demo.py`).

![Grover](docs/grover.png)

### Noise
Left: GHZ-state fidelity drops faster as the number of qubits grows, because every extra CNOT adds error.
Right: the same 4-qubit GHZ circuit with T1/T2 values typical of superconducting qubits
(`python examples/noise_demo.py`).

![Noise](docs/noise.png)

### Performance
Tensor contraction compared with the naive approach of expanding each gate to a full matrix with
Kronecker products. At 10 qubits the contraction is about **600× faster**, and the dense method runs out
of practical memory soon after (`python benchmarks/bench_contraction.py`).

![Benchmark](docs/benchmark.png)

## How it works

An `n`-qubit state is stored as a NumPy array of shape `(2, 2, ..., 2)`, where axis `i` is qubit `i`.
A `k`-qubit gate is reshaped to `(2,)*2k` and contracted into the state over its `k` axes:

```python
out = np.tensordot(gate, state, axes=(gate_input_axes, target_qubits))
out = np.moveaxis(out, range(k), target_qubits)
```

This costs `O(2ⁿ · 2ᵏ)` instead of `O(4ⁿ)`. The density-matrix backend stores ρ as a `(2,)*2n` tensor and
applies `U ρ U†` as two contractions, one on the ket axes with `U` and one on the bra axes with `U*`.
Noise channels are applied in Kraus form, `ρ → Σ Kᵢ ρ Kᵢ†`.

**Bit ordering:** qubit 0 is the left-most (most significant) bit, so `Circuit(3).x(0)` gives `"100"`.
Note that this is the opposite of Qiskit's convention.

## Project structure

```
src/qsim/
  _tensor.py      tensor-contraction kernels (unitary, diagonal, Kraus)
  gates.py        gate matrices
  circuit.py      Circuit / Operation builder, inverse, depth, to_unitary
  statevector.py  pure states, sampling, measurement, expectation values
  density.py      mixed states, purity, fidelity
  noise.py        noise channels + NoiseModel
  simulator.py    StatevectorSimulator, DensityMatrixSimulator, Result
  algorithms.py   Bell, GHZ, QFT, Grover, Bernstein–Vazirani, Deutsch–Jozsa
  draw.py         ASCII circuit diagrams
tests/            pytest suite (72 tests)
examples/         quick start, Grover demo, noise demo
benchmarks/       contraction vs dense benchmark
```

## Limitations and roadmap

- [ ] Variational algorithms (VQE / QAOA) with parameter-shift gradients
- [ ] OpenQASM 2 import/export
- [ ] Gate fusion (merge consecutive 1-qubit gates) for more speed
- [ ] Monte-Carlo trajectory noise to go beyond about 12 qubits with noise

## License

MIT
