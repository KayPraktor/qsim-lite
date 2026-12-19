"""Benchmark: tensor contraction vs. building the full 2^n x 2^n operator for every gate.

The "dense" baseline is what a first naive simulator usually does: expand each gate
with Kronecker products to a full matrix and multiply. qsim instead contracts the
small gate matrix into the state tensor. Saves docs/benchmark.png.
"""

from __future__ import annotations

import time
from functools import reduce
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from qsim import Circuit, StatevectorSimulator, gates  # noqa: E402

LAYERS = 4
OUT = Path(__file__).resolve().parents[1] / "docs" / "benchmark.png"


def layered_circuit(n: int, layers: int, seed: int = 0) -> Circuit:
    """Hardware-efficient-style circuit: RY on every qubit then a CNOT ladder."""
    rng = np.random.default_rng(seed)
    c = Circuit(n)
    for _ in range(layers):
        for q in range(n):
            c.ry(rng.uniform(0, np.pi), q)
        for q in range(n - 1):
            c.cx(q, q + 1)
    return c


def dense_run(circuit: Circuit) -> np.ndarray:
    """Naive baseline: kron every gate up to 2^n x 2^n (only adjacent 2q gates supported)."""
    n = circuit.num_qubits
    psi = np.zeros(2**n, dtype=complex)
    psi[0] = 1
    for op in circuit.ops:
        lo = min(op.qubits)
        m = np.diag(op.matrix) if op.kind == "diagonal" else op.matrix
        k = len(op.qubits)
        factors = [gates.I] * lo + [m] + [gates.I] * (n - lo - k)
        psi = reduce(np.kron, factors) @ psi
    return psi


def timeit(fn, repeat: int = 3) -> float:
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def main() -> None:
    sim = StatevectorSimulator()
    tensor_n = list(range(2, 23, 2))
    dense_n = list(range(2, 12))
    tensor_t, dense_t = [], []

    for n in tensor_n:
        c = layered_circuit(n, LAYERS)
        t = timeit(lambda c=c: sim.run(c), repeat=3 if n < 20 else 1)
        tensor_t.append(t)
        print(f"tensor  n={n:2d}  gates={len(c):4d}  {t * 1e3:9.2f} ms")

    for n in dense_n:
        c = layered_circuit(n, LAYERS)
        assert np.allclose(dense_run(c), sim.run(c).state.data)  # same physics
        t = timeit(lambda c=c: dense_run(c), repeat=2)
        dense_t.append(t)
        print(f"dense   n={n:2d}  gates={len(c):4d}  {t * 1e3:9.2f} ms")

    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.semilogy(tensor_n, np.array(tensor_t) * 1e3, "o-", label="qsim (tensor contraction)", color="#2e4057")
    ax.semilogy(dense_n, np.array(dense_t) * 1e3, "s-", label="dense Kronecker baseline", color="#d1495b")
    ax.set_xlabel("number of qubits")
    ax.set_ylabel(f"runtime (ms), {LAYERS} layers RY + CNOT ladder")
    ax.set_title("State-vector simulation runtime")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=140)
    speedup = dense_t[dense_n.index(10)] / tensor_t[tensor_n.index(10)]
    print(f"Saved {OUT}; speed-up at n=10: ~{speedup:.0f}x")


if __name__ == "__main__":
    main()
