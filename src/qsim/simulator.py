"""Simulator back-ends: ideal state-vector and noisy density-matrix."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .circuit import Circuit
from .density import DensityMatrix
from .noise import NoiseModel
from .statevector import StateVector, sample_from_probabilities


@dataclass
class Result:
    """Outcome of running a circuit."""

    state: StateVector | DensityMatrix
    counts: dict[str, int] = field(default_factory=dict)
    shots: int = 0
    measured_qubits: tuple[int, ...] = ()
    exact_probs: np.ndarray | None = field(default=None, repr=False)

    def probabilities(self, threshold: float = 1e-12) -> dict[str, float]:
        """Exact outcome distribution over the measured qubits (no sampling noise)."""
        probs = self.exact_probs if self.exact_probs is not None else []
        width = len(self.measured_qubits)
        return {format(i, f"0{width}b"): float(p) for i, p in enumerate(probs) if p > threshold}

    def most_frequent(self) -> str:
        if self.counts:
            return max(self.counts, key=self.counts.get)
        probs = self.probabilities()
        return max(probs, key=probs.get)


def _apply_op(state: StateVector | DensityMatrix, op) -> None:
    if op.kind == "diagonal":
        state.apply_diagonal(op.matrix, op.qubits)
    else:
        state.apply_unitary(op.matrix, op.qubits)


class StatevectorSimulator:
    """Exact, noiseless simulation. Practical up to ~24 qubits on a laptop."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    def run(
        self,
        circuit: Circuit,
        shots: int = 0,
        measure: Sequence[int] | None = None,
        initial_state: StateVector | None = None,
    ) -> Result:
        """Run ``circuit``; if ``shots > 0`` also sample measurements on ``measure``."""
        if initial_state is not None and initial_state.num_qubits != circuit.num_qubits:
            raise ValueError("initial_state has the wrong number of qubits")
        state = initial_state.copy() if initial_state else StateVector(circuit.num_qubits)
        for op in circuit.ops:
            _apply_op(state, op)
        qubits = tuple(range(circuit.num_qubits)) if measure is None else tuple(measure)
        probs = state.probabilities(qubits)
        counts = sample_from_probabilities(probs, shots, len(qubits), self.rng)
        return Result(state=state, counts=counts, shots=shots, measured_qubits=qubits, exact_probs=probs)


class DensityMatrixSimulator:
    """Mixed-state simulation with an optional :class:`NoiseModel` (≈ up to 12 qubits)."""

    def __init__(self, noise_model: NoiseModel | None = None, seed: int | None = None) -> None:
        self.noise_model = noise_model or NoiseModel()
        self.rng = np.random.default_rng(seed)

    def run(self, circuit: Circuit, shots: int = 0, measure: Sequence[int] | None = None) -> Result:
        if circuit.num_qubits > 12:
            raise ValueError("DensityMatrixSimulator is limited to 12 qubits")
        nm = self.noise_model
        state = DensityMatrix(circuit.num_qubits)
        for op in circuit.ops:
            _apply_op(state, op)
            channels = nm.single_qubit if len(op.qubits) == 1 else nm.two_qubit
            for channel in channels:
                for q in op.qubits:
                    state.apply_channel(channel, [q])

        qubits = tuple(range(circuit.num_qubits)) if measure is None else tuple(measure)
        probs = state.probabilities(qubits)
        if nm.readout_error > 0:
            probs = _apply_readout_error(probs, len(qubits), nm.readout_error)
        counts = sample_from_probabilities(probs, shots, len(qubits), self.rng)
        return Result(state=state, counts=counts, shots=shots, measured_qubits=qubits, exact_probs=probs)


def _apply_readout_error(probs: np.ndarray, width: int, p: float) -> np.ndarray:
    """Push the ideal distribution through an independent bit-flip confusion matrix."""
    confusion = np.array([[1 - p, p], [p, 1 - p]])
    t = probs.reshape((2,) * width)
    for q in range(width):
        t = np.moveaxis(np.tensordot(confusion, t, axes=([1], [q])), 0, q)
    return t.reshape(-1)
