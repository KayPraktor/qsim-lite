"""Pure-state representation of an n-qubit register."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from . import gates
from ._tensor import apply_diagonal, apply_matrix


class StateVector:
    """An ``n``-qubit pure state stored as a ``(2,) * n`` complex tensor.

    Qubit 0 is the most significant (left-most) bit of every bitstring, so
    ``StateVector.from_bitstring("10")`` puts qubit 0 in ``|1>``.
    """

    def __init__(self, num_qubits: int, data: np.ndarray | None = None) -> None:
        if num_qubits < 1:
            raise ValueError("num_qubits must be >= 1")
        self.num_qubits = num_qubits
        if data is None:
            tensor = np.zeros((2,) * num_qubits, dtype=complex)
            tensor[(0,) * num_qubits] = 1.0
        else:
            arr = np.asarray(data, dtype=complex)
            if arr.size != 2**num_qubits:
                raise ValueError(f"expected {2**num_qubits} amplitudes, got {arr.size}")
            norm = np.linalg.norm(arr)
            if not np.isclose(norm, 1.0, atol=1e-8):
                raise ValueError(f"state is not normalised (norm={norm:.6f})")
            tensor = arr.reshape((2,) * num_qubits).copy()
        self._tensor = tensor

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_bitstring(cls, bits: str) -> StateVector:
        """Computational basis state, e.g. ``"0110"``."""
        if not bits or set(bits) - {"0", "1"}:
            raise ValueError("bitstring must contain only '0' and '1'")
        sv = cls(len(bits))
        sv._tensor[...] = 0
        sv._tensor[tuple(int(b) for b in bits)] = 1.0
        return sv

    # ------------------------------------------------------------------ properties
    @property
    def data(self) -> np.ndarray:
        """Flat amplitude vector of length ``2**n`` (a copy)."""
        return self._tensor.reshape(-1).copy()

    @property
    def tensor(self) -> np.ndarray:
        return self._tensor

    def copy(self) -> StateVector:
        new = StateVector.__new__(StateVector)
        new.num_qubits = self.num_qubits
        new._tensor = self._tensor.copy()
        return new

    # ------------------------------------------------------------------ evolution
    def _check_qubits(self, qubits: Sequence[int]) -> None:
        if len(set(qubits)) != len(qubits):
            raise ValueError(f"duplicate qubits in {tuple(qubits)}")
        for q in qubits:
            if not 0 <= q < self.num_qubits:
                raise IndexError(f"qubit {q} out of range for {self.num_qubits} qubits")

    def apply_unitary(self, matrix: np.ndarray, qubits: Sequence[int]) -> StateVector:
        self._check_qubits(qubits)
        self._tensor = apply_matrix(self._tensor, matrix, qubits)
        return self

    def apply_diagonal(self, diagonal: np.ndarray, qubits: Sequence[int]) -> StateVector:
        self._check_qubits(qubits)
        self._tensor = apply_diagonal(self._tensor, diagonal, qubits)
        return self

    # ------------------------------------------------------------------ readout
    def probabilities(self, qubits: Sequence[int] | None = None) -> np.ndarray:
        """Outcome probabilities, optionally marginalised onto ``qubits`` (in that order)."""
        p = (np.abs(self._tensor) ** 2).reshape(-1)
        if qubits is None:
            return p
        qubits = list(qubits)
        self._check_qubits(qubits)
        return self._marginal(p, self.num_qubits, qubits)

    @staticmethod
    def _marginal(p_flat: np.ndarray, num_qubits: int, qubits: list[int]) -> np.ndarray:
        """Marginalise a flat probability vector onto ``qubits``, keeping their order."""
        p = p_flat.reshape((2,) * num_qubits)
        others = tuple(q for q in range(num_qubits) if q not in qubits)
        marg = p.sum(axis=others) if others else p
        kept_sorted = sorted(qubits)
        perm = [kept_sorted.index(q) for q in qubits]
        return np.transpose(marg, perm).reshape(-1)

    def sample_counts(
        self,
        shots: int,
        rng: np.random.Generator | None = None,
        qubits: Sequence[int] | None = None,
    ) -> dict[str, int]:
        """Sample measurement outcomes and return ``{bitstring: count}``."""
        rng = rng or np.random.default_rng()
        probs = self.probabilities(qubits)
        width = self.num_qubits if qubits is None else len(qubits)
        return sample_from_probabilities(probs, shots, width, rng)

    def measure(self, qubit: int, rng: np.random.Generator | None = None) -> int:
        """Projectively measure one qubit, collapsing the state. Returns 0 or 1."""
        rng = rng or np.random.default_rng()
        p1 = float(self.probabilities([qubit])[1])
        outcome = int(rng.random() < p1)
        idx: list[slice | int] = [slice(None)] * self.num_qubits
        idx[qubit] = 1 - outcome
        self._tensor[tuple(idx)] = 0
        self._tensor /= np.linalg.norm(self._tensor)
        return outcome

    def expectation(self, pauli: str) -> float:
        """Expectation value of a Pauli string such as ``"ZZI"`` or ``"XIY"``."""
        pauli = pauli.upper()
        if len(pauli) != self.num_qubits or set(pauli) - set(gates.PAULIS):
            raise ValueError(f"invalid Pauli string {pauli!r} for {self.num_qubits} qubits")
        t = self._tensor
        for q, p in enumerate(pauli):
            if p != "I":
                t = apply_matrix(t, gates.PAULIS[p], [q])
        return float(np.real(np.vdot(self._tensor, t)))

    def inner(self, other: StateVector) -> complex:
        return complex(np.vdot(self._tensor, other._tensor))

    def fidelity(self, other: StateVector) -> float:
        return abs(self.inner(other)) ** 2

    # ------------------------------------------------------------------ display
    def to_ket(self, decimals: int = 3, max_terms: int = 8) -> str:
        amps = self.data
        terms = []
        for idx in np.flatnonzero(np.abs(amps) > 10 ** (-decimals)):
            a = amps[idx]
            bits = format(idx, f"0{self.num_qubits}b")
            if abs(a.imag) < 10 ** (-decimals):
                coeff = f"{a.real:+.{decimals}f}"
            else:
                coeff = f"({a.real:+.{decimals}f}{a.imag:+.{decimals}f}j)"
            terms.append(f"{coeff}|{bits}>")
        if len(terms) > max_terms:
            terms = terms[:max_terms] + [f"... ({len(terms) - max_terms} more)"]
        return " ".join(terms) if terms else "0"

    def __repr__(self) -> str:
        return f"StateVector({self.num_qubits} qubits: {self.to_ket()})"


def sample_from_probabilities(probs: np.ndarray, shots: int, width: int, rng: np.random.Generator) -> dict[str, int]:
    """Draw ``shots`` samples from a probability vector and count bitstrings."""
    if shots < 0:
        raise ValueError("shots must be non-negative")
    if shots == 0:
        return {}
    p = np.clip(np.real(probs), 0, None)
    p = p / p.sum()
    outcomes = rng.choice(p.size, size=shots, p=p)
    values, counts = np.unique(outcomes, return_counts=True)
    return {format(int(v), f"0{width}b"): int(c) for v, c in zip(values, counts, strict=False)}
