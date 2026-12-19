"""Mixed-state (density matrix) representation, used for noisy simulation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ._tensor import apply_diagonal, apply_kraus, apply_matrix
from .statevector import StateVector


class DensityMatrix:
    """An ``n``-qubit density matrix stored as a ``(2,) * 2n`` tensor.

    Axes ``0..n-1`` index the ket (rows), axes ``n..2n-1`` the bra (columns).
    Memory grows as ``4**n``, so this backend is meant for roughly <= 12 qubits.
    """

    def __init__(self, num_qubits: int, data: np.ndarray | None = None) -> None:
        self.num_qubits = num_qubits
        dim = 2**num_qubits
        if data is None:
            rho = np.zeros((dim, dim), dtype=complex)
            rho[0, 0] = 1.0
        else:
            rho = np.asarray(data, dtype=complex).reshape(dim, dim)
            if not np.isclose(np.trace(rho).real, 1.0, atol=1e-8):
                raise ValueError("density matrix must have unit trace")
        self._tensor = rho.reshape((2,) * (2 * num_qubits)).copy()

    @classmethod
    def from_statevector(cls, sv: StateVector) -> DensityMatrix:
        psi = sv.data
        return cls(sv.num_qubits, np.outer(psi, psi.conj()))

    @property
    def matrix(self) -> np.ndarray:
        dim = 2**self.num_qubits
        return self._tensor.reshape(dim, dim).copy()

    def copy(self) -> DensityMatrix:
        new = DensityMatrix.__new__(DensityMatrix)
        new.num_qubits = self.num_qubits
        new._tensor = self._tensor.copy()
        return new

    # ------------------------------------------------------------------ evolution
    def _cols(self, qubits: Sequence[int]) -> list[int]:
        return [self.num_qubits + q for q in qubits]

    def apply_unitary(self, matrix: np.ndarray, qubits: Sequence[int]) -> DensityMatrix:
        """``rho -> U rho U^dagger``."""
        t = apply_matrix(self._tensor, matrix, qubits)
        self._tensor = apply_matrix(t, matrix.conj(), self._cols(qubits))
        return self

    def apply_diagonal(self, diagonal: np.ndarray, qubits: Sequence[int]) -> DensityMatrix:
        d = np.asarray(diagonal)
        t = apply_diagonal(self._tensor, d, qubits)
        self._tensor = apply_diagonal(t, d.conj(), self._cols(qubits))
        return self

    def apply_channel(self, kraus_ops: Sequence[np.ndarray], qubits: Sequence[int]) -> DensityMatrix:
        """Apply a CPTP map given by its Kraus operators."""
        self._tensor = apply_kraus(self._tensor, kraus_ops, qubits, self.num_qubits)
        return self

    # ------------------------------------------------------------------ readout
    def probabilities(self, qubits: Sequence[int] | None = None) -> np.ndarray:
        diag = np.real(np.diagonal(self.matrix)).clip(min=0)
        if qubits is None:
            return diag
        return StateVector._marginal(diag, self.num_qubits, list(qubits))

    def trace(self) -> float:
        return float(np.real(np.trace(self.matrix)))

    def purity(self) -> float:
        """``Tr(rho^2)``: 1 for a pure state, ``1/2**n`` for the maximally mixed state."""
        m = self.matrix
        return float(np.real(np.trace(m @ m)))

    def fidelity_with_pure(self, sv: StateVector) -> float:
        """``<psi| rho |psi>``, the fidelity between this state and a pure target."""
        psi = sv.data
        return float(np.real(psi.conj() @ self.matrix @ psi))

    def __repr__(self) -> str:
        return f"DensityMatrix({self.num_qubits} qubits, purity={self.purity():.4f})"
