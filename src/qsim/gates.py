"""Standard quantum gate matrices.

All matrices use the big-endian convention: for a gate acting on qubits
``(a, b)``, the basis order is ``|q_a q_b> = |00>, |01>, |10>, |11>``.
"""

from __future__ import annotations

import numpy as np

_SQRT2_INV = 1 / np.sqrt(2)

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = _SQRT2_INV * np.array([[1, 1], [1, -1]], dtype=complex)
S = np.diag([1, 1j]).astype(complex)
SDG = S.conj().T
T = np.diag([1, np.exp(1j * np.pi / 4)]).astype(complex)
TDG = T.conj().T
SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)

SWAP = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
    dtype=complex,
)

PAULIS = {"I": I, "X": X, "Y": Y, "Z": Z}


def rx(theta: float) -> np.ndarray:
    """Rotation about the X axis: ``exp(-i theta X / 2)``."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def ry(theta: float) -> np.ndarray:
    """Rotation about the Y axis: ``exp(-i theta Y / 2)``."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(theta: float) -> np.ndarray:
    """Rotation about the Z axis: ``exp(-i theta Z / 2)``."""
    return np.diag([np.exp(-1j * theta / 2), np.exp(1j * theta / 2)]).astype(complex)


def phase(lam: float) -> np.ndarray:
    """Phase gate ``diag(1, e^{i lam})``."""
    return np.diag([1, np.exp(1j * lam)]).astype(complex)


def u3(theta: float, phi: float, lam: float) -> np.ndarray:
    """General single-qubit rotation (OpenQASM ``U`` gate)."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array(
        [
            [c, -np.exp(1j * lam) * s],
            [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c],
        ],
        dtype=complex,
    )


def controlled(u: np.ndarray, num_controls: int = 1) -> np.ndarray:
    """Return the matrix of ``u`` controlled on ``num_controls`` qubits (all |1>).

    Control qubits come first in the basis order, followed by ``u``'s targets.
    """
    dim = u.shape[0]
    size = (2**num_controls) * dim
    m = np.eye(size, dtype=complex)
    m[-dim:, -dim:] = u
    return m


CNOT = controlled(X)
CZ = controlled(Z)
TOFFOLI = controlled(X, 2)


def is_unitary(matrix: np.ndarray, atol: float = 1e-10) -> bool:
    """Check ``U^dagger U == I`` within tolerance."""
    m = np.asarray(matrix)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        return False
    return bool(np.allclose(m.conj().T @ m, np.eye(m.shape[0]), atol=atol))
