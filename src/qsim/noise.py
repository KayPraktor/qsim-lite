"""Common single-qubit noise channels and a simple noise model."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import gates


def _check_prob(p: float, name: str) -> None:
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {p}")


def depolarizing(p: float) -> list[np.ndarray]:
    """Depolarizing channel: with probability ``p`` replace the qubit by ``I/2``."""
    _check_prob(p, "p")
    return [
        np.sqrt(1 - 3 * p / 4) * gates.I,
        np.sqrt(p / 4) * gates.X,
        np.sqrt(p / 4) * gates.Y,
        np.sqrt(p / 4) * gates.Z,
    ]


def bit_flip(p: float) -> list[np.ndarray]:
    _check_prob(p, "p")
    return [np.sqrt(1 - p) * gates.I, np.sqrt(p) * gates.X]


def phase_flip(p: float) -> list[np.ndarray]:
    _check_prob(p, "p")
    return [np.sqrt(1 - p) * gates.I, np.sqrt(p) * gates.Z]


def amplitude_damping(gamma: float) -> list[np.ndarray]:
    """Energy relaxation (T1): ``|1>`` decays to ``|0>`` with probability ``gamma``."""
    _check_prob(gamma, "gamma")
    k0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    k1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    return [k0, k1]


def phase_damping(lam: float) -> list[np.ndarray]:
    """Pure dephasing (T2): off-diagonal terms shrink by ``sqrt(1 - lam)``."""
    _check_prob(lam, "lam")
    k0 = np.array([[1, 0], [0, np.sqrt(1 - lam)]], dtype=complex)
    k1 = np.array([[0, 0], [0, np.sqrt(lam)]], dtype=complex)
    return [k0, k1]


def thermal_relaxation(t1: float, t2: float, gate_time: float) -> list[list[np.ndarray]]:
    """Return the channels (amplitude damping then dephasing) for a gate of ``gate_time``.

    Requires ``t2 <= 2 * t1`` (physical constraint). Returned as a list of channels
    to be applied in sequence.
    """
    if t2 > 2 * t1:
        raise ValueError("T2 cannot exceed 2*T1")
    gamma = 1 - np.exp(-gate_time / t1)
    # Pure dephasing rate: 1/T_phi = 1/T2 - 1/(2 T1)
    inv_tphi = max(1 / t2 - 1 / (2 * t1), 0.0)
    lam = 1 - np.exp(-2 * gate_time * inv_tphi)
    return [amplitude_damping(gamma), phase_damping(lam)]


def is_trace_preserving(kraus_ops: list[np.ndarray], atol: float = 1e-10) -> bool:
    total = sum(k.conj().T @ k for k in kraus_ops)
    return bool(np.allclose(total, np.eye(total.shape[0]), atol=atol))


@dataclass
class NoiseModel:
    """Gate-level noise applied by :class:`qsim.DensityMatrixSimulator`.

    * ``single_qubit``: channels applied to the target after every 1-qubit gate.
    * ``two_qubit``: channels applied to *each* involved qubit after every
      multi-qubit gate (a common, simple approximation of correlated 2q noise).
    * ``readout_error``: probability that a measured bit is flipped.
    """

    single_qubit: list[list[np.ndarray]] = field(default_factory=list)
    two_qubit: list[list[np.ndarray]] = field(default_factory=list)
    readout_error: float = 0.0

    def __post_init__(self) -> None:
        _check_prob(self.readout_error, "readout_error")
        for ch in self.single_qubit + self.two_qubit:
            if not is_trace_preserving(ch):
                raise ValueError("all channels must be trace preserving")

    @classmethod
    def depolarizing(cls, p1: float, p2: float | None = None, readout: float = 0.0) -> NoiseModel:
        """Convenience constructor: depolarizing noise with rates ``p1`` and ``p2``."""
        p2 = p1 * 10 if p2 is None else p2  # 2q gates are typically ~10x noisier
        return cls(
            single_qubit=[depolarizing(p1)] if p1 > 0 else [],
            two_qubit=[depolarizing(min(p2, 1.0))] if p2 > 0 else [],
            readout_error=readout,
        )
