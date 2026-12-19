"""Textbook quantum algorithms built on :class:`qsim.Circuit`."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from .circuit import Circuit


def bell() -> Circuit:
    """``(|00> + |11>) / sqrt(2)``."""
    return Circuit(2, "bell").h(0).cx(0, 1)


def ghz(n: int) -> Circuit:
    """``(|0...0> + |1...1>) / sqrt(2)`` on ``n`` qubits."""
    c = Circuit(n, f"ghz_{n}").h(0)
    for i in range(n - 1):
        c.cx(i, i + 1)
    return c


def qft(n: int, do_swaps: bool = True) -> Circuit:
    """Quantum Fourier transform: ``|x> -> 1/sqrt(N) sum_k exp(2 pi i x k / N) |k>``."""
    c = Circuit(n, f"qft_{n}")
    for j in range(n):
        c.h(j)
        for k in range(j + 1, n):
            c.cp(math.pi / 2 ** (k - j), k, j)
    if do_swaps:
        for i in range(n // 2):
            c.swap(i, n - 1 - i)
    return c


def inverse_qft(n: int, do_swaps: bool = True) -> Circuit:
    inv = qft(n, do_swaps).inverse()
    inv.name = f"iqft_{n}"
    return inv


# ---------------------------------------------------------------------------- Grover
def _indices(marked: Iterable[str | int] | str | int, n: int) -> list[int]:
    if isinstance(marked, (str, int)):
        marked = [marked]
    out = []
    for m in marked:
        idx = int(m, 2) if isinstance(m, str) else int(m)
        if not 0 <= idx < 2**n:
            raise ValueError(f"marked item {m!r} out of range for {n} qubits")
        out.append(idx)
    if not out:
        raise ValueError("at least one marked item is required")
    return sorted(set(out))


def phase_oracle(n: int, marked: Iterable[str | int] | str | int) -> Circuit:
    """Diagonal oracle that flips the sign of every marked basis state."""
    diag = np.ones(2**n, dtype=complex)
    diag[_indices(marked, n)] = -1
    return Circuit(n, "oracle").diagonal(diag, range(n), label="Oracle")


def diffuser(n: int) -> Circuit:
    """Grover diffusion operator ``2|s><s| - I`` built from H, X and a multi-controlled Z."""
    c = Circuit(n, "diffuser")
    for q in range(n):
        c.h(q).x(q)
    c.mcz(range(n))
    for q in range(n):
        c.x(q).h(q)
    return c


def optimal_grover_iterations(n: int, num_marked: int = 1) -> int:
    """``floor(pi/4 * sqrt(N/M))``, the iteration count that maximises success probability."""
    return max(1, math.floor(math.pi / 4 * math.sqrt(2**n / num_marked)))


def grover(n: int, marked: Iterable[str | int] | str | int, iterations: int | None = None) -> Circuit:
    """Grover search for ``marked`` items among ``2**n`` candidates."""
    if n < 2:
        raise ValueError("Grover search needs at least 2 qubits")
    idx = _indices(marked, n)
    k = optimal_grover_iterations(n, len(idx)) if iterations is None else iterations
    c = Circuit(n, f"grover_{n}")
    for q in range(n):
        c.h(q)
    oracle, diff = phase_oracle(n, idx), diffuser(n)
    for _ in range(k):
        c.compose(oracle).compose(diff)
    return c


# ---------------------------------------------------------------------------- oracle problems
def bernstein_vazirani(secret: str) -> Circuit:
    """Recover a hidden bitstring ``s`` from ``f(x) = s·x mod 2`` with one query.

    Uses ``len(secret) + 1`` qubits; measure qubits ``0..n-1`` to read ``s``.
    """
    if not secret or set(secret) - {"0", "1"}:
        raise ValueError("secret must be a non-empty bitstring")
    n = len(secret)
    anc = n
    c = Circuit(n + 1, "bernstein_vazirani").x(anc)
    for q in range(n + 1):
        c.h(q)
    for i, bit in enumerate(secret):
        if bit == "1":
            c.cx(i, anc)
    for q in range(n):
        c.h(q)
    return c


def deutsch_jozsa(n: int, kind: str = "balanced", seed: int | None = None) -> Circuit:
    """Decide whether a hidden ``f: {0,1}^n -> {0,1}`` is constant or balanced in one query.

    Measuring qubits ``0..n-1`` gives all zeros iff ``f`` is constant.
    """
    if kind not in {"balanced", "constant"}:
        raise ValueError("kind must be 'balanced' or 'constant'")
    rng = np.random.default_rng(seed)
    anc = n
    c = Circuit(n + 1, f"deutsch_jozsa_{kind}").x(anc)
    for q in range(n + 1):
        c.h(q)
    if kind == "constant":
        if rng.random() < 0.5:  # f(x) = 1 for all x
            c.x(anc)
    else:  # f(x) = s·x XOR b with s != 0 is always balanced
        s = rng.integers(0, 2, size=n)
        if not s.any():
            s[rng.integers(n)] = 1
        for i in np.flatnonzero(s):
            c.cx(int(i), anc)
        if rng.random() < 0.5:
            c.x(anc)
    for q in range(n):
        c.h(q)
    return c
