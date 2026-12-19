"""Quantum circuit builder."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from . import gates as g
from ._tensor import apply_diagonal, apply_matrix


@dataclass(frozen=True, eq=False)
class Operation:
    """One gate in a circuit.

    ``kind`` is ``"unitary"`` (full ``2**k x 2**k`` matrix) or ``"diagonal"``
    (a length-``2**k`` vector, simulated without any amplitude mixing).
    The first ``num_controls`` entries of ``qubits`` are control qubits; this is
    only used for drawing.
    """

    name: str
    qubits: tuple[int, ...]
    matrix: np.ndarray
    kind: str = "unitary"
    num_controls: int = 0
    params: tuple[float, ...] = ()
    label: str = ""

    @property
    def targets(self) -> tuple[int, ...]:
        return self.qubits[self.num_controls :]

    @property
    def controls(self) -> tuple[int, ...]:
        return self.qubits[: self.num_controls]

    def inverse(self) -> Operation:
        m = self.matrix.conj() if self.kind == "diagonal" else self.matrix.conj().T
        params = tuple(-p for p in self.params)
        if np.allclose(m, self.matrix):  # self-inverse gate (H, X, CX, CZ, SWAP, ...)
            label = self.label
        elif len(self.params) == 1 and "(" in self.label:  # rotation: negate the angle
            label = f"{self.label.split('(')[0]}({_fmt(params[0])})"
        elif self.label.endswith("†"):
            label = self.label[:-1]
        else:
            label = self.label + "†"
        return replace(self, matrix=m, label=label, params=params)


def _fmt(x: float) -> str:
    """Format an angle, using multiples of pi where it is exact enough."""
    for denom in (1, 2, 3, 4, 6, 8, 16, 32, 64):
        num = x * denom / np.pi
        if abs(num - round(num)) < 1e-9 and round(num) != 0:
            n = int(round(num))
            sign = "-" if n < 0 else ""
            n = abs(n)
            top = "π" if n == 1 else f"{n}π"
            return f"{sign}{top}" if denom == 1 else f"{sign}{top}/{denom}"
    return f"{x:.3g}"


class Circuit:
    """A sequence of gates on ``num_qubits`` qubits. Builder methods return ``self``.

    >>> c = Circuit(2).h(0).cx(0, 1)
    >>> c.count_ops()
    {'h': 1, 'cx': 1}
    """

    def __init__(self, num_qubits: int, name: str = "circuit") -> None:
        if num_qubits < 1:
            raise ValueError("num_qubits must be >= 1")
        self.num_qubits = num_qubits
        self.name = name
        self.ops: list[Operation] = []

    # ------------------------------------------------------------------ internals
    def _validate(self, qubits: Sequence[int]) -> tuple[int, ...]:
        qs = tuple(int(q) for q in qubits)
        if len(set(qs)) != len(qs):
            raise ValueError(f"duplicate qubits in {qs}")
        for q in qs:
            if not 0 <= q < self.num_qubits:
                raise IndexError(f"qubit {q} out of range for {self.num_qubits} qubits")
        return qs

    def _add(
        self,
        name: str,
        qubits: Sequence[int],
        matrix: np.ndarray,
        *,
        kind: str = "unitary",
        num_controls: int = 0,
        params: tuple[float, ...] = (),
        label: str | None = None,
    ) -> Circuit:
        qs = self._validate(qubits)
        expected = 2 ** len(qs)
        m = np.asarray(matrix, dtype=complex)
        if kind == "unitary" and m.shape != (expected, expected):
            raise ValueError(f"{name}: matrix shape {m.shape} != {(expected, expected)}")
        if kind == "diagonal" and m.shape != (expected,):
            raise ValueError(f"{name}: diagonal length {m.shape} != ({expected},)")
        if label is None:
            label = name.upper()
            if params:
                label += "(" + ",".join(_fmt(p) for p in params) + ")"
        self.ops.append(Operation(name, qs, m, kind, num_controls, params, label))
        return self

    # ------------------------------------------------------------------ 1-qubit gates
    def h(self, q: int) -> Circuit:
        return self._add("h", (q,), g.H)

    def x(self, q: int) -> Circuit:
        return self._add("x", (q,), g.X)

    def y(self, q: int) -> Circuit:
        return self._add("y", (q,), g.Y)

    def z(self, q: int) -> Circuit:
        return self._add("z", (q,), np.diag(g.Z), kind="diagonal")

    def s(self, q: int) -> Circuit:
        return self._add("s", (q,), np.diag(g.S), kind="diagonal")

    def sdg(self, q: int) -> Circuit:
        return self._add("sdg", (q,), np.diag(g.SDG), kind="diagonal", label="S†")

    def t(self, q: int) -> Circuit:
        return self._add("t", (q,), np.diag(g.T), kind="diagonal")

    def tdg(self, q: int) -> Circuit:
        return self._add("tdg", (q,), np.diag(g.TDG), kind="diagonal", label="T†")

    def sx(self, q: int) -> Circuit:
        return self._add("sx", (q,), g.SX, label="√X")

    def rx(self, theta: float, q: int) -> Circuit:
        return self._add("rx", (q,), g.rx(theta), params=(theta,))

    def ry(self, theta: float, q: int) -> Circuit:
        return self._add("ry", (q,), g.ry(theta), params=(theta,))

    def rz(self, theta: float, q: int) -> Circuit:
        return self._add("rz", (q,), np.diag(g.rz(theta)), kind="diagonal", params=(theta,))

    def p(self, lam: float, q: int) -> Circuit:
        return self._add("p", (q,), np.diag(g.phase(lam)), kind="diagonal", params=(lam,))

    def u(self, theta: float, phi: float, lam: float, q: int) -> Circuit:
        return self._add("u", (q,), g.u3(theta, phi, lam), params=(theta, phi, lam))

    # ------------------------------------------------------------------ multi-qubit gates
    def cx(self, control: int, target: int) -> Circuit:
        return self._add("cx", (control, target), g.CNOT, num_controls=1, label="X")

    def cy(self, control: int, target: int) -> Circuit:
        return self._add("cy", (control, target), g.controlled(g.Y), num_controls=1, label="Y")

    def cz(self, control: int, target: int) -> Circuit:
        return self._add("cz", (control, target), np.array([1, 1, 1, -1]), kind="diagonal", num_controls=1, label="Z")

    def cp(self, lam: float, control: int, target: int) -> Circuit:
        d = np.array([1, 1, 1, np.exp(1j * lam)])
        return self._add(
            "cp", (control, target), d, kind="diagonal", num_controls=1, params=(lam,), label=f"P({_fmt(lam)})"
        )

    def crz(self, theta: float, control: int, target: int) -> Circuit:
        d = np.concatenate([[1, 1], np.diag(g.rz(theta))])
        return self._add(
            "crz", (control, target), d, kind="diagonal", num_controls=1, params=(theta,), label=f"RZ({_fmt(theta)})"
        )

    def swap(self, a: int, b: int) -> Circuit:
        return self._add("swap", (a, b), g.SWAP, label="×")

    def ccx(self, c1: int, c2: int, target: int) -> Circuit:
        return self._add("ccx", (c1, c2, target), g.TOFFOLI, num_controls=2, label="X")

    def mcx(self, controls: Sequence[int], target: int) -> Circuit:
        """Multi-controlled X (generalised Toffoli)."""
        controls = list(controls)
        if not controls:
            return self.x(target)
        m = g.controlled(g.X, len(controls))
        return self._add("mcx", (*controls, target), m, num_controls=len(controls), label="X")

    def mcz(self, qubits: Sequence[int]) -> Circuit:
        """Multi-controlled Z: flips the phase of ``|11...1>`` on ``qubits``."""
        qubits = list(qubits)
        d = np.ones(2 ** len(qubits), dtype=complex)
        d[-1] = -1
        return self._add("mcz", qubits, d, kind="diagonal", num_controls=len(qubits) - 1, label="Z")

    def unitary(self, matrix: np.ndarray, qubits: Sequence[int], label: str = "U") -> Circuit:
        """Append an arbitrary unitary on ``qubits``."""
        if not g.is_unitary(matrix):
            raise ValueError("matrix is not unitary")
        return self._add("unitary", qubits, matrix, label=label)

    def diagonal(self, diag: Sequence[complex], qubits: Sequence[int], label: str = "D") -> Circuit:
        """Append a diagonal unitary (e.g. a phase oracle) on ``qubits``."""
        d = np.asarray(diag, dtype=complex)
        if not np.allclose(np.abs(d), 1.0):
            raise ValueError("diagonal entries must have modulus 1")
        return self._add("diagonal", qubits, d, kind="diagonal", label=label)

    # ------------------------------------------------------------------ composition
    def append(self, op: Operation) -> Circuit:
        self._validate(op.qubits)
        self.ops.append(op)
        return self

    def compose(self, other: Circuit, qubits: Sequence[int] | None = None) -> Circuit:
        """Append ``other``, mapping its qubit ``i`` onto ``qubits[i]``."""
        mapping = list(range(other.num_qubits)) if qubits is None else list(qubits)
        if len(mapping) != other.num_qubits:
            raise ValueError("qubit mapping length must equal other.num_qubits")
        for op in other.ops:
            self.append(replace(op, qubits=tuple(mapping[q] for q in op.qubits)))
        return self

    def inverse(self) -> Circuit:
        inv = Circuit(self.num_qubits, name=f"{self.name}_inv")
        inv.ops = [op.inverse() for op in reversed(self.ops)]
        return inv

    def copy(self) -> Circuit:
        c = Circuit(self.num_qubits, self.name)
        c.ops = list(self.ops)
        return c

    # ------------------------------------------------------------------ analysis
    def __len__(self) -> int:
        return len(self.ops)

    def __iter__(self) -> Iterable[Operation]:
        return iter(self.ops)

    def count_ops(self) -> dict[str, int]:
        return dict(Counter(op.name for op in self.ops))

    def depth(self) -> int:
        """Number of layers when gates on disjoint qubits run in parallel."""
        level = [0] * self.num_qubits
        for op in self.ops:
            d = max(level[q] for q in op.qubits) + 1
            for q in op.qubits:
                level[q] = d
        return max(level, default=0)

    def to_unitary(self) -> np.ndarray:
        """Full ``2**n x 2**n`` matrix of the circuit (limited to 12 qubits)."""
        n = self.num_qubits
        if n > 12:
            raise ValueError("to_unitary is limited to 12 qubits")
        dim = 2**n
        # Evolve all basis states at once: a trailing batch axis holds the columns.
        t = np.eye(dim, dtype=complex).reshape((2,) * n + (dim,))
        for op in self.ops:
            if op.kind == "diagonal":
                t = apply_diagonal(t, op.matrix, op.qubits)
            else:
                t = apply_matrix(t, op.matrix, op.qubits)
        return t.reshape(dim, dim)

    def draw(self) -> str:
        from .draw import draw

        return draw(self)

    def __repr__(self) -> str:
        return f"Circuit(name={self.name!r}, qubits={self.num_qubits}, gates={len(self)}, depth={self.depth()})"
