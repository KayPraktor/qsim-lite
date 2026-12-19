"""Plain-text circuit diagrams."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .circuit import Circuit, Operation

WIRE = "─"


def _layers(circuit: Circuit) -> list[list[Operation]]:
    """Greedily pack gates into columns so non-overlapping gates share a column."""
    layers: list[list[Operation]] = []
    level = [0] * circuit.num_qubits
    for op in circuit.ops:
        lo, hi = min(op.qubits), max(op.qubits)
        col = max(level[q] for q in range(lo, hi + 1))
        while len(layers) <= col:
            layers.append([])
        layers[col].append(op)
        for q in range(lo, hi + 1):
            level[q] = col + 1
    return layers


def draw(circuit: Circuit) -> str:
    """Render ``circuit`` as a multi-line string, one wire per qubit."""
    n = circuit.num_qubits
    prefix_w = len(f"q{n - 1}: ")
    rows = [f"q{q}: ".ljust(prefix_w) for q in range(n)]

    for layer in _layers(circuit):
        cells = [WIRE] * n
        for op in layer:
            lo, hi = min(op.qubits), max(op.qubits)
            for q in range(lo + 1, hi):
                if q not in op.qubits:
                    cells[q] = "┼"
            if op.name == "swap":
                for q in op.qubits:
                    cells[q] = "×"
                continue
            for q in op.controls:
                cells[q] = "●"
            for q in op.targets:
                cells[q] = op.label
        width = max(len(c) for c in cells) + 4
        for q in range(n):
            c = cells[q]
            if len(c) == 1 and c in "●┼×─":
                rows[q] += c.center(width, WIRE)
            else:
                rows[q] += f"[{c}]".center(width, WIRE)
        rows = [r + WIRE for r in rows]
    return "\n".join(rows)
