"""Low-level tensor helpers shared by the state-vector and density-matrix backends.

A register of ``n`` qubits is stored as a NumPy array of shape ``(2,) * n`` (plus
optional trailing batch axes). Axis ``i`` is qubit ``i``. Applying a ``k``-qubit
gate is then a tensor contraction over ``k`` axes, which costs ``O(2**n * 2**k)``
instead of the ``O(4**n)`` needed to build and multiply a full ``2**n x 2**n``
matrix.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def apply_matrix(tensor: np.ndarray, matrix: np.ndarray, axes: Sequence[int]) -> np.ndarray:
    """Contract a ``2**k x 2**k`` matrix into ``tensor`` along ``axes``.

    The matrix is interpreted in the big-endian basis of ``axes``: ``axes[0]`` is
    the most significant bit of the matrix row/column index.
    """
    k = len(axes)
    gate = matrix.reshape((2,) * (2 * k))
    # Contract the gate's input indices with the selected tensor axes.
    out = np.tensordot(gate, tensor, axes=(list(range(k, 2 * k)), list(axes)))
    # tensordot puts the gate's output indices first; move them back in place.
    return np.moveaxis(out, list(range(k)), list(axes))


def apply_diagonal(tensor: np.ndarray, diagonal: np.ndarray, axes: Sequence[int]) -> np.ndarray:
    """Multiply ``tensor`` by a diagonal operator acting on ``axes``.

    Diagonal gates (Z, S, T, RZ, CZ, CP, phase oracles, ...) never mix amplitudes,
    so they reduce to an element-wise broadcast multiply: ``O(2**n)``.
    """
    k = len(axes)
    d = np.asarray(diagonal).reshape((2,) * k)
    order = np.argsort(axes)
    d = np.transpose(d, order)  # axis j of d now matches sorted(axes)[j]
    shape = [1] * tensor.ndim
    for ax in sorted(axes):
        shape[ax] = 2
    return tensor * d.reshape(shape)


def apply_kraus(
    tensor: np.ndarray, kraus_ops: Sequence[np.ndarray], axes: Sequence[int], num_qubits: int
) -> np.ndarray:
    """Apply a quantum channel ``rho -> sum_k K rho K^dagger`` to a density tensor.

    ``tensor`` has shape ``(2,) * (2 * num_qubits)``: the first ``num_qubits``
    axes are row (ket) indices, the rest are column (bra) indices.
    """
    col_axes = [num_qubits + a for a in axes]
    result = np.zeros_like(tensor)
    for k_op in kraus_ops:
        t = apply_matrix(tensor, k_op, axes)
        t = apply_matrix(t, k_op.conj(), col_axes)
        result += t
    return result
