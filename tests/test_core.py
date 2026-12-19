import itertools

import numpy as np
import pytest

from qsim import Circuit, StateVector, StatevectorSimulator, gates


def random_unitary(dim: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


def full_operator(u: np.ndarray, qubits: list[int], n: int) -> np.ndarray:
    """Reference: build the 2^n x 2^n matrix of ``u`` acting on ``qubits`` explicitly."""
    dim = 2**n
    m = np.zeros((dim, dim), dtype=complex)
    others = [q for q in range(n) if q not in qubits]
    for i, j in itertools.product(range(dim), repeat=2):
        bi = format(i, f"0{n}b")
        bj = format(j, f"0{n}b")
        if any(bi[q] != bj[q] for q in others):
            continue
        r = int("".join(bi[q] for q in qubits), 2)
        c = int("".join(bj[q] for q in qubits), 2)
        m[i, j] = u[r, c]
    return m


# ---------------------------------------------------------------------- gates
@pytest.mark.parametrize(
    "m",
    [
        gates.X,
        gates.Y,
        gates.Z,
        gates.H,
        gates.S,
        gates.T,
        gates.SX,
        gates.SWAP,
        gates.CNOT,
        gates.TOFFOLI,
        gates.rx(0.3),
        gates.ry(1.1),
        gates.rz(-2.0),
        gates.u3(0.1, 0.2, 0.3),
    ],
)
def test_gates_are_unitary(m):
    assert gates.is_unitary(m)


def test_sx_squared_is_x():
    assert np.allclose(gates.SX @ gates.SX, gates.X)


def test_u3_reproduces_hadamard_up_to_phase():
    u = gates.u3(np.pi / 2, 0, np.pi)
    assert np.allclose(u, gates.H)


# ---------------------------------------------------------------------- tensor contraction
@pytest.mark.parametrize("qubits", [[0], [2], [1, 3], [3, 0], [2, 0, 3]])
def test_apply_unitary_matches_dense_reference(qubits):
    rng = np.random.default_rng(7)
    n = 4
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    psi /= np.linalg.norm(psi)
    u = random_unitary(2 ** len(qubits), rng)

    sv = StateVector(n, psi).apply_unitary(u, qubits)
    expected = full_operator(u, qubits, n) @ psi
    assert np.allclose(sv.data, expected)


def test_apply_diagonal_matches_unitary_path():
    rng = np.random.default_rng(3)
    phases = np.exp(1j * rng.uniform(0, 2 * np.pi, 8))
    psi = rng.normal(size=16) + 0j
    psi /= np.linalg.norm(psi)
    a = StateVector(4, psi).apply_diagonal(phases, [3, 0, 2])
    b = StateVector(4, psi).apply_unitary(np.diag(phases), [3, 0, 2])
    assert np.allclose(a.data, b.data)


# ---------------------------------------------------------------------- state vector
def test_bell_state_amplitudes_and_correlations():
    res = StatevectorSimulator(seed=1).run(Circuit(2).h(0).cx(0, 1), shots=2000)
    assert np.allclose(res.state.data, [1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)])
    assert set(res.counts) <= {"00", "11"}
    assert res.state.expectation("ZZ") == pytest.approx(1.0)
    assert res.state.expectation("XX") == pytest.approx(1.0)
    assert res.state.expectation("ZI") == pytest.approx(0.0, abs=1e-12)


def test_bitstring_ordering_is_big_endian():
    res = StatevectorSimulator().run(Circuit(3).x(0))
    assert res.probabilities() == {"100": pytest.approx(1.0)}


def test_marginal_probabilities_respect_requested_order():
    sv = StateVector.from_bitstring("011")
    assert np.allclose(sv.probabilities([2, 0]), [0, 0, 1, 0])  # q2=1, q0=0 -> "10"


def test_measure_collapses_state():
    rng = np.random.default_rng(0)
    sv = StatevectorSimulator().run(Circuit(2).h(0).cx(0, 1)).state
    outcome = sv.measure(0, rng)
    assert sv.probabilities()[3 * outcome] == pytest.approx(1.0)


def test_sampling_is_reproducible_with_seed():
    c = Circuit(3).h(0).h(1).h(2)
    a = StatevectorSimulator(seed=42).run(c, shots=500).counts
    b = StatevectorSimulator(seed=42).run(c, shots=500).counts
    assert a == b and sum(a.values()) == 500


def test_invalid_state_rejected():
    with pytest.raises(ValueError):
        StateVector(1, [1, 1])


# ---------------------------------------------------------------------- circuit
def test_circuit_inverse_gives_identity():
    rng = np.random.default_rng(5)
    c = Circuit(3)
    for _ in range(20):
        c.rx(rng.uniform(-3, 3), int(rng.integers(3)))
        c.cx(0, 2).t(1).cp(0.7, 2, 1).swap(0, 1).ry(0.4, 2).s(0)
    u = c.compose(c.inverse()).to_unitary()
    assert np.allclose(u, np.eye(8))


def test_to_unitary_of_cx():
    assert np.allclose(Circuit(2).cx(0, 1).to_unitary(), gates.CNOT)
    # control on qubit 1 instead: matrix differs
    assert np.allclose(Circuit(2).cx(1, 0).to_unitary(), full_operator(gates.CNOT, [1, 0], 2))


def test_depth_and_counts():
    c = Circuit(3).h(0).h(1).h(2).cx(0, 1).cx(1, 2)
    assert c.depth() == 3
    assert c.count_ops() == {"h": 3, "cx": 2}


def test_compose_with_qubit_mapping():
    sub = Circuit(2).x(0)
    c = Circuit(3).compose(sub, qubits=[2, 1])
    assert c.ops[0].qubits == (2,)


def test_validation_errors():
    c = Circuit(2)
    with pytest.raises(IndexError):
        c.h(5)
    with pytest.raises(ValueError):
        c.cx(1, 1)
    with pytest.raises(ValueError):
        c.unitary(np.ones((2, 2)), [0])


def test_draw_contains_gate_labels():
    text = Circuit(3).h(0).cx(0, 2).rz(np.pi / 4, 1).draw()
    lines = text.splitlines()
    assert len(lines) == 3
    assert "[H]" in lines[0] and "●" in lines[0]
    assert "┼" in lines[1] or "RZ(π/4)" in lines[1]
    assert "[X]" in lines[2]
