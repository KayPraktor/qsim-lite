import numpy as np
import pytest

from qsim import StatevectorSimulator, algorithms


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_qft_equals_dft_matrix(n):
    dim = 2**n
    omega = np.exp(2j * np.pi / dim)
    dft = np.array([[omega ** (j * k) for j in range(dim)] for k in range(dim)]) / np.sqrt(dim)
    assert np.allclose(algorithms.qft(n).to_unitary(), dft)


def test_inverse_qft_undoes_qft():
    u = algorithms.qft(4).to_unitary() @ algorithms.inverse_qft(4).to_unitary()
    assert np.allclose(u, np.eye(16))


@pytest.mark.parametrize("n", [2, 3, 5, 8])
def test_ghz_only_all_zeros_or_all_ones(n):
    res = StatevectorSimulator(seed=0).run(algorithms.ghz(n), shots=1000)
    assert set(res.counts) <= {"0" * n, "1" * n}
    probs = res.probabilities()
    assert probs["0" * n] == pytest.approx(0.5)


@pytest.mark.parametrize("secret", ["1", "101", "1101001", "000000"])
def test_bernstein_vazirani_recovers_secret(secret):
    c = algorithms.bernstein_vazirani(secret)
    res = StatevectorSimulator().run(c, measure=range(len(secret)))
    assert res.probabilities() == {secret: pytest.approx(1.0)}


@pytest.mark.parametrize("seed", range(5))
def test_deutsch_jozsa_distinguishes_constant_from_balanced(seed):
    n = 4
    sim = StatevectorSimulator()
    const = sim.run(algorithms.deutsch_jozsa(n, "constant", seed), measure=range(n))
    bal = sim.run(algorithms.deutsch_jozsa(n, "balanced", seed), measure=range(n))
    assert const.probabilities().get("0" * n, 0) == pytest.approx(1.0)
    assert bal.probabilities().get("0" * n, 0) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("n", [2, 3, 4, 6, 8])
def test_grover_finds_single_marked_item(n):
    target = format(2**n - 3, f"0{n}b")
    res = StatevectorSimulator().run(algorithms.grover(n, target))
    probs = res.probabilities()
    assert max(probs, key=probs.get) == target
    assert probs[target] > 0.9


def test_grover_multiple_marked_items():
    marked = ["0011", "1100", "1010"]
    res = StatevectorSimulator().run(algorithms.grover(4, marked))
    probs = res.probabilities()
    assert sum(probs.get(m, 0) for m in marked) > 0.9


def test_grover_iteration_count():
    assert algorithms.optimal_grover_iterations(4) == 3
    assert algorithms.optimal_grover_iterations(10) == 25
