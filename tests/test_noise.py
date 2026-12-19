import numpy as np
import pytest

from qsim import (
    Circuit,
    DensityMatrix,
    DensityMatrixSimulator,
    NoiseModel,
    StatevectorSimulator,
    algorithms,
    noise,
)


@pytest.mark.parametrize(
    "channel",
    [
        noise.depolarizing(0.2),
        noise.bit_flip(0.1),
        noise.phase_flip(0.3),
        noise.amplitude_damping(0.25),
        noise.phase_damping(0.4),
    ],
)
def test_channels_are_trace_preserving(channel):
    assert noise.is_trace_preserving(channel)


def test_noiseless_density_matches_statevector():
    c = algorithms.qft(3).h(1).cx(1, 2).ry(0.3, 0)
    sv = StatevectorSimulator().run(c).state
    dm = DensityMatrixSimulator().run(c).state
    assert np.allclose(dm.matrix, np.outer(sv.data, sv.data.conj()))
    assert dm.purity() == pytest.approx(1.0)


def test_full_depolarizing_gives_maximally_mixed_state():
    dm = DensityMatrix(1).apply_channel(noise.depolarizing(1.0), [0])
    assert np.allclose(dm.matrix, np.eye(2) / 2)
    assert dm.purity() == pytest.approx(0.5)


def test_amplitude_damping_relaxes_to_ground():
    dm = DensityMatrix(1).apply_unitary(np.array([[0, 1], [1, 0]], complex), [0])
    for _ in range(200):
        dm.apply_channel(noise.amplitude_damping(0.05), [0])
    assert dm.probabilities()[0] == pytest.approx(1.0, abs=1e-4)


def test_ghz_fidelity_decreases_with_noise():
    c = algorithms.ghz(4)
    target = StatevectorSimulator().run(c).state
    fids = [
        DensityMatrixSimulator(NoiseModel.depolarizing(p)).run(c).state.fidelity_with_pure(target)
        for p in (0.0, 0.001, 0.005, 0.02)
    ]
    assert fids[0] == pytest.approx(1.0)
    assert all(a > b for a, b in zip(fids, fids[1:], strict=False))


def test_readout_error_flips_bits():
    sim = DensityMatrixSimulator(NoiseModel(readout_error=0.1))
    probs = sim.run(Circuit(1)).probabilities()
    assert probs["0"] == pytest.approx(0.9)
    assert probs["1"] == pytest.approx(0.1)


def test_trace_is_preserved_through_noisy_circuit():
    nm = NoiseModel(single_qubit=noise.thermal_relaxation(50e-6, 70e-6, 50e-9), two_qubit=[noise.depolarizing(0.02)])
    dm = DensityMatrixSimulator(nm).run(algorithms.grover(3, "101")).state
    assert dm.trace() == pytest.approx(1.0)
    assert dm.purity() < 1.0


def test_invalid_noise_parameters():
    with pytest.raises(ValueError):
        noise.depolarizing(1.5)
    with pytest.raises(ValueError):
        noise.thermal_relaxation(10e-6, 30e-6, 1e-8)
