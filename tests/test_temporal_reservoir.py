"""Tests of the temporal reservoir (protocols B and C)."""
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from cerberjax import gates
from cerberjax import expectation_values
from cerberjax import measurement_models
from cerberjax import operators
from cerberjax import states
from cerberqml.qrc import temporal_reservoir
from cerberqml.qrc import time_series_tasks


def one_reservoir(seed=0, number_of_blocks=2):
    stacked = temporal_reservoir.draw_stacked_reservoir_parameters([seed], number_of_blocks, input_weight_scale=temporal_reservoir.INPUT_WEIGHT_SCALE)
    return temporal_reservoir.get_seed_reservoir_parameters(stacked, 0)


def test_draw_follows_project_generator_order():
    parameters = temporal_reservoir.draw_reservoir_parameters(3, 4, input_weight_scale=temporal_reservoir.INPUT_WEIGHT_SCALE)
    generator = np.random.default_rng(3)
    assert np.allclose(parameters["w"], 1.5 * generator.normal(size=4))
    assert np.allclose(parameters["b"], generator.uniform(-np.pi, np.pi, 4))
    assert np.allclose(parameters["alpha"], generator.uniform(-np.pi, np.pi, (4, 4)))


@pytest.mark.parametrize("rotation_vector", [[0.3, -1.2, 0.8], [2.0, 0.0, 0.0], [0.0, 0.0, -4.0], [1e-9, 0.0, 0.0]])
def test_rotation_about_vector_equals_matrix_exponential(rotation_vector):
    generator = sum(c * np.asarray(F) for c, F in zip(rotation_vector, (operators.F_X, operators.F_Y, operators.F_Z)))
    unitary = temporal_reservoir.get_rotation_about_vector(jnp.asarray(rotation_vector))
    assert np.allclose(unitary, expm(-1j * generator))


@pytest.mark.parametrize("quadratic", [True, False])
@pytest.mark.parametrize("sensing", [True, False])
def test_block_unitaries_are_unitary(quadratic, sensing):
    for unitary in temporal_reservoir.get_block_unitaries(one_reservoir(), 1, 0.37, quadratic, sensing):
        assert np.allclose(unitary @ unitary.conj().T, np.eye(3))


@pytest.mark.parametrize("reset_fraction", [0.0, 0.2, 1.0])
def test_density_matrix_stays_physical(reset_fraction):
    inputs = jnp.asarray(time_series_tasks.generate_input_series(1, 200))
    f_z_signals, bloch, density_matrices = temporal_reservoir.run_reservoir(one_reservoir(), reset_fraction, inputs, quadratic=True, sensing=False, initial_density_matrix=None)
    assert f_z_signals.shape == (200, 10) and bloch.shape == (200, 16) and density_matrices.shape == (200, 3, 3)
    assert np.allclose(np.trace(density_matrices, axis1=1, axis2=2), 1)
    assert np.allclose(density_matrices, np.conj(np.swapaxes(density_matrices, 1, 2)))
    assert np.linalg.eigvalsh(np.asarray(density_matrices)).min() > -1e-12
    assert np.all(np.abs(f_z_signals) <= 1 + 1e-12)


def test_features_reproduce_direct_circuit_evaluation():
    # physics check: with r = 0 the ensemble stays pure; the features equal <psi|F_z|psi> of the pulse sequence
    parameters, inputs = one_reservoir(), jnp.asarray(time_series_tasks.generate_input_series(2, 30))
    f_z_signals, bloch, _ = temporal_reservoir.run_reservoir(parameters, 0.0, inputs, quadratic=True, sensing=False, initial_density_matrix=None)
    state_vector, expected_f_z, expected_bloch = states.prepare_basis_state(+1), [], []
    for input_value in inputs:
        for block_index in range(2):
            angles = jnp.concatenate([jnp.array([parameters["w"][block_index] * input_value
                                                 + parameters["b"][block_index]]), parameters["alpha"][block_index]])
            for pulse_index, generator in enumerate(("Fy", "Fx", "Fz", "Fx", "Fy2")):
                state_vector = gates.apply_pulse(state_vector, generator, angles[pulse_index])
                expected_f_z.append(float(np.real(np.conj(state_vector) @ operators.F_Z @ state_vector)))
            expected_bloch.append(expectation_values.get_bloch_vector(state_vector))
    assert np.allclose(np.asarray(f_z_signals).ravel(), expected_f_z)
    assert np.allclose(np.asarray(bloch).ravel(), np.concatenate(expected_bloch))


@pytest.mark.parametrize("reset_fraction", [0.05, 0.3])
def test_fading_memory_contraction(reset_fraction):
    parameters, inputs = one_reservoir(number_of_blocks=3), jnp.asarray(time_series_tasks.generate_input_series(4, 40))
    _, _, states_a = temporal_reservoir.run_reservoir(parameters, reset_fraction, inputs, quadratic=True, sensing=False, initial_density_matrix=None)
    _, _, states_b = temporal_reservoir.run_reservoir(parameters, reset_fraction, inputs,
                                                      initial_density_matrix=states.get_density_matrix(
                                                          states.prepare_basis_state(-1)), quadratic=True, sensing=False)
    distance = np.linalg.norm(np.asarray(states_a - states_b), axis=(1, 2))
    assert np.allclose(distance, np.sqrt(2) * (1 - reset_fraction) ** np.arange(1, 41), rtol=1e-8, atol=1e-14)


def test_full_reset_forgets_previous_inputs():
    parameters = one_reservoir()
    f_z_signals_a, _, _ = temporal_reservoir.run_reservoir(parameters, 1.0, jnp.array([0.3, -0.5, 0.9]), quadratic=True, sensing=False, initial_density_matrix=None)
    f_z_signals_b, _, _ = temporal_reservoir.run_reservoir(parameters, 1.0, jnp.array([-0.8, 0.1, 0.9]), quadratic=True, sensing=False, initial_density_matrix=None)
    assert np.allclose(f_z_signals_a[-1], f_z_signals_b[-1])


def test_rotations_only_do_not_transfer_alignment_to_signal():
    parameters, inputs = one_reservoir(), jnp.asarray(time_series_tasks.generate_input_series(5, 20))
    aligned = states.get_density_matrix(states.prepare_basis_state(0))   # zero orientation, alignment Q_zz = -2/3
    unpolarised = operators.IDENTITY / 3                     # zero orientation, no alignment
    def run(quadratic, initial_density_matrix):
        return temporal_reservoir.run_reservoir(parameters, 0.2, inputs, quadratic, False, initial_density_matrix)[0]
    assert np.allclose(run(False, aligned), run(False, unpolarised), atol=1e-13)
    assert np.max(np.abs(run(True, aligned) - run(True, unpolarised))) > 1e-3


def test_vectorised_runs_equal_single_runs():
    stacked = temporal_reservoir.draw_stacked_reservoir_parameters([0, 1], 2, input_weight_scale=temporal_reservoir.INPUT_WEIGHT_SCALE)
    inputs = np.stack([time_series_tasks.generate_input_series(10, 50),
                       time_series_tasks.generate_input_series(11, 50)])
    f_z_signals, _, _ = temporal_reservoir.run_reservoir_batch(stacked, 0.2, jnp.asarray(inputs), True, False, None)
    for index in range(2):
        parameters = temporal_reservoir.get_seed_reservoir_parameters(stacked, index)
        single, _, _ = temporal_reservoir.run_reservoir(parameters, 0.2,
                                                        jnp.asarray(inputs[index]), quadratic=True, sensing=False, initial_density_matrix=None)
        assert np.allclose(f_z_signals[index], single)


def test_sensing_without_field_reduces_to_fixed_pulses():
    parameters = one_reservoir()
    f_z_signals, _, _ = temporal_reservoir.run_reservoir(parameters, 0.2, jnp.zeros(5), True, True, initial_density_matrix=None)
    density_matrix, angles = states.get_density_matrix(states.prepare_basis_state(+1)), parameters["alpha"][0]
    for unitary in (gates.get_rotation_unitary("x", angles[0]), gates.get_rotation_unitary("z", angles[1]),
                    gates.get_rotation_unitary("x", angles[2]), gates.get_quadratic_gate_unitary(angles[3])):
        density_matrix = gates.apply_unitary(density_matrix, unitary)
    assert np.isclose(f_z_signals[0, 4], measurement_models.measure_expectation_value(density_matrix, operators.F_Z, noise_std=0.0, key=None))


def test_waveform_features_shape_and_consistency():
    signals, _ = time_series_tasks.generate_waveforms(np.random.default_rng(0), 12, length=32)
    features = temporal_reservoir.get_waveform_features(one_reservoir(), 0.2, jnp.asarray(signals), quadratic=True, number_of_recorded_cycles=8)
    assert features.shape == (12, 8 * 10)
    single, _, _ = temporal_reservoir.run_reservoir(one_reservoir(), 0.2, jnp.asarray(signals[3]), True, True, initial_density_matrix=None)
    assert np.allclose(features[3], np.asarray(single)[-8:].ravel())


@pytest.mark.parametrize("quadratic", [True, False])
def test_sensing_slots_combine_control_generator_and_signal(quadratic):
    # protocol C: in every slot the generator is the control generator plus phi_B F_z, with phi_B = 1.5 u
    parameters, value = one_reservoir(), 0.37
    angles, phi = np.asarray(parameters["alpha"][1]), temporal_reservoir.SENSING_ANGLE_PER_SLOT * 0.37
    F_x, F_y, F_z = (np.asarray(F) for F in (operators.F_X, operators.F_Y, operators.F_Z))
    last_generator = angles[3] * (F_y @ F_y if quadratic else F_z)
    expected = [expm(-1j * phi * F_z), expm(-1j * (angles[0] * F_x + phi * F_z)), expm(-1j * (angles[1] + phi) * F_z),
                expm(-1j * (angles[2] * F_x + phi * F_z)), expm(-1j * (last_generator + phi * F_z))]
    unitaries = temporal_reservoir.get_block_unitaries(parameters, 1, value, quadratic, True)
    for unitary, reference in zip(unitaries, expected):
        assert np.allclose(np.asarray(unitary), reference, atol=1e-12)
