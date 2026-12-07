"""Tests of cerberqml.qrc.static_reservoir (protocol A)."""
import jax
import jax.numpy as jnp
import numpy as np

from cerberjax import expectation_values, gates, states
from cerberjax.variational import parametrized_circuits
from cerberqml import benchmark_datasets
from cerberqml.qrc import static_reservoir


def test_draw_random_reservoir_shapes_ranges_and_prefix_property():
    reservoir = static_reservoir.draw_random_reservoir(seed=3, number_of_sequences=6, depth=4, layer=parametrized_circuits.STANDARD_LAYERS["quadratic"], input_dimension=2)
    assert reservoir.offsets.shape == (6, 4, 4) and reservoir.input_weights.shape == (6, 4, 4, 2)
    assert np.all(np.abs(np.asarray(reservoir.offsets)) <= np.pi)
    smaller = static_reservoir.draw_random_reservoir(seed=3, number_of_sequences=2, depth=4, layer=parametrized_circuits.STANDARD_LAYERS["quadratic"], input_dimension=2)
    prefix = static_reservoir.get_first_sequences(reservoir, 2)
    assert np.array_equal(np.asarray(smaller.offsets), np.asarray(prefix.offsets))
    assert np.array_equal(np.asarray(smaller.input_weights), np.asarray(prefix.input_weights))


def test_draw_random_reservoir_uses_documented_keys():
    # sequence k of reservoir `seed` is drawn with key 1000 * seed + k, offsets with shape (L, 4, 1)
    offset_key, weight_key = jax.random.split(jax.random.PRNGKey(1000 * 2 + 1))
    expected_offsets = jax.random.uniform(offset_key, (4, 4, 1), minval=-jnp.pi, maxval=jnp.pi)[..., 0]
    expected_weights = jax.random.normal(weight_key, (4, 4, 2))
    reservoir = static_reservoir.draw_random_reservoir(seed=2, number_of_sequences=2, depth=4, layer=parametrized_circuits.STANDARD_LAYERS["quadratic"], input_dimension=2)
    assert np.allclose(reservoir.offsets[1], expected_offsets) and np.allclose(reservoir.input_weights[1], expected_weights)


def test_get_output_states_match_direct_pulse_by_pulse_evaluation():
    reservoir = static_reservoir.draw_random_reservoir(seed=0, number_of_sequences=3, depth=4, layer=parametrized_circuits.STANDARD_LAYERS["quadratic"], input_dimension=2)
    inputs = np.random.default_rng(0).uniform(-1, 1, (5, 2))
    scale = 0.7
    batched = np.asarray(static_reservoir.get_output_states(reservoir, scale, inputs))
    for point_index, x in enumerate(inputs):
        for sequence_index in range(3):
            psi = states.prepare_basis_state(+1)
            for layer_index in range(4):
                for pulse_index, generator in enumerate(reservoir.layer):
                    angle = (reservoir.offsets[sequence_index, layer_index, pulse_index]
                             + scale * reservoir.input_weights[sequence_index, layer_index, pulse_index] @ x)
                    psi = gates.get_gate_unitary(generator, angle) @ psi
            assert np.allclose(batched[point_index, sequence_index], np.asarray(psi), atol=1e-12)


def test_complete_features_are_spin_moments_and_contain_the_population_features():
    reservoir = static_reservoir.draw_random_reservoir(seed=1, number_of_sequences=4, depth=4, layer=parametrized_circuits.STANDARD_LAYERS["quadratic"], input_dimension=2)
    inputs = np.random.default_rng(1).uniform(-1, 1, (20, 2))
    complete = static_reservoir.get_reservoir_features(reservoir, 1.0, inputs, "complete").reshape(20, 4, 8)
    population_features = static_reservoir.get_reservoir_features(reservoir, 1.0, inputs, "populations").reshape(20, 4, 2)
    final_state_vectors = np.asarray(static_reservoir.get_output_states(reservoir, 1.0, inputs))
    # the complete features equal the spin moments of the output states, evaluated state by state
    expected = np.array([[np.asarray(expectation_values.get_spin_moments(state_vector)) for state_vector in point]
                         for point in final_state_vectors])
    assert np.allclose(complete, expected)
    # the population features are the two q = 0 moments, <F_z> = p_{+1} - p_{-1} and <F_z^2> - 2/3 = 1/3 - p_0
    occupation = np.abs(final_state_vectors) ** 2
    assert np.allclose(population_features[..., 0], occupation[..., 0] - occupation[..., 2])
    assert np.allclose(population_features[..., 1], 1 / 3 - occupation[..., 1])
    # first and second moments determine the pure state: the reconstructed density matrix has purity 1
    rho = np.asarray(expectation_values.get_density_matrix_from_spin_moments(complete[0, 0]))
    assert np.isclose(np.trace(rho @ rho).real, 1.0)


def test_rotations_only_reservoir_produces_spin_coherent_states():
    reservoir = static_reservoir.draw_random_reservoir(seed=0, number_of_sequences=5,
                                                layer=parametrized_circuits.STANDARD_LAYERS["rotations"], depth=4, input_dimension=2)
    inputs = np.random.default_rng(2).uniform(-1, 1, (30, 2))
    features = static_reservoir.get_reservoir_features(reservoir, 2.0, inputs, "populations").reshape(30, 5, 2)
    first_moment_z, second_moment_z = features[..., 0], features[..., 1] + 2 / 3
    # spin-coherent states: <F_z^2> = (1 + <F_z>^2) / 2, the rank-2 part is fixed by the rank-1 part
    assert np.allclose(second_moment_z, (1 + first_moment_z ** 2) / 2, atol=1e-12)
    final_state_vectors = np.asarray(static_reservoir.get_output_states(reservoir, 2.0, inputs)).reshape(-1, 3)
    orientations = np.array([expectation_values.get_orientation(state_vector) for state_vector in final_state_vectors])
    assert np.allclose(np.linalg.norm(orientations, axis=-1), 1.0)       # |<F>| = 1 for spin-coherent states


def test_zero_scale_gives_input_independent_features():
    reservoir = static_reservoir.draw_random_reservoir(seed=4, number_of_sequences=2, depth=4, layer=parametrized_circuits.STANDARD_LAYERS["quadratic"], input_dimension=2)
    inputs = np.random.default_rng(3).uniform(-1, 1, (10, 2))
    features = static_reservoir.get_reservoir_features(reservoir, 0.0, inputs, "complete")
    assert np.allclose(features, features[0])


def test_features_of_three_sequences_are_not_mistaken_for_density_matrices():
    # K = 3 gives state arrays (n, 3, 3); the features must still be those of state vectors
    reservoir = static_reservoir.draw_random_reservoir(seed=5, number_of_sequences=3, depth=4, layer=parametrized_circuits.STANDARD_LAYERS["quadratic"], input_dimension=2)
    inputs = np.random.default_rng(4).uniform(-1, 1, (3, 2))
    final_state_vectors = np.asarray(static_reservoir.get_output_states(reservoir, 1.0, inputs))
    features = static_reservoir.get_reservoir_features(reservoir, 1.0, inputs, "populations").reshape(3, 3, 2)
    occupation = np.abs(final_state_vectors) ** 2
    assert np.allclose(features[..., 0], occupation[..., 0] - occupation[..., 2])
    assert np.allclose(features[..., 1], 1 / 3 - occupation[..., 1])


def test_select_hyperparameters_and_evaluate_learns_annuli():
    data = benchmark_datasets.generate_task_dataset("annuli", seed=0, number_of_test_points=1000)
    reservoir = static_reservoir.draw_random_reservoir(seed=0, number_of_sequences=8, depth=4, layer=parametrized_circuits.STANDARD_LAYERS["quadratic"], input_dimension=2)
    features_by_scale = {scale: (static_reservoir.get_reservoir_features(reservoir, scale, data.training_inputs, feature_kind='complete'),
                                 static_reservoir.get_reservoir_features(reservoir, scale, data.test_inputs, feature_kind='complete'))
                         for scale in (0.5, 1.0)}
    result = static_reservoir.evaluate_with_validated_hyperparameters(features_by_scale, data.training_labels, data.test_labels, inverse_regularisation_strengths=(10.0,),
                                              record_scan=True, validation_fraction=0.2)
    assert result["test_accuracy"] > 0.9 and result["scale"] in (0.5, 1.0) and len(result["scan"]) == 2
