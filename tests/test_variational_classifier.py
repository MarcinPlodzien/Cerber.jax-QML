"""
Tests of the variational re-uploading classifier
================================================

Modules under test: cerberqml.data_reuploading, readouts, loss_functions, classifier_training.
Physics checks: the circuit output agrees with an explicit product of matrix exponentials; rotations alone keep states
prepared from |m=+1> spin-coherent (p_0 <= 1/2); the quadratic gate leaves this family; the output spectrum of a
one-dimensional re-uploading circuit is bounded by 7 L; the parameter-shift rule with the chain rule through the
encoding reproduces automatic differentiation; training reproduces stored results seed by seed if a file is given.
Gradient methods: training with parameter-shift gradients follows automatic differentiation to 1e-12 for both layers,
all readouts and D = 2 and 13; the evaluation count is M (1 + 14 L) per step; SPSA lowers the loss and is reproducible;
"autodiff" gives the output of the earlier implementation bit for bit; the training step compiles once; the
measurement-noise models give physical density matrices.
"""
import contextlib
import json
import os
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from cerberjax import operators
from cerberjax.variational import gradients, optimization, parametrized_circuits
from cerberqml import benchmark_datasets, data_reuploading, measurement_noise
from cerberqml.variational import classifier_training, loss_functions, readouts

# Optional comparison with a file of earlier results; skipped unless CERBERQML_REFERENCE_RESULTS points to it.
REFERENCE_RESULTS = pathlib.Path(os.environ.get("CERBERQML_REFERENCE_RESULTS", "/nonexistent"))


def random_encoding_parameters(seed, depth, number_of_features=2):
    return data_reuploading.prepare_initial_encoding_parameters(jax.random.PRNGKey(seed), depth, number_of_features, pulses_per_layer=4)


def populations_of(states):
    return np.abs(np.asarray(states)) ** 2


# --------------------------------------------------------------------------------------------- data_reuploading
def test_pulse_angles_are_affine_in_the_data():
    encoding_parameters = random_encoding_parameters(0, depth=2)
    data_point = jnp.array([0.3, -0.7])
    angles = np.asarray(data_reuploading.get_pulse_angles(encoding_parameters, data_point))
    theta = np.asarray(encoding_parameters)
    assert angles.shape == (2, 4)
    assert np.allclose(angles, theta[..., 0] + 0.3 * theta[..., 1] - 0.7 * theta[..., 2])
    batch = np.asarray(data_reuploading.get_pulse_angles(encoding_parameters, jnp.stack([data_point, -data_point])))
    assert batch.shape == (2, 2, 4) and np.allclose(batch[0], angles)


def test_initial_encoding_parameters_statistics():
    theta = np.asarray(random_encoding_parameters(1, depth=500))
    assert theta.shape == (500, 4, 3)
    assert np.abs(theta[..., 0]).max() <= np.pi
    assert abs(theta[..., 1:].std() - 1.0) < 0.05          # standard deviation sqrt(2 / D) = 1 for D = 2


@pytest.mark.parametrize("layer_name", ["quadratic", "rotations"])
def test_output_states_match_product_of_matrix_exponentials(layer_name):
    encoding_parameters = random_encoding_parameters(2, depth=3)
    data_points = jnp.asarray(np.random.default_rng(0).uniform(-1, 1, size=(4, 2)))
    states = np.asarray(data_reuploading.get_reuploading_output_states(encoding_parameters, data_points, layer_name))
    layer = parametrized_circuits.STANDARD_LAYERS[layer_name]
    for i in range(4):
        angles = np.asarray(data_reuploading.get_pulse_angles(encoding_parameters, data_points[i]))
        state = np.array([1, 0, 0], dtype=complex)                      # |m=+1>
        for layer_index in range(3):
            for pulse_index, generator in enumerate(layer):
                state = expm(-1j * angles[layer_index, pulse_index] * np.asarray(operators.GENERATORS[generator])) @ state
        assert np.allclose(states[i], state, atol=1e-12)


def test_rotations_layer_keeps_states_spin_coherent():
    encoding_parameters = random_encoding_parameters(3, depth=4)
    data_points = jnp.asarray(np.random.default_rng(1).uniform(-1, 1, size=(300, 2)))
    populations = populations_of(data_reuploading.get_reuploading_output_states(encoding_parameters, data_points,
                                                                             "rotations"))
    # spin-coherent populations: p_0 = 2 sqrt(p_{+1} p_{-1}) and p_0 <= 1/2
    assert np.allclose(populations[:, 1], 2 * np.sqrt(populations[:, 0] * populations[:, 2]), atol=1e-9)
    assert populations[:, 1].max() <= 0.5 + 1e-12


def test_quadratic_layer_leaves_spin_coherent_family():
    encoding_parameters = random_encoding_parameters(3, depth=4)
    data_points = jnp.asarray(np.random.default_rng(1).uniform(-1, 1, size=(300, 2)))
    populations = populations_of(data_reuploading.get_reuploading_output_states(encoding_parameters, data_points,
                                                                             "quadratic"))
    assert populations[:, 1].max() > 0.5


def test_frequency_bound_of_one_dimensional_reuploading():
    depth, n_grid = 2, 128
    offsets = jax.random.uniform(jax.random.PRNGKey(4), (depth, 4, 1), minval=-np.pi, maxval=np.pi)
    encoding_parameters = jnp.concatenate([offsets, jnp.ones((depth, 4, 1))], -1)     # every weight equal to 1
    inputs = jnp.linspace(-np.pi, np.pi, n_grid, endpoint=False)[:, None]
    population = populations_of(data_reuploading.get_reuploading_output_states(encoding_parameters, inputs,
                                                                            "quadratic"))[:, 0]
    fourier_moduli = np.abs(np.fft.rfft(population)) / n_grid
    bound = data_reuploading.get_frequency_bound(depth, "quadratic")
    assert bound == 14 and data_reuploading.get_frequency_bound(depth, "rotations") == 16
    assert fourier_moduli[bound + 1:].max() < 1e-12


@pytest.mark.parametrize("layer_name", ["quadratic", "rotations"])
def test_parameter_shift_with_chain_rule_matches_autodiff(layer_name):
    encoding_parameters = random_encoding_parameters(5, depth=2)
    data_point = jnp.array([0.37, -0.81])
    layer = parametrized_circuits.STANDARD_LAYERS[layer_name]
    for population_index in range(3):
        def population_of_angles(angles):
            return jnp.abs(parametrized_circuits.get_circuit_output_state(angles, layer, initial_state=None)[population_index]) ** 2
        angles = data_reuploading.get_pulse_angles(encoding_parameters, data_point)
        angle_gradient = gradients.get_parameter_shift_gradient(population_of_angles, angles, layer)
        shift_gradient = data_reuploading.get_encoding_parameter_gradient(angle_gradient, data_point)
        autodiff = jax.grad(lambda theta: population_of_angles(data_reuploading.get_pulse_angles(theta, data_point)))(
            encoding_parameters)
        assert np.allclose(shift_gradient, autodiff, atol=1e-10)


# --------------------------------------------------------------------------------------------- readouts and loss
def test_fixed_readout_probabilities_are_populations():
    states = data_reuploading.get_reuploading_output_states(random_encoding_parameters(6, 2),
                                                         jnp.array([[0.1, 0.2], [0.5, -0.4]]), "quadratic")
    probabilities = readouts.get_class_probabilities(readouts.get_class_scores(states, {}, "fixed"))
    assert np.allclose(probabilities, populations_of(states), atol=1e-10)


def test_calibrated_and_hybrid_readouts():
    states = data_reuploading.get_reuploading_output_states(random_encoding_parameters(7, 2),
                                                         jnp.array([[0.1, 0.2]]), "quadratic")
    populations = populations_of(states)
    calibrated = {"alpha": jnp.array([1.0, 2.0, 3.0]), "beta": jnp.array([0.1, 0.0, -0.1])}
    assert np.allclose(readouts.get_class_scores(states, calibrated, "calibrated"),
                       populations * np.array([1, 2, 3]) + np.array([0.1, 0, -0.1]))
    # hybrid readout with a single weight on s_3 = Tr(rho lambda_3) reproduces the population difference p_{+1} - p_0
    hybrid = {"W": jnp.zeros((3, 8)).at[0, 2].set(1.0), "b": jnp.zeros(3)}
    scores = np.asarray(readouts.get_class_scores(states, hybrid, "hybrid"))
    assert np.allclose(scores[:, 0], populations[:, 0] - populations[:, 1], atol=1e-12)    # s_3 = p_{+1} - p_0


def test_readout_parameter_counts():
    for readout_name in readouts.READOUT_NAMES:
        parameters = classifier_training.prepare_initial_classifier_parameters(jax.random.PRNGKey(0), 3, readout_name, number_of_features=2)
        number = sum(leaf.size for leaf in jax.tree_util.tree_leaves(parameters))
        assert number == classifier_training.get_number_of_classifier_parameters(3, readout_name, number_of_features=2, pulses_per_layer=4)


def test_cross_entropy_and_accuracy():
    scores = jnp.log(jnp.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]]))
    labels = jnp.array([0, 1])
    assert np.isclose(loss_functions.get_cross_entropy(scores, labels), -(np.log(0.7) + np.log(0.1)) / 2)
    accuracy = loss_functions.get_accuracy(scores, labels)
    assert accuracy.dtype == jnp.float64 and np.isclose(accuracy, 0.5)


# --------------------------------------------------------------------------------------------- training
def test_training_learns_a_trivially_separable_task():
    """Classes given by the sign pattern of x_1 only (three vertical bands) are learned to high accuracy."""
    rng = np.random.default_rng(3)
    data_points = rng.uniform(-1, 1, size=(300, 2))
    labels = np.digitize(data_points[:, 0], [-1 / 3, 1 / 3])
    initial = classifier_training.get_parameters_stacked_over_seeds(
        [classifier_training.prepare_initial_classifier_parameters(jax.random.PRNGKey(seed), 2, "calibrated", number_of_features=2)
         for seed in range(2)])
    data_axis, label_axis = jnp.asarray(np.stack([data_points] * 2)), jnp.asarray(np.stack([labels] * 2))
    parameters, loss_history = classifier_training.train_classifiers_for_seeds(
        initial, data_axis, label_axis, "quadratic", "calibrated", steps=400, gradient_method="autodiff",
        update_rule="adam", learning_rate=0.03, spsa_settings=None, measurement_noise_model=None, batch_size=None,
        key=jax.random.PRNGKey(0))[:2]
    assert loss_history.shape == (2, 400) and np.all(loss_history[:, -1] < 0.5 * loss_history[:, 0])
    accuracy = classifier_training.evaluate_accuracy_for_seeds(parameters, data_axis, label_axis, "quadratic",
                                                               "calibrated")
    assert np.all(np.asarray(accuracy) > 0.9)


@pytest.mark.skipif(not REFERENCE_RESULTS.exists(), reason="reference results not available (CERBERQML_REFERENCE_RESULTS)")
def test_reproduces_reference_results_seed_by_seed():
    """Annuli, quadratic layer, calibrated readout, L = 2, seeds 0 and 1, 1500 steps: same data, same initial
    parameters and same optimiser as the reference, so the test accuracies agree to within 0.01."""
    seeds = (0, 1)
    tasks = [benchmark_datasets.generate_task_dataset("annuli", seed, number_of_test_points=1000) for seed in seeds]
    initial = classifier_training.get_parameters_stacked_over_seeds(
        [classifier_training.prepare_initial_classifier_parameters(jax.random.PRNGKey(10_000 + seed), 2, "calibrated", number_of_features=2)
         for seed in seeds])
    parameters, _ = classifier_training.train_classifiers_for_seeds(
        initial, jnp.asarray(np.stack([t.training_inputs for t in tasks])), jnp.asarray(np.stack([t.training_labels for t in tasks])),
        "quadratic", "calibrated", steps=1500, gradient_method="autodiff", update_rule="adam", learning_rate=0.03,
        spsa_settings=None, measurement_noise_model=None, batch_size=None, key=jax.random.PRNGKey(0))[:2]
    accuracy = np.asarray(classifier_training.evaluate_accuracy_for_seeds(
        parameters, jnp.asarray(np.stack([t.test_inputs for t in tasks])), jnp.asarray(np.stack([t.test_labels for t in tasks])),
        "quadratic", "calibrated"))
    records = json.loads(REFERENCE_RESULTS.read_text())
    reference = [next(r["test"] for r in records if r["task"] == "annuli" and r["layer"] == "quadratic"
                      and r["readout"] == "calibrated" and r["L"] == 2 and r["seed"] == seed) for seed in seeds]
    assert np.allclose(accuracy, reference, atol=0.01)


# --------------------------------------------------------------------------------------------- gradient methods
COMPILE_EVENT = "/jax/core/compile/backend_compile_duration"
SPALL_SETTINGS = optimization.SpsaSettings(a=0.3, c=0.1, A=10.0, alpha=0.602, gamma=0.101)
DESCENT_SETTINGS = optimization.SpsaSettings(a=0.1, c=0.1, A=0.0, alpha=0.602, gamma=0.101)


@contextlib.contextmanager
def count_compilations():
    """Yields a one-element list holding the number of XLA compilations inside the block."""
    counter = [0]

    def listener(event, duration, **_):
        if event == COMPILE_EVENT:
            counter[0] += 1

    jax.monitoring.register_event_duration_secs_listener(listener)
    try:
        yield counter
    finally:
        jax.monitoring.unregister_event_duration_listener(listener)


def two_seed_problem(task, readout_name, depth, number_of_points):
    """Training data and initial parameters of two seeds: annuli (D = 2) or wine (D = 13)."""
    if task == "wine":
        datasets = [benchmark_datasets.get_wine_dataset(seed) for seed in (0, 1)]
    else:
        datasets = [benchmark_datasets.generate_task_dataset(task, seed, number_of_test_points=10) for seed in (0, 1)]
    data_points = jnp.asarray(np.stack([d.training_inputs[:number_of_points] for d in datasets]))
    labels = jnp.asarray(np.stack([d.training_labels[:number_of_points] for d in datasets]))
    initial = classifier_training.get_parameters_stacked_over_seeds(
        [classifier_training.prepare_initial_classifier_parameters(jax.random.PRNGKey(20 + seed), depth, readout_name,
                                                                   data_points.shape[-1]) for seed in (0, 1)])
    return initial, data_points, labels


def train(initial, data_points, labels, layer_name, readout_name, steps, gradient_method, update_rule, learning_rate,
          settings, noise, batch_size, seed):
    return classifier_training.train_classifiers_for_seeds(
        initial, data_points, labels, layer_name, readout_name, steps, gradient_method, update_rule, learning_rate,
        settings, noise, batch_size, jax.random.PRNGKey(seed))


@pytest.mark.parametrize("task", ["annuli", "wine"])
@pytest.mark.parametrize("layer_name", ["quadratic", "rotations"])
@pytest.mark.parametrize("readout_name", ["fixed", "calibrated", "hybrid"])
def test_parameter_shift_training_equals_autodiff_training(task, layer_name, readout_name):
    """Three gradient-descent steps (update rule "spsa_gain_sequence": theta <- theta - a_k g, linear in the gradient)
    with noise-free parameter-shift gradients follow automatic differentiation to 1e-12, parameters and loss."""
    initial, data_points, labels = two_seed_problem(task, readout_name, 2, 16)
    runs = {method: train(initial, data_points, labels, layer_name, readout_name, 3, method, "spsa_gain_sequence",
                          None, DESCENT_SETTINGS, None, None, 0) for method in ("autodiff", "parameter_shift")}
    for leaf_ad, leaf_ps in zip(jax.tree_util.tree_leaves(runs["autodiff"][0]),
                                jax.tree_util.tree_leaves(runs["parameter_shift"][0])):
        assert np.abs(np.asarray(leaf_ad) - np.asarray(leaf_ps)).max() < 1e-12
    assert np.abs(np.asarray(runs["autodiff"][1]) - np.asarray(runs["parameter_shift"][1])).max() < 1e-12


def test_parameter_shift_with_adam_follows_autodiff():
    initial, data_points, labels = two_seed_problem("annuli", "calibrated", 2, 16)
    runs = {method: train(initial, data_points, labels, "quadratic", "calibrated", 5, method, "adam", 0.03, None,
                          None, None, 0) for method in ("autodiff", "parameter_shift")}
    assert np.abs(np.asarray(runs["autodiff"][1]) - np.asarray(runs["parameter_shift"][1])).max() < 1e-10


@pytest.mark.parametrize("layer_name, per_layer", [("quadratic", 14), ("rotations", 16)])
def test_evaluation_counts(layer_name, per_layer):
    """Per step: M (1 + 14 L) (quadratic) or M (1 + 16 L) (rotations) for parameter shift, i.e. 14 L M shifted
    evaluations plus the M unshifted ones; 3 M for SPSA; M for autodiff; B instead of M with mini-batches."""
    depth, number_of_points = 2, 16
    initial, data_points, labels = two_seed_problem("annuli", "calibrated", depth, number_of_points)
    steps = np.tile(np.arange(1, 4), (2, 1))
    expected = {("parameter_shift", None): number_of_points * (1 + per_layer * depth),
                ("parameter_shift", 4): 4 * (1 + per_layer * depth), ("spsa", None): 3 * number_of_points,
                ("autodiff", None): number_of_points, ("autodiff", 4): 4}
    for (method, batch_size), per_step in expected.items():
        rule, rate, settings = ("spsa_gain_sequence", None, SPALL_SETTINGS) if method == "spsa" else \
            ("adam", 0.03, None)
        _, _, evaluations = train(initial, data_points, labels, layer_name, "calibrated", 3, method, rule, rate,
                                  settings, None, batch_size, 0)
        assert np.array_equal(evaluations, per_step * steps), (method, batch_size)


def test_spsa_lowers_the_loss_and_is_reproducible():
    initial, data_points, labels = two_seed_problem("annuli", "calibrated", 2, 120)
    run = lambda seed: train(initial, data_points, labels, "quadratic", "calibrated", 300, "spsa",
                             "spsa_gain_sequence", None, SPALL_SETTINGS, None, None, seed)
    first, repeated, other = run(3), run(3), run(4)
    history = np.asarray(first[1])
    assert np.all(history[:, -20:].mean(axis=1) < 0.8 * history[:, 0])
    assert np.array_equal(history, np.asarray(repeated[1]))
    assert all(np.array_equal(a, b) for a, b in zip(jax.tree_util.tree_leaves(first[0]),
                                                    jax.tree_util.tree_leaves(repeated[0])))
    assert not np.array_equal(history, np.asarray(other[1]))


def test_noisy_measured_training_and_physical_tomography():
    initial, data_points, labels = two_seed_problem("annuli", "hybrid", 1, 16)
    for method, rule, rate, settings, noise in (
            ("parameter_shift", "adam", 0.03, None, measurement_noise.MeasurementNoiseModel("gaussian_bloch", 0.05)),
            ("spsa", "adam", 0.03, SPALL_SETTINGS, measurement_noise.MeasurementNoiseModel("shots", 1000)),
            ("autodiff", "adam", 0.03, None, measurement_noise.MeasurementNoiseModel("gaussian_bloch", 0.05))):
        parameters, history, _ = train(initial, data_points, labels, "quadratic", "hybrid", 3, method, rule, rate,
                                       settings, noise, 8, 1)
        assert np.isfinite(np.asarray(history)).all(), method
        assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree_util.tree_leaves(parameters)), method
    states = data_reuploading.get_reuploading_output_states(random_encoding_parameters(2, 2),
                                                         jnp.asarray(np.random.default_rng(5).uniform(-1, 1, (50, 2))),
                                                         "quadratic")
    density_matrices = jnp.einsum("ni,nj->nij", states, jnp.conj(states))
    projected = jax.vmap(measurement_noise.get_projection_onto_density_matrices)(density_matrices)
    assert np.abs(projected - density_matrices).max() < 1e-12
    for kind, value in (("gaussian_bloch", 0.3), ("shots", 20)):
        measured = np.asarray(jax.vmap(lambda rho, key: measurement_noise.get_noisy_measured_density_matrix(
            rho, kind, value, key))(density_matrices, jax.random.split(jax.random.PRNGKey(0), 50)))
        assert np.linalg.eigvalsh(measured).min() > -1e-12
        assert np.allclose(np.trace(measured, axis1=1, axis2=2), 1.0)
        assert np.allclose(measured, np.conj(np.swapaxes(measured, 1, 2)))
        assert np.abs(measured - np.asarray(density_matrices)).max() > 1e-3
    with pytest.raises(ValueError, match="noise kind"):
        measurement_noise.check_measurement_noise_model(measurement_noise.MeasurementNoiseModel("poisson", 1.0))


def test_autodiff_reproduces_the_earlier_implementation_bit_for_bit():
    """The earlier train_classifiers_for_seeds was minimize_independent_runs on the cross entropy, full-batch Adam."""
    for readout_name in readouts.READOUT_NAMES:
        initial, data_points, labels = two_seed_problem("annuli", readout_name, 2, 40)
        parameters, history, _ = train(initial, data_points, labels, "quadratic", readout_name, 20, "autodiff",
                                       "adam", 0.03, None, None, None, 0)
        earlier = optimization.minimize_independent_runs(
            lambda p, x, y: classifier_training.get_training_loss(p, x, y, "quadratic", readout_name), initial,
            data_points, labels, steps=20, learning_rate=0.03)
        assert np.array_equal(np.asarray(history), np.asarray(earlier[1]))
        assert all(np.array_equal(a, b) for a, b in zip(jax.tree_util.tree_leaves(parameters),
                                                        jax.tree_util.tree_leaves(earlier[0])))


def test_measured_training_compiles_once():
    """A second call with other data, initial parameters, learning rate, noise level and key compiles nothing."""
    initial, data_points, labels = two_seed_problem("annuli", "calibrated", 2, 16)
    other_initial, other_points, other_labels = two_seed_problem("spirals", "calibrated", 2, 16)
    run = lambda start, points, point_labels, rate, sigma, seed: jax.block_until_ready(train(
        start, points, point_labels, "quadratic", "calibrated", 4, "parameter_shift", "adam", rate, None,
        measurement_noise.MeasurementNoiseModel("gaussian_bloch", sigma), None, seed)[:2])
    run(initial, data_points, labels, 0.03, 0.01, 0)
    with count_compilations() as compilations:
        run(other_initial, other_points, other_labels, 0.05, 0.02, 1)
    assert compilations[0] == 0


def test_training_options_are_checked():
    initial, data_points, labels = two_seed_problem("annuli", "calibrated", 1, 16)
    with pytest.raises(ValueError, match="update_rule"):
        train(initial, data_points, labels, "quadratic", "calibrated", 2, "spsa", "spsa", None, SPALL_SETTINGS, None,
              None, 0)
    with pytest.raises(ValueError, match="batch_size"):
        train(initial, data_points, labels, "quadratic", "calibrated", 2, "autodiff", "adam", 0.03, None, None, 17, 0)
    with pytest.raises(ValueError, match="key"):
        classifier_training.train_classifiers_for_seeds(initial, data_points, labels, "quadratic", "calibrated", 2,
                                                        "autodiff", "adam", 0.03, None, None, None, None)
