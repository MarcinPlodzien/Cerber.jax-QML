"""Tests of cerberqml.variational.open_system_classifier: unitary limit against the closed classifier, isotropic
relaxation leaves the fixed-readout prediction unchanged, and a short training run lowers the loss."""
import jax
import jax.numpy as jnp
import numpy as np

from cerberjax import configuration, lindblad_dynamics, operators, states
from cerberjax.variational import open_parametrized_circuits
from cerberqml import data_reuploading
from cerberqml.variational import classifier_training, loss_functions, open_system_classifier, readouts

TOLERANCE = 1e-10


def get_pulse_model(isotropic_rate, dephasing_rate):
    """Pulse model with isotropic relaxation and equal dephasing on the three axes (rates in s^-1)."""
    dissipator = open_parametrized_circuits.get_isotropic_relaxation_dissipator(3, isotropic_rate)
    if dephasing_rate:
        dissipator = dissipator + lindblad_dynamics.get_dissipator(
            [(operators.F_X, dephasing_rate), (operators.F_Y, dephasing_rate), (operators.F_Z, dephasing_rate)])
    return open_parametrized_circuits.prepare_pulse_model(jnp.zeros((3, 3), dtype=configuration.COMPLEX_DTYPE), dissipator, 3.0e4, 1.0e5, 0.0, 1.0, 1.0, 0.0, 0.0)


def test_unitary_limit_equals_closed_states():
    """Without relaxation the density matrices equal the projectors of the closed re-uploading states."""
    parameters = data_reuploading.prepare_initial_encoding_parameters(jax.random.PRNGKey(0), 3, 2, 4)
    points = jax.random.uniform(jax.random.PRNGKey(1), (5, 2), minval=-1, maxval=1)
    closed = data_reuploading.get_reuploading_output_states(parameters, points, "quadratic")
    opened = open_system_classifier.get_open_output_density_matrices(parameters, points, "quadratic",
                                                                     get_pulse_model(0.0, 0.0), None,
                                                                     "matrix_exponential", 1)
    assert np.allclose(opened, jax.vmap(states.get_density_matrix)(closed), atol=TOLERANCE)


def test_isotropic_relaxation_keeps_fixed_readout_prediction():
    """Uniform contraction of the populations towards 1/3 leaves the largest population, hence the prediction."""
    parameters = data_reuploading.prepare_initial_encoding_parameters(jax.random.PRNGKey(2), 4, 2, 4)
    points = jax.random.uniform(jax.random.PRNGKey(3), (50, 2), minval=-1, maxval=1)
    closed = open_system_classifier.get_open_output_density_matrices(parameters, points, "quadratic",
                                                                     get_pulse_model(0.0, 0.0), None,
                                                                     "matrix_exponential", 1)
    relaxed = open_system_classifier.get_open_output_density_matrices(parameters, points, "quadratic",
                                                                      get_pulse_model(200.0, 0.0), None,
                                                                      "dyson_expansion", 2)
    closed_classes = jnp.argmax(jnp.real(jnp.diagonal(closed, axis1=1, axis2=2)), axis=1)
    relaxed_classes = jnp.argmax(jnp.real(jnp.diagonal(relaxed, axis1=1, axis2=2)), axis=1)
    assert np.array_equal(closed_classes, relaxed_classes)


def test_training_lowers_loss():
    """Thirty Adam steps with relaxation and dephasing lower the cross entropy of one seed."""
    key = jax.random.PRNGKey(4)
    points = jax.random.uniform(key, (1, 40, 2), minval=-1, maxval=1)
    labels = (points[..., 0] > 0).astype(jnp.int32) + (points[..., 1] > 0.3).astype(jnp.int32)
    initial = classifier_training.get_parameters_stacked_over_seeds(
        [classifier_training.prepare_initial_classifier_parameters(key, 2, "calibrated", 2)])
    model = get_pulse_model(14.84, 6.0)

    def loss(parameters):
        density = open_system_classifier.get_open_output_density_matrices(parameters["circuit"], points[0],
                                                                          "quadratic", model, None, "dyson_expansion", 1)
        scores = readouts.get_density_class_scores(density, parameters["readout"], "calibrated")
        return loss_functions.get_cross_entropy(scores, labels[0])

    trained = open_system_classifier.train_open_classifiers_for_seeds(initial, points, labels, "quadratic",
                                                                      "calibrated", model, "dyson_expansion", 1, 30, 0.05)
    assert loss(classifier_training.get_seed_parameters(trained, 0)) < loss(
        classifier_training.get_seed_parameters(initial, 0))
