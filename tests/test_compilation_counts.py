"""Repeated trainings with new values of the same shapes compile nothing.

Every XLA compilation is counted through the monitoring event /jax/core/compile/backend_compile_duration. The ensemble
training receives the quadrature grid and the batched logistic readouts the inverse regularisation strength as
arguments of the cost, not as captured values, so a new grid or a search over C reuses the compiled program. Both
give the results of the earlier formulation with captured values.
"""
import contextlib

import jax
import jax.numpy as jnp
import numpy as np

from cerberjax.variational import optimization
from cerberqml.qrc import batched_readouts
from cerberqml.variational import angle_error_ensembles, classifier_training, loss_functions, readouts

COMPILE_EVENT = "/jax/core/compile/backend_compile_duration"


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


def test_ensemble_training_with_a_new_grid_compiles_nothing():
    initial = classifier_training.get_parameters_stacked_over_seeds(
        [classifier_training.prepare_initial_classifier_parameters(jax.random.PRNGKey(seed), 1, "calibrated", 2)
         for seed in (0, 1)])
    data_points = jax.random.uniform(jax.random.PRNGKey(3), (2, 10, 2), minval=-1, maxval=1)
    labels = jax.random.randint(jax.random.PRNGKey(4), (2, 10), 0, 3)
    grids = [angle_error_ensembles.get_angle_error_quadrature_grid(sigma, 0.0, 0.0, 0.0) for sigma in (0.05, 0.08)]
    train = lambda grid: jax.block_until_ready(angle_error_ensembles.train_ensemble_classifiers_for_seeds(
        initial, data_points, labels, "quadratic", "calibrated", grid[0], grid[1], 3, 0.03))
    first = train(grids[0])
    with count_compilations() as compilations:
        train(grids[1])
    assert compilations[0] == 0

    def captured_cost(parameters, seed_points, seed_labels):          # the earlier formulation
        density_matrices = angle_error_ensembles.get_ensemble_output_density_matrices(
            parameters["circuit"], seed_points, "quadratic", grids[0][0], grids[0][1])
        scores = readouts.get_density_class_scores(density_matrices, parameters["readout"], "calibrated")
        return loss_functions.get_cross_entropy(scores, seed_labels)

    earlier, _ = optimization.minimize_independent_runs(captured_cost, initial, data_points, labels, steps=3,
                                                        learning_rate=0.03)
    for ours, theirs in zip(jax.tree_util.tree_leaves(first), jax.tree_util.tree_leaves(earlier)):
        assert np.abs(np.asarray(ours) - np.asarray(theirs)).max() < 1e-12


def test_logistic_readouts_with_another_regularisation_compile_nothing():
    features = jax.random.normal(jax.random.PRNGKey(5), (3, 40, 6))
    labels = jax.random.randint(jax.random.PRNGKey(6), (3, 40), 0, 3)
    fit = lambda strength: jax.block_until_ready(batched_readouts.fit_logistic_readouts(features, labels, 3, strength,
                                                                                       20, 0.05))
    first, history = fit(1.0)
    with count_compilations() as compilations:
        fit(0.5)
    assert compilations[0] == 0
    mean, deviation = first["mean"], first["deviation"]
    standardized = (features - mean[:, None, :]) / deviation[:, None, :]
    earlier = optimization.minimize_independent_runs(
        lambda parameters, x, y: batched_readouts._evaluate_loss(parameters, x, y, 1.0),
        {"weights": jnp.zeros((3, 3, 6)), "intercepts": jnp.zeros((3, 3))}, standardized, labels, steps=20,
        learning_rate=0.05)
    assert np.abs(np.asarray(history) - np.asarray(earlier[1])).max() < 1e-12
    assert np.abs(np.asarray(first["weights"]) - np.asarray(earlier[0]["weights"])).max() < 1e-12
