"""
cerberqml.qrc.batched_readouts
==============================

Multinomial logistic readouts for many reservoirs at once, trained with the compiled and vectorised optimiser of
Cerber.jax (cerberjax.variational.optimization.minimize_independent_runs).

Mathematics
-----------
For reservoir s with training features S^(s) (n x F) and labels y^(s), the features are standardised with the
training mean and standard deviation, and the readout z_c = sum_a W_ca S_a + b_c minimises

    L(W, b) / n = -(1/n) sum_i ln softmax(z(S_i))_{y_i} + |W|^2 / (2 C n),

the loss of linear_readouts.LogisticReadout (scikit-learn convention, intercepts not penalised) divided by n. The
loss is convex, so Adam from zero weights approaches the same minimum as L-BFGS.

Conventions
-----------
Arrays carry a leading reservoir axis S: features (S, n, F), labels (S, n) integer. All reservoirs share the number
of classes, C, the number of steps and the learning rate.

Contents
--------
fit_logistic_readouts(training_features, training_labels, number_of_classes, inverse_regularisation_strength,
                      steps, learning_rate)                 readouts of all reservoirs and their loss histories
get_predicted_classes(readouts, features)                   (S, m) predicted classes
get_accuracies(readouts, features, labels)                  (S,) accuracies
fit_ridge_readouts(training_features, training_targets, ridge_penalty)   ridge regression of all reservoirs at once
get_ridge_predictions(readouts, features)                   (S, m) predictions of the ridge readouts

Ridge regression (real targets) minimises sum_i (z_i - S_i w - w_0)^2 + lambda |w|^2 per reservoir; its minimum is
w = (S_c^T S_c + lambda I)^(-1) S_c^T z_c with column-centred S_c, z_c, and w_0 = mean(z) - mean(S) w, as in
linear_readouts.fit_ridge_regression.

Implementation notes
--------------------
The ridge solutions of all reservoirs are one batched jnp.linalg.solve. minimize_independent_runs runs Adam inside jax.lax.scan and vectorises the runs with jax.vmap over the reservoir axis,
so all readouts are trained in one compiled computation.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from cerberjax import configuration
from cerberjax.variational import optimization

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array


def _get_standardization(training_features: Array) -> tuple[Array, Array]:
    """Training mean and standard deviation per column, (S, F) each; constant columns get the deviation 1."""
    mean, deviation = training_features.mean(1), training_features.std(1)
    return mean, jnp.where(deviation > 0, deviation, 1.0)


def _evaluate_loss(parameters: dict, standardized_features: Array, labels: Array,
                   inverse_regularisation_strength: float) -> Array:
    """Mean cross entropy plus |W|^2 / (2 C n) for one reservoir; parameters {"weights" (K, F), "intercepts" (K,)}."""
    scores = standardized_features @ parameters["weights"].T + parameters["intercepts"]
    log_probabilities = jax.nn.log_softmax(scores, axis=-1)
    cross_entropy = -jnp.mean(jnp.take_along_axis(log_probabilities, labels[:, None], axis=1))
    penalty = jnp.sum(parameters["weights"] ** 2) / (2 * inverse_regularisation_strength * labels.shape[0])
    return cross_entropy + penalty


def fit_logistic_readouts(training_features: Array, training_labels: Array, number_of_classes: int,
                          inverse_regularisation_strength: float, steps: int, learning_rate: float) -> tuple[dict, Array]:
    """Train one logistic readout per reservoir.

    Parameters
    ----------
    training_features : (S, n, F)
    training_labels : (S, n) integer
    number_of_classes : K
    inverse_regularisation_strength : C (shared)
    steps, learning_rate : Adam settings

    Returns
    -------
    readouts : {"mean" (S, F), "deviation" (S, F), "weights" (S, K, F), "intercepts" (S, K)}
    loss_history : (S, steps), the loss L / n before every step
    """
    training_features = jnp.asarray(training_features)
    mean, deviation = _get_standardization(training_features)
    standardized = (training_features - mean[:, None, :]) / deviation[:, None, :]
    number_of_reservoirs, _, number_of_features = training_features.shape
    initial_parameters = {"weights": jnp.zeros((number_of_reservoirs, number_of_classes, number_of_features)),
                          "intercepts": jnp.zeros((number_of_reservoirs, number_of_classes))}
    # C is an argument (one copy per reservoir), not a captured value: a search over C compiles once
    strengths = jnp.broadcast_to(jnp.asarray(inverse_regularisation_strength, dtype=standardized.dtype),
                                 (number_of_reservoirs,))
    parameters, loss_history = optimization.minimize_independent_runs(
        _evaluate_loss, initial_parameters, standardized, jnp.asarray(training_labels), strengths, steps=steps,
        learning_rate=learning_rate)
    return dict(mean=mean, deviation=deviation, **parameters), loss_history


@jax.jit
def get_predicted_classes(readouts: dict, features: Array) -> Array:
    """Predicted classes argmax_c z_c for features (S, m, F); returns (S, m)."""
    standardized = (features - readouts["mean"][:, None, :]) / readouts["deviation"][:, None, :]
    scores = jnp.einsum("smf,skf->smk", standardized, readouts["weights"]) + readouts["intercepts"][:, None, :]
    return jnp.argmax(scores, axis=-1)


def get_accuracies(readouts: dict, features: Array, labels: Array) -> Array:
    """Accuracy of every reservoir, (S,), for features (S, m, F) and labels (S, m)."""
    return jnp.mean(get_predicted_classes(readouts, jnp.asarray(features)) == jnp.asarray(labels), axis=1)


@jax.jit
def fit_ridge_readouts(training_features: Array, training_targets: Array, ridge_penalty: float) -> dict:
    """Ridge readouts of all reservoirs: features (S, n, F), targets (S, n); returns {"weights" (S, F), "offsets" (S,)}."""
    feature_mean, target_mean = training_features.mean(1), training_targets.mean(1)
    centred = training_features - feature_mean[:, None, :]
    matrix = jnp.einsum("snf,sng->sfg", centred, centred) + ridge_penalty * jnp.eye(training_features.shape[-1])
    right_side = jnp.einsum("snf,sn->sf", centred, training_targets - target_mean[:, None])
    weights = jnp.linalg.solve(matrix, right_side[..., None])[..., 0]
    return {"weights": weights, "offsets": target_mean - jnp.einsum("sf,sf->s", feature_mean, weights)}


@jax.jit
def get_ridge_predictions(readouts: dict, features: Array) -> Array:
    """Predictions S_i w + w_0 of the ridge readouts for features (S, m, F); returns (S, m)."""
    return jnp.einsum("smf,sf->sm", features, readouts["weights"]) + readouts["offsets"][:, None]
