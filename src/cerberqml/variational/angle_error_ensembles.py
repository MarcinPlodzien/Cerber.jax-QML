"""
cerberqml.variational.angle_error_ensembles
===========================================

The re-uploading classifier averaged over static systematic errors of the pulse angles, and its accuracy under
additive Gaussian noise on the measured Bloch vector.

Angle-error model
-----------------
Two relative errors, epsilon_r for the rotations and epsilon_q for the quadratic gates, are the same for every pulse
of a circuit and constant during a run, but unknown. With them a pulse with nominal angle phi_lp(x) (data_reuploading)
acts with the angle

    phi_lp(x) (1 + epsilon_r)        for a rotation exp(-i phi F_k), k = x, y, z,
    phi_lp(x) (1 + epsilon_q)^2      for the quadratic gate exp(-i phi F_y^2),

the quadratic angle being taken second order in its relative error (the model, not derived here). The errors
are independent Gaussian variables, epsilon_r ~ N(mu_r, sigma_r^2) and epsilon_q ~ N(mu_q, sigma_q^2). The classifier
sees the
ensemble-averaged output state

    rho(x) = E[ |psi_epsilon(x)><psi_epsilon(x)| ] = sum_k w_k |psi_{epsilon_k}(x)><psi_{epsilon_k}(x)| ,

where (epsilon_k, w_k) is the product Gauss-Hermite rule with 5 nodes for each error of non-zero standard deviation
and a single node at the mean otherwise (exact for every polynomial in epsilon of degree up to 9 per error). The
readout acts on rho(x) through p_m = rho_mm and s_a = Tr(rho lambda_a) (readouts.get_density_class_scores).

Readout noise
-------------
The noisy accuracy adds independent Gaussian noise of standard deviation sigma to each Bloch component,
rho -> rho + (1/2) sum_a sigma xi_a lambda_a, xi_a ~ N(0, 1), so that s_a -> s_a + sigma xi_a, before the readout
(cerberqml.measurement_noise.add_gaussian_noise_to_bloch_components, without the projection that the training with
measured gradients applies).

Conventions
-----------
Quadrature nodes are arrays (number_of_nodes, 2) with columns (epsilon_r, epsilon_q); weights are arrays
(number_of_nodes,) summing to 1. Encoding parameters are arrays (L, 4, 1 + D); layers are keys of
parametrized_circuits.STANDARD_LAYERS; a generator name ending in "2" (F_y^2) marks a quadratic pulse.

Contents
--------
get_angle_error_quadrature_grid(rotation_error_standard_deviation, quadratic_error_standard_deviation,
                                rotation_error_mean, quadratic_error_mean)
get_ensemble_output_density_matrices(encoding_parameters, data_points, layer_name, quadrature_nodes,
                                     quadrature_weights)
get_compiled_ensemble_density_function(layer_name)       the same, compiled and vectorised over seeds
train_ensemble_classifiers_for_seeds(initial_parameters, data_points, labels, layer_name, readout_name,
                                     quadrature_nodes, quadrature_weights, steps, learning_rate)
get_compiled_noisy_accuracy_function(readout_name)       accuracy with Bloch-vector noise, vectorised over seeds

Implementation notes
--------------------
The ensemble average is cerberjax.ensemble_averaging.get_ensemble_average (jax.vmap over the nodes, then a contraction
with the weights). The compiled functions are cached with functools.lru_cache per layer or readout name, so that each
is traced once per name and compiled once per array shape.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Callable

import jax
import jax.numpy as jnp

from cerberjax import configuration, ensemble_averaging, states
from cerberjax.variational import optimization, parametrized_circuits
from cerberqml import data_reuploading, measurement_noise
from cerberqml.variational import loss_functions, readouts

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array


def get_angle_error_quadrature_grid(rotation_error_standard_deviation: float,
                                    quadratic_error_standard_deviation: float, rotation_error_mean: float,
                                    quadratic_error_mean: float) -> tuple[Array, Array]:
    """Gauss-Hermite quadrature nodes and weights for the relative angle errors (epsilon_r, epsilon_q).

    epsilon_r ~ N(mu_r, sigma_r^2) and epsilon_q ~ N(mu_q, sigma_q^2) are independent; each gets 5 nodes if its
    standard deviation is non-zero and 1 node (at the mean, weight 1) if it is zero. The nodes are the product grid
    of cerberjax.ensemble_averaging.get_gauss_hermite_grid shifted by the means.

    Parameters
    ----------
    rotation_error_standard_deviation : sigma_r (a Python number: it decides the number of nodes)
    quadratic_error_standard_deviation : sigma_q (a Python number)
    rotation_error_mean : mu_r
    quadratic_error_mean : mu_q

    Returns
    -------
    nodes (n_r n_q, 2) with columns (epsilon_r, epsilon_q), and weights (n_r n_q,) summing to 1.
    """
    nodes, weights = ensemble_averaging.get_gauss_hermite_grid(
        5 if rotation_error_standard_deviation else 1, rotation_error_standard_deviation,
        5 if quadratic_error_standard_deviation else 1, quadratic_error_standard_deviation)
    return nodes + jnp.array([rotation_error_mean, quadratic_error_mean]), weights


def get_ensemble_output_density_matrices(encoding_parameters: Array, data_points: Array, layer_name: str,
                                         quadrature_nodes: Array, quadrature_weights: Array) -> Array:
    """Ensemble-averaged output states rho(x) = sum_k w_k |psi_{epsilon_k}(x)><psi_{epsilon_k}(x)|.

    Rotation angles are multiplied by 1 + epsilon_r, quadratic angles by (1 + epsilon_q)^2 (module header).

    Parameters
    ----------
    encoding_parameters : array (L, P, 1 + D)
    data_points : array (n, D)
    layer_name : key of parametrized_circuits.STANDARD_LAYERS (static)
    quadrature_nodes : array (number_of_nodes, 2), columns (epsilon_r, epsilon_q)
    quadrature_weights : array (number_of_nodes,)

    Returns
    -------
    array (n, 3, 3) complex, one density matrix per data point

    Implementation: the nominal angles (n, L, P) are computed once; for each node they are rescaled pulse by pulse,
    the circuits are evaluated with jax.vmap over the data points, and the projectors are averaged with the weights.
    """
    layer = parametrized_circuits.STANDARD_LAYERS[layer_name]
    quadratic_pulses = jnp.array([name.endswith("2") for name in layer])
    angles = data_reuploading.get_pulse_angles(encoding_parameters, data_points)

    def get_density_matrices_at_node(node):
        """Projectors |psi><psi| (n, 3, 3) of all data points for one node (epsilon_r, epsilon_q)."""
        angle_factor = jnp.where(quadratic_pulses, (1 + node[1]) ** 2, 1 + node[0])
        vectors = jax.vmap(lambda angle: parametrized_circuits.get_circuit_output_state(
            angle * angle_factor, layer, None))(angles)
        return jax.vmap(states.get_density_matrix)(vectors)

    return ensemble_averaging.get_ensemble_average(get_density_matrices_at_node, quadrature_nodes, quadrature_weights)


@lru_cache(maxsize=None)
def get_compiled_ensemble_density_function(layer_name: str) -> Callable:
    """Compiled get_ensemble_output_density_matrices for one layer, vectorised over a leading seed axis.

    The returned function maps (encoding_parameters (S, L, P, 1 + D), data_points (S, n, D), quadrature_nodes,
    quadrature_weights) to density matrices (S, n, 3, 3); the nodes and weights are shared by all seeds.

    Implementation: jax.jit(jax.vmap(..., in_axes=(0, 0, None, None))), cached per layer name.
    """
    return jax.jit(jax.vmap(
        lambda encoding_parameters, data_points, quadrature_nodes, quadrature_weights:
        get_ensemble_output_density_matrices(encoding_parameters, data_points, layer_name, quadrature_nodes,
                                             quadrature_weights),
        in_axes=(0, 0, None, None)))


def train_ensemble_classifiers_for_seeds(initial_parameters: dict, data_points: Array, labels: Array,
                                         layer_name: str, readout_name: str, quadrature_nodes: Array,
                                         quadrature_weights: Array, steps: int, learning_rate: float) -> dict:
    """Train one classifier per seed on the ensemble-averaged states by full-batch Adam on the cross entropy.

    The cost is C = -(1/M) sum_i ln P(y_i | rho(x_i)), with the readout applied to the averaged density matrix
    rho(x_i) of get_ensemble_output_density_matrices.

    Parameters
    ----------
    initial_parameters : classifier parameters {"circuit", "readout"} with leading seed axis S
    data_points : array (S, M, D)
    labels : array (S, M)
    layer_name, readout_name : model structure (static)
    quadrature_nodes, quadrature_weights : see get_angle_error_quadrature_grid
    steps : number of Adam steps
    learning_rate : Adam learning rate

    Returns
    -------
    trained parameters with leading seed axis (the loss history is discarded)

    Implementation: cerberjax.variational.optimization.minimize_independent_runs, vectorised over seeds. The nodes and
    weights are arguments of the cost (repeated for every seed), not values it captures, so that a new grid of the same
    size reuses the compiled program.
    """
    def cost(parameters, seed_data_points, seed_labels, nodes, weights):
        """Cross entropy of one seed's classifier on its ensemble-averaged density matrices."""
        density_matrices = get_ensemble_output_density_matrices(parameters["circuit"], seed_data_points, layer_name,
                                                                nodes, weights)
        scores = readouts.get_density_class_scores(density_matrices, parameters["readout"], readout_name)
        return loss_functions.get_cross_entropy(scores, seed_labels)

    number_of_seeds = data_points.shape[0]
    seed_nodes = jnp.broadcast_to(quadrature_nodes, (number_of_seeds,) + jnp.shape(quadrature_nodes))
    seed_weights = jnp.broadcast_to(quadrature_weights, (number_of_seeds,) + jnp.shape(quadrature_weights))
    trained, _ = optimization.minimize_independent_runs(
        cost, initial_parameters, data_points, labels, seed_nodes, seed_weights, steps=steps,
        learning_rate=learning_rate)
    return trained


@lru_cache(maxsize=None)
def get_compiled_noisy_accuracy_function(readout_name: str) -> Callable:
    """Compiled accuracy with Gaussian noise on the measured Bloch vector, vectorised over a leading seed axis.

    The returned function maps (parameters (seed axis S), density_matrices (S, M, 3, 3), labels (S, M),
    noise_standard_deviation (scalar), keys (S,) JAX keys) to accuracies (S,). Each density matrix is replaced by
    rho + (1/2) sum_a sigma xi_a lambda_a, xi_a ~ N(0, 1) drawn with the seed's key, before the readout; sigma = 0
    gives the noise-free accuracy. Paired comparisons can reuse the same keys for different models.

    Implementation: jax.jit(jax.vmap(..., in_axes=(0, 0, 0, None, 0))), cached per readout name.
    """
    def accuracy(parameters, density_matrices, labels, noise_standard_deviation, key):
        """Accuracy of one seed's readout on its density matrices with Gaussian Bloch-vector noise."""
        measured = measurement_noise.add_gaussian_noise_to_bloch_components(density_matrices,
                                                                           noise_standard_deviation, key)
        scores = readouts.get_density_class_scores(measured, parameters["readout"], readout_name)
        return loss_functions.get_accuracy(scores, labels)

    return jax.jit(jax.vmap(accuracy, in_axes=(0, 0, 0, None, 0)))
