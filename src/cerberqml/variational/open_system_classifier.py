"""
cerberqml.variational.open_system_classifier
============================================

The re-uploading classifier when every pulse lasts a finite time and the qutrit relaxes during the circuit.

Model
-----
The pulse angles phi_lp(x) = theta_lp0 + sum_d theta_lpd x_d (data_reuploading) are realized by the pulse model of
cerberjax.variational.open_parametrized_circuits: rotations at a fixed duration pi / Omega_max with an amplitude
that encodes the angle, quadratic gates at a fixed strength kappa with a duration that encodes the angle, and a
background Hamiltonian and dissipator acting throughout. The classifier reads the output density matrix

    rho(x) = S_LP(phi_LP(x)) ... S_11(phi_11(x)) [ rho_0 ],      rho_0 = |m=+1><m=+1| unless given,

through p_m = rho_mm and s_a = Tr(rho lambda_a) (readouts.get_density_class_scores). Training minimizes the cross
entropy on rho(x), so that the circuit and readout adapt to the relaxation of the model.

Conventions
-----------
Encoding parameters (L, P, 1 + D); layers are keys of parametrized_circuits.STANDARD_LAYERS; the pulse model is the
dict of open_parametrized_circuits.prepare_pulse_model, shared by all seeds and data points.

Contents
--------
get_open_output_density_matrices(encoding_parameters, data_points, layer_name, pulse_model, initial_density_matrix,
                                 integration_method, number_of_substeps)
get_compiled_open_density_function(layer_name, integration_method, number_of_substeps)       the same, compiled and vectorised over seeds
train_open_classifiers_for_seeds(initial_parameters, data_points, labels, layer_name, readout_name, pulse_model,
                                 integration_method, number_of_substeps, steps, learning_rate)
get_circuit_durations(encoding_parameters, data_points, layer_name, pulse_model)   duration of every circuit

Implementation notes
--------------------
The density matrices of a batch are computed with jax.vmap over the data points of
open_parametrized_circuits.get_open_circuit_output_density_matrix. Each pulse costs one 9 x 9 matrix exponential, so
a circuit of depth L costs 4 L exponentials per data point. The compiled function is cached per layer name.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Callable

import jax
import jax.numpy as jnp

from cerberjax import configuration
from cerberjax.variational import open_parametrized_circuits, optimization, parametrized_circuits
from cerberqml import data_reuploading
from cerberqml.variational import loss_functions, readouts

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array


def get_open_output_density_matrices(encoding_parameters: Array, data_points: Array, layer_name: str,
                                     pulse_model: dict, initial_density_matrix: Array | None,
                                     integration_method: str, number_of_substeps: int) -> Array:
    """Output density matrices rho(x) (n, 3, 3) of the re-uploading circuit with relaxation during every pulse.

    Parameters
    ----------
    encoding_parameters : array (L, P, 1 + D)
    data_points : array (n, D)
    layer_name : key of parametrized_circuits.STANDARD_LAYERS (static)
    pulse_model : dict of open_parametrized_circuits.prepare_pulse_model
    initial_density_matrix : (3, 3), or None for |m=+1><m=+1|
    integration_method, number_of_substeps : see open_parametrized_circuits (static)
    """
    layer = parametrized_circuits.STANDARD_LAYERS[layer_name]
    angles = data_reuploading.get_pulse_angles(encoding_parameters, data_points)     # (n, L, P)
    return jax.vmap(lambda point_angles: open_parametrized_circuits.get_open_circuit_output_density_matrix(
        point_angles, layer, initial_density_matrix, pulse_model, integration_method, number_of_substeps))(angles)


@lru_cache(maxsize=None)
def get_compiled_open_density_function(layer_name: str, integration_method: str, number_of_substeps: int) -> Callable:
    """Compiled get_open_output_density_matrices for one layer (initial state |m=+1>), vectorised over seeds.

    The returned function maps (encoding_parameters (S, L, P, 1 + D), data_points (S, n, D), pulse_model) to density
    matrices (S, n, 3, 3); the pulse model is shared by all seeds.
    """
    return jax.jit(jax.vmap(
        lambda encoding_parameters, data_points, pulse_model:
        get_open_output_density_matrices(encoding_parameters, data_points, layer_name, pulse_model, None,
                                         integration_method, number_of_substeps),
        in_axes=(0, 0, None)))


def train_open_classifiers_for_seeds(initial_parameters: dict, data_points: Array, labels: Array, layer_name: str,
                                     readout_name: str, pulse_model: dict, integration_method: str,
                                     number_of_substeps: int, steps: int, learning_rate: float) -> dict:
    """Train one classifier per seed on the relaxed output states by full-batch Adam on the cross entropy.

    Parameters
    ----------
    initial_parameters : classifier parameters {"circuit", "readout"} with leading seed axis S
    data_points : array (S, M, D)
    labels : array (S, M)
    layer_name, readout_name : model structure (static)
    pulse_model : dict of open_parametrized_circuits.prepare_pulse_model
    integration_method, number_of_substeps : see open_parametrized_circuits (static)
    steps, learning_rate : Adam settings

    Returns
    -------
    trained parameters with leading seed axis (the loss history is discarded)
    """
    def cost(parameters, seed_data_points, seed_labels):
        """Cross entropy of one seed's classifier on its relaxed output density matrices."""
        density_matrices = get_open_output_density_matrices(parameters["circuit"], seed_data_points, layer_name,
                                                            pulse_model, None, integration_method,
                                                            number_of_substeps)
        scores = readouts.get_density_class_scores(density_matrices, parameters["readout"], readout_name)
        return loss_functions.get_cross_entropy(scores, seed_labels)

    trained, _ = optimization.minimize_independent_runs(
        cost, initial_parameters, data_points, labels, steps=steps, learning_rate=learning_rate)
    return trained


def get_circuit_durations(encoding_parameters: Array, data_points: Array, layer_name: str,
                          pulse_model: dict) -> Array:
    """Duration (n,) of the circuit for every data point (rotations fixed, quadratic pulses angle dependent)."""
    layer = parametrized_circuits.STANDARD_LAYERS[layer_name]
    angles = data_reuploading.get_pulse_angles(encoding_parameters, data_points)
    return jax.vmap(lambda point_angles: open_parametrized_circuits.get_circuit_duration(
        point_angles, layer, pulse_model))(angles)
