"""
cerberqml.variational.readouts
==============================

Class scores computed from the measured output state of the qutrit.

Mathematics
-----------
After the circuit the output state rho (a state vector |psi> or a density matrix) is characterised by measurements.
The populations p_m = <m| rho |m>, m = +1, 0, -1, need fewer measurement settings than the full generalised Bloch vector
s_a = Tr(rho lambda_a), a = 1..8 (Gell-Mann matrices lambda_a). From the measured numbers three class scores z_c,
c = 0, 1, 2, are computed; the class probabilities are the softmax P(c | x) = exp(z_c) / sum_c' exp(z_c') and the
predicted class is argmax_c z_c.

    fixed       z_c = ln p_c                 class c is the sublevel with index c (class 0: m = +1, class 1: m = 0,
                                             class 2: m = -1); the populations are the class probabilities;
                                             no parameters
    calibrated  z_c = alpha_c p_c + beta_c   populations with a trained scale and offset per class (6 parameters)
    hybrid      z_c = sum_a W_ca s_a + b_c   linear map of the Bloch vector (3 x 8 + 3 = 27 parameters)

Conventions
-----------
States are arrays (..., 3) of state vectors or (..., 3, 3) of density matrices. Readout parameters are dictionaries of
arrays: {} for "fixed", {"alpha": (3,), "beta": (3,)} for "calibrated", {"W": (3, 8), "b": (3,)} for "hybrid".

Contents
--------
READOUT_NAMES
prepare_initial_readout_parameters(key, readout_name)             initial parameters
get_number_of_readout_parameters(readout_name)                    number of trained readout parameters
get_class_scores(states, readout_parameters, readout_name)        scores of state vectors
get_density_class_scores(density_matrices, readout_parameters, readout_name)   scores of density matrices
get_readout_measurements(flat_states, readout_name)               the measured numbers: populations or Bloch vector
get_class_scores_from_measurements(measurements, readout_parameters, readout_name)   scores of measured numbers
get_class_probabilities(class_scores)                             softmax

The last two separate the measurement from the classical readout, which the parameter-shift and SPSA training of
classifier_training needs: the shift rule holds for the measured numbers, and the readout and the loss are passed
by the chain rule.

Implementation notes
--------------------
The populations and the Bloch vector come from cerberjax.expectation_values, whose functions take exactly one state;
a batch is flattened to one leading axis and mapped with jax.vmap. A population can vanish exactly; inside ln p_c it is
clipped from below at 1e-12.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from cerberjax import configuration, expectation_values

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array

READOUT_NAMES: tuple[str, ...] = ("fixed", "calibrated", "hybrid")

_SMALLEST_POPULATION = 1e-12
"""Lower clip of the populations inside ln p_c (a population can vanish exactly; ln 0 would give -inf)."""


def prepare_initial_readout_parameters(key: Array, readout_name: str) -> dict:
    """Initial readout parameters.

    "fixed": {} (no parameters; the key is not used).
    "calibrated": alpha_c = 5, beta_c = 0 (a scale of 5 makes the initial softmax moderately sharp for populations in
    [0, 1]; the key is not used).
    "hybrid": W_ca ~ N(0, 0.1^2) drawn with `key`, shape (3, 8), and b_c = 0.

    Raises ValueError for an unknown readout name.
    """
    if readout_name == "fixed":
        return {}
    if readout_name == "calibrated":
        return {"alpha": jnp.full(3, 5.0), "beta": jnp.zeros(3)}
    if readout_name == "hybrid":
        return {"W": 0.1 * jax.random.normal(key, (3, 8)), "b": jnp.zeros(3)}
    raise ValueError(f"unknown readout {readout_name!r}; expected one of {READOUT_NAMES}")


def get_number_of_readout_parameters(readout_name: str) -> int:
    """Number of trained readout parameters: 0 (fixed), 6 (calibrated), 27 (hybrid)."""
    return {"fixed": 0, "calibrated": 6, "hybrid": 27}[readout_name]


def get_class_scores(states: Array, readout_parameters: dict, readout_name: str) -> Array:
    """Class scores z_c of output state vectors (formulas in the module header).

    Parameters
    ----------
    states : array (..., 3), state vectors |psi(x)>
    readout_parameters : dict, see prepare_initial_readout_parameters
    readout_name : "fixed", "calibrated" or "hybrid"

    Returns
    -------
    array (..., 3) real, scores z_0, z_1, z_2

    Implementation: the leading axes of `states` are flattened and the expectation values are mapped over the states
    with jax.vmap (get_populations computes |c_m|^2 directly from a state vector; get_bloch_vector forms |psi><psi| and
    contracts it with the Gell-Mann matrices).
    """
    batch_shape = states.shape[:-1]
    flat_states = states.reshape(-1, 3)                       # (number of states, 3)
    return _get_scores_of_flat_states(flat_states, batch_shape, readout_parameters, readout_name)


def get_density_class_scores(density_matrices: Array, readout_parameters: dict, readout_name: str) -> Array:
    """Class scores z_c of density matrices, p_m = rho_mm and s_a = Tr(rho lambda_a) (formulas in the module header).

    Parameters
    ----------
    density_matrices : array (..., 3, 3)
    readout_parameters : dict, see prepare_initial_readout_parameters
    readout_name : "fixed", "calibrated" or "hybrid"

    Returns
    -------
    array (..., 3) real
    """
    return _get_scores_of_flat_states(density_matrices.reshape(-1, 3, 3), density_matrices.shape[:-2],
                                      readout_parameters, readout_name)


def _get_scores_of_flat_states(flat_states: Array, batch_shape: tuple, readout_parameters: dict,
                               readout_name: str) -> Array:
    """Class scores of a flat batch of states, reshaped to batch_shape + (3,).

    flat_states is (n, 3) (state vectors) or (n, 3, 3) (density matrices); cerberjax.expectation_values tells the two
    apart by the number of axes of one state. The scores follow the formulas of the module header; an unknown readout
    name raises ValueError.
    """
    measurements = get_readout_measurements(flat_states, readout_name)
    return get_class_scores_from_measurements(measurements, readout_parameters, readout_name).reshape(
        batch_shape + (3,))


def get_readout_measurements(flat_states: Array, readout_name: str) -> Array:
    """The numbers a readout needs from a flat batch of states: the populations (n, 3) for "fixed" and "calibrated",
    the Bloch vector (n, 8) for "hybrid". flat_states is (n, 3) (state vectors) or (n, 3, 3) (density matrices).
    Raises ValueError for an unknown readout name."""
    if readout_name in ("fixed", "calibrated"):
        return jax.vmap(expectation_values.get_populations)(flat_states)
    if readout_name == "hybrid":
        return jax.vmap(expectation_values.get_bloch_vector)(flat_states)
    raise ValueError(f"unknown readout {readout_name!r}; expected one of {READOUT_NAMES}")


def get_class_scores_from_measurements(measurements: Array, readout_parameters: dict, readout_name: str) -> Array:
    """Class scores (n, 3) from measured numbers (get_readout_measurements), formulas in the module header.

    A classical function of the measurements and the readout parameters; jax.grad gives its exact derivatives with
    respect to both. Raises ValueError for an unknown readout name.
    """
    if readout_name == "fixed":
        return jnp.log(jnp.clip(measurements, _SMALLEST_POPULATION, None))
    if readout_name == "calibrated":
        return readout_parameters["alpha"] * measurements + readout_parameters["beta"]
    if readout_name == "hybrid":
        return measurements @ readout_parameters["W"].T + readout_parameters["b"]
    raise ValueError(f"unknown readout {readout_name!r}; expected one of {READOUT_NAMES}")


def get_class_probabilities(class_scores: Array) -> Array:
    """Softmax P(c | x) = exp(z_c) / sum_c' exp(z_c') over the last axis of class_scores (..., 3).

    For the fixed readout this returns the populations, since exp(ln p_c) = p_c and sum_c p_c = 1.
    """
    return jax.nn.softmax(class_scores, axis=-1)
