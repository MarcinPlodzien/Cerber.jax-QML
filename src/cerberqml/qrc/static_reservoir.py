"""
cerberqml.qrc.static_reservoir
==============================

Protocol A: a static quantum reservoir on the qutrit. Each data point is sent through K fixed random re-uploading
pulse sequences, one run per sequence; the measured quantities of all runs form the feature vector on which a linear
readout is trained.

Mathematics
-----------
Run k (k = 0, ..., K-1) prepares |m=+1> and applies L layers of the pulses of `layer`, usually
(F_x, F_z, F_x, F_y^2): rotations about x, z, x and the quadratic gate. Pulse p of layer l has the angle

    phi^(k)_lp(x) = b^(k)_lp + s sum_d a^(k)_lpd x_d ,

so the data enter every pulse of every layer (re-uploading). The offsets b ~ U[-pi, pi] and the input weights
a ~ N(0, 1) are drawn once and never changed; the scale s > 0 is a single number common to all pulses. At the end of
the run the spin moments of the output state are evaluated (cerberjax.expectation_values.get_spin_moments: the three
first moments <F_a> and the five second moments <F_z^2> - 2/3, <F_x^2 - F_y^2>, (1/2)<{F_a, F_b}>, a < b). The readout
uses a selection of them:

    "complete"      all eight spin moments                                     -> 8 features per sequence, N = 8K
    "populations"   the two q = 0 moments <F_z>, <F_z^2> - 2/3                 -> 2 features per sequence, N = 2K
                    (equivalent to p_{+1} - p_{-1} = <F_z> and p_0 = 1 - <F_z^2> up to a linear map)

Only the readout z_c = sum_a W_ca f_a + b_c is trained (linear_readouts.LogisticReadout); the pulse parameters are
never changed. The scale s and the readout regularisation are selected on a validation split of the training set.

Conventions
-----------
Sequence k of the reservoir with index `seed` uses the JAX key PRNGKey(1000 seed + k), split into one key for the
offsets and one for the input weights. Sequence k does not depend on K, so a reservoir with K sequences consists of
the first K sequences of any larger reservoir with the same seed. Features are ordered sequence by sequence:
(f^(0)_1, ..., f^(0)_8, f^(1)_1, ...). Pure states and ideal gates; no relaxation, no measurement noise.

Contents
--------
FEATURE_KINDS, FEATURES_PER_SEQUENCE, POPULATION_MOMENT_INDICES
StaticReservoir                                   offsets (K, L, P), input weights (K, L, P, D), layer
draw_random_reservoir(seed, number_of_sequences, depth, layer, input_dimension)
get_first_sequences(reservoir, number_of_sequences)
get_pulse_angles(reservoir, scale, data_point)    angles phi^(k)_lp(x), shape (K, L, P)
get_output_states(reservoir, scale, inputs)       final state vectors, shape (n, K, 3)
get_features_from_states(state_vectors, feature_kind)       feature matrix (n, N) from output states
get_reservoir_features(reservoir, scale, inputs, feature_kind)
evaluate_with_validated_hyperparameters(features_by_scale, training_labels, test_labels,
                                        inverse_regularisation_strengths, validation_fraction, record_scan)

Implementation notes
--------------------
The output states are computed by one compiled function per layer (jax.jit of a double jax.vmap over sequences and
data points), cached with functools.lru_cache; array shapes that recur reuse the compiled code.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Callable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from cerberjax import configuration, expectation_values
from cerberjax.variational import parametrized_circuits
from cerberqml import data_reuploading

from . import linear_readouts

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array

FEATURE_KINDS: tuple[str, str] = ("complete", "populations")
FEATURES_PER_SEQUENCE: dict[str, int] = {"complete": 8, "populations": 2}
POPULATION_MOMENT_INDICES = (2, 3)
"""Positions of <F_z> and <F_z^2> - 2/3 in the spin-moment vector."""


class StaticReservoir(NamedTuple):
    """The fixed random parameters of a static reservoir.

    offsets        b^(k)_lp, array (K, L, P)
    input_weights  a^(k)_lpd, array (K, L, P, D)
    layer          tuple of P generator names (e.g. parametrized_circuits.STANDARD_LAYERS["quadratic"])
    """
    offsets: Array
    input_weights: Array
    layer: tuple[str, ...]

    @property
    def number_of_sequences(self) -> int:
        """Number K of sequences."""
        return int(self.offsets.shape[0])

    @property
    def depth(self) -> int:
        """Number L of layers per sequence."""
        return int(self.offsets.shape[1])


def draw_random_reservoir(seed: int, number_of_sequences: int, depth: int, layer: Sequence[str],
                          input_dimension: int) -> StaticReservoir:
    """Draw the K = number_of_sequences fixed random sequences of the reservoir with index `seed`.

    Offsets b^(k)_lp ~ U[-pi, pi] and input weights a^(k)_lpd ~ N(0, 1), for k = 0..K-1, l = 0..L-1, p = 0..P-1,
    d = 1..D with L = depth, P = len(layer), D = input_dimension.

    Returns a StaticReservoir with offsets (K, L, P) and input_weights (K, L, P, D).

    Implementation: sequence k uses jax.random.PRNGKey(1000 seed + k), split into two keys; the offsets are drawn
    with shape (L, P, 1) and squeezed. Replacing the layer by another of the same
    length (e.g. STANDARD_LAYERS["rotations"]) keeps all random numbers unchanged.
    """
    number_of_pulses = len(layer)
    offsets, input_weights = [], []
    for sequence_index in range(number_of_sequences):
        offset_key, weight_key = jax.random.split(jax.random.PRNGKey(1000 * seed + sequence_index))
        offsets.append(jax.random.uniform(offset_key, (depth, number_of_pulses, 1), minval=-jnp.pi,
                                          maxval=jnp.pi)[..., 0])
        input_weights.append(jax.random.normal(weight_key, (depth, number_of_pulses, input_dimension)))
    return StaticReservoir(jnp.stack(offsets), jnp.stack(input_weights), tuple(layer))


def get_first_sequences(reservoir: StaticReservoir, number_of_sequences: int) -> StaticReservoir:
    """The reservoir made of the first `number_of_sequences` sequences of `reservoir` (same random numbers)."""
    return StaticReservoir(reservoir.offsets[:number_of_sequences], reservoir.input_weights[:number_of_sequences],
                           reservoir.layer)


def get_pulse_angles(reservoir: StaticReservoir, scale: float, data_point: Array) -> Array:
    """Pulse angles phi^(k)_lp(x) = b^(k)_lp + s sum_d a^(k)_lpd x_d for one data point x (shape (D,)).

    Returns an array of shape (K, L, P). This is the only place where the data enter the circuit.
    """
    return data_reuploading.get_affine_pulse_angles(reservoir.offsets, reservoir.input_weights, scale, data_point)


@lru_cache(maxsize=None)
def _get_compiled_output_state_function(layer: tuple[str, ...]) -> Callable:
    """Compiled map (offsets, input_weights, scale, inputs) -> states (n, K, 3) for a fixed layer.

    Implementation: parametrized_circuits.get_circuit_output_state evaluates one sequence for one data point; it is
    vectorised with jax.vmap over the K sequences (inner) and over the n data points (outer) and compiled once per
    layer (the layer is a static Python tuple, hence the cache keyed by it). Array shapes that recur (same n, K, L)
    reuse the compiled code.
    """
    def get_state_of_one_point_and_one_sequence(offsets, input_weights, scale, data_point):
        """Output state vector (3,) of one sequence (offsets (L, P), weights (L, P, D)) for one data point (D,)."""
        angles = data_reuploading.get_affine_pulse_angles(offsets, input_weights, scale, data_point)
        return parametrized_circuits.get_circuit_output_state(angles, layer, None)   # None: |m=+1> through L layers

    over_sequences = jax.vmap(get_state_of_one_point_and_one_sequence, in_axes=(0, 0, None, None))
    over_points = jax.vmap(over_sequences, in_axes=(None, None, None, 0))
    return jax.jit(over_points)


def get_output_states(reservoir: StaticReservoir, scale: float, inputs: Array) -> Array:
    """Final state vectors |psi^(k)(x_i)> of all sequences for all data points.

    Parameters
    ----------
    reservoir : StaticReservoir
    scale : the input scale s
    inputs : array (n, D) of data points

    Returns
    -------
    array (n, K, 3) complex

    Implementation: the scale and the inputs are converted to the configured real dtype, then the cached compiled
    function of the layer is called.
    """
    compiled = _get_compiled_output_state_function(tuple(reservoir.layer))
    return compiled(reservoir.offsets, reservoir.input_weights,
                    jnp.asarray(scale, dtype=configuration.get_real_dtype()),
                    jnp.asarray(inputs, dtype=configuration.get_real_dtype()))


def get_features_from_states(state_vectors: Array, feature_kind: str) -> np.ndarray:
    """Measured features from output state vectors of shape (n, K, 3).

    feature_kind = "complete":    the eight spin moments m^(k)_j of every output state      -> (n, 8K)
    feature_kind = "populations": (<F_z>^(k), <F_z^2>^(k) - 2/3)                          -> (n, 2K)

    Returns a numpy array (the readout is fitted with scikit-learn), ordered sequence by sequence; raises ValueError
    for another feature_kind.

    Implementation: the expectation values are evaluated with cerberjax.expectation_values on single state vectors,
    vectorised with jax.vmap over the flattened (n K) axis. Passing the batch (n, K, 3) directly would be ambiguous:
    for K = 3 its two trailing axes look like a density matrix.
    """
    number_of_points, number_of_sequences = state_vectors.shape[:2]
    flat_state_vectors = jnp.reshape(state_vectors, (-1, 3))                                  # (n * K, 3)
    if feature_kind not in FEATURE_KINDS:
        raise ValueError(f"feature_kind must be one of {FEATURE_KINDS}, not {feature_kind!r}")
    flat_features = jax.vmap(expectation_values.get_spin_moments)(flat_state_vectors)         # (n * K, 8)
    if feature_kind == "populations":
        # the two moments diagonal in |m>: <F_z> = p_{+1} - p_{-1} and <F_z^2> - 2/3 = 1/3 - p_0
        flat_features = flat_features[:, list(POPULATION_MOMENT_INDICES)]
    # (n * K, f) -> (n, K * f): features of sequence 0 first, then sequence 1, ...
    return np.asarray(flat_features).reshape(number_of_points, number_of_sequences * flat_features.shape[-1])


def get_reservoir_features(reservoir: StaticReservoir, scale: float, inputs: Array, feature_kind: str) -> np.ndarray:
    """Feature matrix f(x_i) of shape (n, N), N = 8K ("complete") or 2K ("populations"), for inputs (n, D);
    get_output_states followed by get_features_from_states."""
    return get_features_from_states(get_output_states(reservoir, scale, inputs), feature_kind)


def evaluate_with_validated_hyperparameters(features_by_scale: dict[float, tuple[np.ndarray, np.ndarray]],
                                            training_labels: np.ndarray, test_labels: np.ndarray,
                                            inverse_regularisation_strengths: Sequence[float],
                                            validation_fraction: float, record_scan: bool) -> dict:
    """Choose the scale s and the readout regularisation C on a validation split, refit, and test once.

    Parameters
    ----------
    features_by_scale : {s: (training features (M, N), test features (M_test, N))}
    training_labels, test_labels : integer class labels (M,) and (M_test,)
    inverse_regularisation_strengths : candidate values of C (LogisticReadout; penalty |W|^2 / (2C))
    validation_fraction : the first fraction of the training set is the validation set
    record_scan : if True, also return for every s the best validation accuracy and the test accuracy of the readout
        refitted at that s (for plots of the s dependence only; the selection never looks at the test set)

    Returns
    -------
    {"test_accuracy": float, "scale": chosen s, "regularisation": chosen C, "scan": list of dicts (empty unless
    record_scan)}

    Implementation: the readout (at most 5000 iterations) is fitted on the last
    (1 - fraction) of the training points and scored on the first fraction; ties are resolved in favour of the first
    pair in the loop order (s, then C). After the choice the readout is refitted on all training points.
    """
    number_validation = int(len(training_labels) * validation_fraction)
    best_validation, best_scale, best_regularisation = -1.0, None, None
    scan = []
    for scale, (training_features, test_features) in features_by_scale.items():
        validation_accuracies = [
            linear_readouts.LogisticReadout(inverse_regularisation_strength=regularisation, maximum_iterations=5000)
            .fit(training_features[number_validation:], training_labels[number_validation:])
            .evaluate_accuracy(training_features[:number_validation], training_labels[:number_validation])
            for regularisation in inverse_regularisation_strengths]
        best_index = int(np.argmax(validation_accuracies))
        if record_scan:
            refitted = linear_readouts.LogisticReadout(
                inverse_regularisation_strength=inverse_regularisation_strengths[best_index],
                maximum_iterations=5000).fit(training_features, training_labels)
            scan.append({"scale": scale, "validation_accuracy": validation_accuracies[best_index],
                         "test_accuracy": refitted.evaluate_accuracy(test_features, test_labels)})
        if validation_accuracies[best_index] > best_validation:
            best_validation = validation_accuracies[best_index]
            best_scale, best_regularisation = scale, inverse_regularisation_strengths[best_index]
    training_features, test_features = features_by_scale[best_scale]
    readout = linear_readouts.LogisticReadout(inverse_regularisation_strength=best_regularisation,
                                              maximum_iterations=5000).fit(training_features, training_labels)
    return {"test_accuracy": readout.evaluate_accuracy(test_features, test_labels), "scale": best_scale,
            "regularisation": best_regularisation, "scan": scan}
