"""
cerberqml.qrc.processing_capacity
=================================

Memory and information processing capacity of a reservoir driven by independent uniform inputs.

Mathematics
-----------
For a target series z_k and the trained linear readout y_k (ridge regression on the training cycles), the capacity is

    C[z] = 1 - <(z_k - y_k)^2>_test / Var_test(z) ,

1 for a perfect reproduction and 0 for a readout that only gives the mean. The targets are products of Legendre
polynomials of past inputs,

    z_k = prod_d P_{n_d}(u_{k-d}),   P_0 = 1, P_1(u) = u, P_2(u) = (3u^2 - 1)/2, P_3(u) = (5u^3 - 3u)/2,

with delays d = 0..20 and total degree n = sum_d n_d = 1..3 (2023 targets). For u uniform in [-1, 1] the Legendre
polynomials are orthogonal, so different targets are uncorrelated and their capacities add up. C(d) = C[u_{k-d}] is
the linear memory profile; C_n is the sum over targets of degree n; C_tot = C_1 + C_2 + C_3. The memory capacity M is
the part of C_tot carried by targets that involve at least one past input (d >= 1); the rest, from P_n(u_k), needs no
memory. The total capacity is bounded by the number of linearly independent features, C_tot <= N_eff.

Significance threshold: with a finite test set, targets unrelated to the reservoir still give small positive
capacities. A capacity is counted only if it exceeds the 99th percentile of the capacities of 400 uniform random
targets that are independent of the input.

Contents
--------
MAXIMUM_DELAY, MAXIMUM_DEGREE, NUMBER_OF_RANDOM_TARGETS, THRESHOLD_QUANTILE      standard settings
get_legendre_polynomial(degree, points)                                   P_0 .. P_3
generate_legendre_product_targets(inputs, maximum_delay, maximum_degree)  target matrix, degrees, delays
evaluate_capacities(features, targets, ridge_penalty, washout, training_cycles, test_cycles)   C[z] per target
evaluate_capacity_threshold(features, random_number_generator, number_of_random_targets, quantile, ...)
get_effective_number_of_features(features, relative_tolerance)           N_eff, bound on C_tot
evaluate_information_processing_capacity(features, targets, random_number_generator, ...)   thresholded capacities

Implementation notes
--------------------
All targets are fitted in one ridge solve (time_series_tasks.fit_and_predict_readout). Delayed series are produced
with np.roll; the wrapped entries lie in the washout.
"""
from __future__ import annotations

import itertools

import numpy as np

from cerberqml.qrc import time_series_tasks

MAXIMUM_DELAY, MAXIMUM_DEGREE = 20, 3
NUMBER_OF_RANDOM_TARGETS, THRESHOLD_QUANTILE = 400, 0.99


def get_legendre_polynomial(degree: int, points: np.ndarray) -> np.ndarray:
    """Legendre polynomial P_degree(u) at the points u, for degree 0..3; same shape as points."""
    return [np.ones_like(points), points, 0.5 * (3 * points ** 2 - 1), 0.5 * (5 * points ** 3 - 3 * points)][degree]


def generate_legendre_product_targets(inputs: np.ndarray, maximum_delay: int,
                                      maximum_degree: int) -> tuple[np.ndarray, np.ndarray, list[tuple[int, ...]]]:
    """All targets z_k = prod_d P_{n_d}(u_{k-d}) with delays 0..maximum_delay and total degree 1..maximum_degree.

    Parameters
    ----------
    inputs : array (T,), the input series u_k
    maximum_delay, maximum_degree : int

    Returns
    -------
    targets  (T, n_targets)
    degrees  (n_targets,)   total degree of each target
    delays   list of tuples; delay d appears n_d times (e.g. (1, 1, 4) is P_2(u_{k-1}) P_1(u_{k-4}))
    The degree-1 targets come first, in the order u_k, u_{k-1}, ..., u_{k-maximum_delay}.

    Implementation: combinations with replacement of the delays enumerate every multiset of delays exactly once.
    """
    columns, degrees, delays = [], [], []
    for degree in range(1, maximum_degree + 1):
        for delay_multiset in itertools.combinations_with_replacement(range(maximum_delay + 1), degree):
            target = np.ones(len(inputs))
            for delay in set(delay_multiset):
                delayed_inputs = time_series_tasks.get_delayed_series(inputs, delay)
                target = target * get_legendre_polynomial(delay_multiset.count(delay), delayed_inputs)
            columns.append(target); degrees.append(degree); delays.append(delay_multiset)
    return np.array(columns).T, np.array(degrees), delays


def evaluate_capacities(features: np.ndarray, targets: np.ndarray, ridge_penalty: float, washout: int,
                        training_cycles: int, test_cycles: int) -> np.ndarray:
    """C[z] = 1 - <(z - y)^2>_test / Var_test(z) for every column of targets.

    Parameters
    ----------
    features : array (T, N)
    targets : array (T, n_targets)
    ridge_penalty, washout, training_cycles, test_cycles : see time_series_tasks.fit_and_predict_readout

    Returns
    -------
    array (n_targets,)
    """
    test_targets, test_predictions = time_series_tasks.fit_and_predict_readout(features, targets, ridge_penalty,
                                                                               washout, training_cycles, test_cycles)
    return 1.0 - np.mean((test_predictions - test_targets) ** 2, 0) / np.var(test_targets, 0)


def evaluate_capacity_threshold(features: np.ndarray, random_number_generator: np.random.Generator,
                                number_of_random_targets: int, quantile: float, ridge_penalty: float, washout: int,
                                training_cycles: int, test_cycles: int) -> float:
    """Capacity reached by chance: the `quantile` of the capacities of `number_of_random_targets` input-independent
    targets uniform in [-1, 1] (never below 0).

    The random targets are drawn with random_number_generator.uniform(-1, 1, (T, number_of_random_targets)).
    Returns a Python float.
    """
    random_target_matrix = random_number_generator.uniform(-1, 1, (len(features), number_of_random_targets))
    capacities = evaluate_capacities(features, random_target_matrix, ridge_penalty, washout, training_cycles,
                                     test_cycles)
    return max(float(np.quantile(capacities, quantile)), 0.0)


def get_effective_number_of_features(features: np.ndarray, relative_tolerance: float) -> int:
    """Number N_eff of linearly independent (non-constant) feature columns: the rank of the centred feature matrix.

    N_eff bounds the total capacity, C_tot <= N_eff, because the readout can only reproduce the projection of the
    targets on the N_eff-dimensional space spanned by the centred features, and the orthogonal targets share this
    space. Features that are exact linear combinations of others (e.g. the <F_z> value after an R_z pulse, which
    commutes with F_z and repeats the previous value) do not add to N_eff.

    Parameters: features (T, N); relative_tolerance (float). Returns an int.
    Implementation: singular values of the centred matrix above relative_tolerance times the largest one.
    """
    centred = features - features.mean(0)
    singular_values = np.linalg.svd(centred, compute_uv=False)
    return int(np.sum(singular_values > relative_tolerance * singular_values[0]))


def evaluate_information_processing_capacity(features: np.ndarray,
                                             targets: tuple[np.ndarray, np.ndarray, list[tuple[int, ...]]],
                                             random_number_generator: np.random.Generator,
                                             number_of_random_targets: int, quantile: float, ridge_penalty: float,
                                             washout: int, training_cycles: int, test_cycles: int) -> dict:
    """Thresholded capacities of `features` (T, N) for targets = generate_legendre_product_targets(inputs, ...).

    Every capacity below the threshold of evaluate_capacity_threshold is set to 0. The capacity is split into the
    part carried by functions of the present input alone (targets P_n(u_k)) and the memory capacity M, the sum over
    all targets that involve at least one past input u_{k-d}, d >= 1.

    Returns a dictionary with
        C1, C2, C3              sums of the capacities of degree 1, 2, 3
        Ctot                    total capacity
        present_capacity        sum over the targets P_1(u_k), P_2(u_k), P_3(u_k) (no memory needed)
        memory_capacity         M = Ctot - present_capacity, targets with at least one past input
        M1, M2, M3              memory capacity split by degree
        profile                 (maximum_delay + 1,) linear memory profile C(d) = C[u_{k-d}]
        capacities              (n_targets,) thresholded capacity of every target
        threshold               the significance threshold
    """
    target_matrix, degrees, delays = targets
    target_capacities = evaluate_capacities(features, target_matrix, ridge_penalty, washout, training_cycles,
                                            test_cycles)
    threshold = evaluate_capacity_threshold(features, random_number_generator, number_of_random_targets, quantile,
                                            ridge_penalty, washout, training_cycles, test_cycles)
    target_capacities = np.where(target_capacities > threshold, target_capacities, 0.0)
    # a target involves memory if any of its delays is at least one cycle
    involves_past = np.array([max(delay_multiset) > 0 for delay_multiset in delays])
    result = {f"C{degree}": float(target_capacities[degrees == degree].sum()) for degree in range(1, degrees.max() + 1)}
    result.update({f"M{degree}": float(target_capacities[(degrees == degree) & involves_past].sum())
                   for degree in range(1, degrees.max() + 1)})
    result.update(Ctot=float(target_capacities.sum()),
                  present_capacity=float(target_capacities[~involves_past].sum()),
                  memory_capacity=float(target_capacities[involves_past].sum()),
                  profile=target_capacities[degrees == 1], capacities=target_capacities, threshold=threshold)
    return result
