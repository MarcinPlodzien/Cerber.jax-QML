"""Tests of the processing capacity."""
import numpy as np

from cerberqml.qrc import processing_capacity
from cerberqml.qrc import time_series_tasks


def test_legendre_orthogonality_under_uniform_inputs():
    x = np.linspace(-1, 1, 200001)
    for m in range(4):
        for n in range(4):
            product = (processing_capacity.get_legendre_polynomial(m, x)
                       * processing_capacity.get_legendre_polynomial(n, x))
            integral = np.trapezoid(product, x) / 2
            assert np.isclose(integral, (m == n) / (2 * n + 1), atol=1e-8)


def test_target_count_and_order():
    inputs = time_series_tasks.generate_input_series(0, 20000)
    targets, degrees, delays = processing_capacity.generate_legendre_product_targets(inputs, maximum_delay=processing_capacity.MAXIMUM_DELAY, maximum_degree=processing_capacity.MAXIMUM_DEGREE)
    assert targets.shape == (20000, 2023) and np.sum(degrees == 1) == 21 and np.sum(degrees == 3) == 1771
    assert np.allclose(targets[:, 1], np.roll(inputs, 1)) and delays[1] == (1,)
    correlations = np.corrcoef(targets[100:, :60].T)
    assert np.max(np.abs(correlations - np.eye(60))) < 0.05


def test_ideal_delay_line_has_unit_linear_capacity_per_delay():
    # features = the last three inputs: C(d) = 1 for d = 0, 1, 2 and nothing else survives the threshold
    inputs = time_series_tasks.generate_input_series(5, length=time_series_tasks.SERIES_LENGTH)
    features = np.stack([time_series_tasks.get_delayed_series(inputs, d) for d in range(3)], 1)
    targets = processing_capacity.generate_legendre_product_targets(inputs, maximum_delay=5, maximum_degree=2)
    result = processing_capacity.evaluate_information_processing_capacity(
        features, targets, np.random.default_rng(0), number_of_random_targets=processing_capacity.NUMBER_OF_RANDOM_TARGETS, quantile=processing_capacity.THRESHOLD_QUANTILE,
        ridge_penalty=time_series_tasks.RIDGE_PENALTY, washout=time_series_tasks.WASHOUT,
        training_cycles=time_series_tasks.TRAINING_CYCLES, test_cycles=time_series_tasks.TEST_CYCLES)
    assert np.allclose(result["profile"][:3], 1.0) and np.allclose(result["profile"][3:], 0.0)
    assert np.isclose(result["C1"], 3.0) and result["C2"] < 0.05


def test_threshold_is_small_and_nonnegative():
    inputs = time_series_tasks.generate_input_series(6, length=time_series_tasks.SERIES_LENGTH)
    features = np.random.default_rng(1).normal(size=(len(inputs), 20))
    threshold = processing_capacity.evaluate_capacity_threshold(
        features, np.random.default_rng(2), processing_capacity.NUMBER_OF_RANDOM_TARGETS, processing_capacity.THRESHOLD_QUANTILE,
        time_series_tasks.RIDGE_PENALTY, time_series_tasks.WASHOUT, time_series_tasks.TRAINING_CYCLES,
        time_series_tasks.TEST_CYCLES)
    assert 0.0 <= threshold < 0.02


def test_present_and_memory_split_for_delay_line():
    # features u_k and u_{k-1}: the present part is P_1(u_k) = 1, the memory part P_1(u_{k-1}) = 1
    inputs = time_series_tasks.generate_input_series(7, length=time_series_tasks.SERIES_LENGTH)
    features = np.stack([inputs, time_series_tasks.get_delayed_series(inputs, 1)], 1)
    targets = processing_capacity.generate_legendre_product_targets(inputs, maximum_delay=4, maximum_degree=2)
    result = processing_capacity.evaluate_information_processing_capacity(
        features, targets, np.random.default_rng(0), number_of_random_targets=processing_capacity.NUMBER_OF_RANDOM_TARGETS, quantile=processing_capacity.THRESHOLD_QUANTILE,
        ridge_penalty=time_series_tasks.RIDGE_PENALTY, washout=time_series_tasks.WASHOUT,
        training_cycles=time_series_tasks.TRAINING_CYCLES, test_cycles=time_series_tasks.TEST_CYCLES)
    assert np.isclose(result["present_capacity"], 1.0, atol=0.01)
    assert np.isclose(result["memory_capacity"], 1.0, atol=0.01) and np.isclose(result["M1"], 1.0, atol=0.01)
    assert np.isclose(result["present_capacity"] + result["memory_capacity"], result["Ctot"])


def test_effective_number_of_features_ignores_duplicates_and_bounds_capacity():
    inputs = time_series_tasks.generate_input_series(8, length=time_series_tasks.SERIES_LENGTH)
    generator = np.random.default_rng(3)
    independent = np.tanh(np.stack([inputs, time_series_tasks.get_delayed_series(inputs, 1)], 1)
                          @ generator.normal(size=(2, 3)) + generator.normal(size=3))
    features = np.hstack([independent, independent[:, :1], 2 * independent[:, 1:2] - 0.5])   # two dependent columns
    assert processing_capacity.get_effective_number_of_features(features, relative_tolerance=1e-08) == 3
    targets = processing_capacity.generate_legendre_product_targets(inputs, maximum_delay=5, maximum_degree=3)
    result = processing_capacity.evaluate_information_processing_capacity(
        features, targets, np.random.default_rng(0), number_of_random_targets=processing_capacity.NUMBER_OF_RANDOM_TARGETS, quantile=processing_capacity.THRESHOLD_QUANTILE,
        ridge_penalty=time_series_tasks.RIDGE_PENALTY, washout=time_series_tasks.WASHOUT,
        training_cycles=time_series_tasks.TRAINING_CYCLES, test_cycles=time_series_tasks.TEST_CYCLES)
    assert result["Ctot"] <= 3 + 1e-9
