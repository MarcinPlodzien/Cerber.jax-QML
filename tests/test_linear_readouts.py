"""Tests of the linear readouts."""
import numpy as np

from cerberqml.qrc import linear_readouts


def test_ridge_recovers_linear_map():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(500, 6))
    true_weights, true_offset = rng.normal(size=6), 0.7
    targets = features @ true_weights + true_offset
    readout = linear_readouts.RidgeReadout(ridge_penalty=1e-10).fit(features, targets)
    assert np.allclose(readout.weights, true_weights, atol=1e-8)
    assert np.isclose(readout.offset, true_offset, atol=1e-8)


def test_ridge_multiple_outputs_in_one_solve():
    rng = np.random.default_rng(1)
    features = rng.normal(size=(300, 4))
    targets = features @ rng.normal(size=(4, 3))
    weights, offset = linear_readouts.fit_ridge_regression(features, targets, ridge_penalty=1e-10)
    assert weights.shape == (4, 3) and np.allclose(features @ weights + offset, targets, atol=1e-8)


def test_logistic_separable_classes():
    rng = np.random.default_rng(2)
    labels = rng.integers(0, 3, 600)
    features = np.eye(3)[labels] * 3 + 0.3 * rng.normal(size=(600, 3))
    readout = linear_readouts.LogisticReadout(inverse_regularisation_strength=10.0, maximum_iterations=5000).fit(features, labels)
    assert readout.evaluate_accuracy(features, labels) > 0.99


def test_standardize_uses_training_statistics_only():
    rng = np.random.default_rng(3)
    train, test = rng.normal(2, 3, size=(200, 2)), rng.normal(5, 1, size=(50, 2))
    train_scaled, test_scaled = linear_readouts.get_standardized_features(train, test)
    assert np.allclose(train_scaled.mean(0), 0) and np.allclose(train_scaled.std(0), 1)
    assert not np.allclose(test_scaled.mean(0), 0)
