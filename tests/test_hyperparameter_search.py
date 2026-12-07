"""Tests of cerberqml.hyperparameter_search: a known minimum in log and linear scale, reproducibility with a fixed
sampler seed, the table of trials and the rejection of invalid ranges."""
import numpy as np
import pytest

from cerberqml import hyperparameter_search

SEARCH_SPACE = {"penalty": (1e-8, 1.0, "log"), "reset": (0.0, 1.0, "linear")}


def get_validation_error(hyperparameters):
    """Smooth error with its minimum at penalty = 1e-4 and reset = 0.3."""
    return (np.log10(hyperparameters["penalty"]) + 4.0) ** 2 / 16 + (hyperparameters["reset"] - 0.3) ** 2


def test_minimum_is_found():
    """60 trials locate the minimum to within a fraction of a decade in the penalty and 0.1 in the reset fraction."""
    best, value, table = hyperparameter_search.search_hyperparameters(get_validation_error, SEARCH_SPACE, 60, 10, 0)
    assert abs(np.log10(best["penalty"]) + 4.0) < 0.6 and abs(best["reset"] - 0.3) < 0.1
    assert np.isclose(value, table.value.min()) and len(table) == 60
    assert set(table.columns) == {"number", "value", "penalty", "reset"}


def test_fixed_seed_reproduces_trials():
    """Two searches with the same sampler seed propose the same points."""
    first = hyperparameter_search.search_hyperparameters(get_validation_error, SEARCH_SPACE, 15, 5, 3)[2]
    second = hyperparameter_search.search_hyperparameters(get_validation_error, SEARCH_SPACE, 15, 5, 3)[2]
    assert np.allclose(first[["penalty", "reset"]].to_numpy(), second[["penalty", "reset"]].to_numpy())


def test_invalid_range_is_rejected():
    """A logarithmic range must be positive and every range must have low < high."""
    with pytest.raises(ValueError):
        hyperparameter_search.search_hyperparameters(get_validation_error, {"penalty": (0.0, 1.0, "log")}, 5, 2, 0)
    with pytest.raises(ValueError):
        hyperparameter_search.search_hyperparameters(get_validation_error, {"reset": (1.0, 0.5, "linear")}, 5, 2, 0)
