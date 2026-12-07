"""Tests of cerberqml.benchmark_datasets: shapes and label ranges, determinism, the checkerboard rule,
equality with stored fingerprints of the data sets, and the wine scaling without test-set leakage."""
import numpy as np
import pytest

from cerberqml import benchmark_datasets


@pytest.mark.parametrize("task", list(benchmark_datasets.TASKS))
def test_shapes_labels_range(task):
    d = benchmark_datasets.generate_task_dataset(task, seed=0, number_of_test_points=200)
    assert d.training_inputs.shape == (benchmark_datasets.TASKS[task][1], 2) and d.test_inputs.shape == (200, 2)
    assert set(np.unique(d.training_labels)) == {0, 1, 2}
    assert np.abs(d.training_inputs).max() < 1.3


@pytest.mark.parametrize("task", list(benchmark_datasets.TASKS))
def test_deterministic_and_seed_dependent(task):
    a, b, c = benchmark_datasets.generate_task_dataset(task, 1, number_of_test_points=1000), benchmark_datasets.generate_task_dataset(task, 1, number_of_test_points=1000), benchmark_datasets.generate_task_dataset(task, 2, number_of_test_points=1000)
    assert np.array_equal(a.training_inputs, b.training_inputs)
    assert not np.array_equal(a.training_inputs, c.training_inputs)


def test_checkerboard_rule():
    d = benchmark_datasets.generate_task_dataset("checkerboard", 0, number_of_test_points=1000)
    i = np.floor(2 * (d.training_inputs[:, 0] + 1)).astype(int)
    j = np.floor(2 * (d.training_inputs[:, 1] + 1)).astype(int)
    assert np.array_equal(d.training_labels, (i + j) % 3)


# Fingerprints of the data sets for seeds 0 and 3, stored when the generators were first written:
# per array (training inputs, training labels, test inputs, test labels) its shape, the sum of its entries
# and the sum of their squares. Any change of the generators changes these numbers.
ORIGINAL_DATASET_FINGERPRINTS = {
    "annuli/0": [
        ((600, 2), 5.279096024777003, 303.992814289124),
        ((600,), 755.0, 1293.0),
        ((1000, 2), 50.49093519837697, 507.000817415356),
        ((1000,), 1248.0, 2146.0),
    ],
    "annuli/3": [
        ((600, 2), 7.73382414236141, 307.37289233352567),
        ((600,), 760.0, 1296.0),
        ((1000, 2), -18.61028640832896, 492.52576521554056),
        ((1000,), 1220.0, 2080.0),
    ],
    "spirals/0": [
        ((600, 2), -19.619287120769897, 209.85882727821465),
        ((600,), 608.0, 1006.0),
        ((1000, 2), -6.6553169600666635, 350.1633498527661),
        ((1000,), 965.0, 1585.0),
    ],
    "spirals/3": [
        ((600, 2), -3.4262931530843863, 213.6021039341053),
        ((600,), 596.0, 994.0),
        ((1000, 2), 17.441600229472876, 378.388511370885),
        ((1000,), 977.0, 1617.0),
    ],
    "spirals2/0": [
        ((1000, 2), -17.18416956253553, 367.0925101598117),
        ((1000,), 999.0, 1663.0),
        ((1000, 2), 29.317447760037922, 347.0554309699832),
        ((1000,), 965.0, 1585.0),
    ],
    "spirals2/3": [
        ((1000, 2), -11.928576187352554, 366.2416867755188),
        ((1000,), 955.0, 1599.0),
        ((1000, 2), -1.8737050742495658, 379.9429339480987),
        ((1000,), 977.0, 1617.0),
    ],
    "checkerboard/0": [
        ((1000, 2), -21.124686246567055, 655.7529921862586),
        ((1000,), 934.0, 1542.0),
        ((1000, 2), 48.602639149074335, 660.4809696191567),
        ((1000,), 965.0, 1603.0),
    ],
    "checkerboard/3": [
        ((1000, 2), -49.405433045111295, 664.3038826151258),
        ((1000,), 889.0, 1467.0),
        ((1000, 2), 3.7295852043859625, 676.7842981010108),
        ((1000,), 999.0, 1661.0),
    ],
}


@pytest.mark.parametrize("task_and_seed", sorted(ORIGINAL_DATASET_FINGERPRINTS))
def test_matches_stored_fingerprints(task_and_seed):
    """The data sets equal those for which the fingerprints were stored."""
    task, seed = task_and_seed.split("/")
    arrays = benchmark_datasets.generate_task_dataset(task, int(seed), number_of_test_points=1000)
    for array, (shape, sum_of_entries, sum_of_squares) in zip(arrays, ORIGINAL_DATASET_FINGERPRINTS[task_and_seed]):
        array = np.asarray(array, dtype=float)
        assert array.shape == shape
        assert np.isclose(array.sum(), sum_of_entries, rtol=0.0, atol=1e-10)
        assert np.isclose((array ** 2).sum(), sum_of_squares, rtol=0.0, atol=1e-10)

def test_wine_scaler_uses_only_training_rows():
    """Held-out extremes retain values outside the fitted training feature range."""
    from sklearn.datasets import load_wine

    seed = 0
    data = load_wine()
    indices = np.random.default_rng(seed).permutation(len(data.target))
    split = int(0.7 * len(indices))
    raw_training = data.data[indices[:split]]
    raw_test = data.data[indices[split:]]
    lower, upper = raw_training.min(axis=0), raw_training.max(axis=0)

    dataset = benchmark_datasets.get_wine_dataset(seed)
    np.testing.assert_array_equal(dataset.test_labels, data.target[indices[split:]])
    np.testing.assert_allclose(dataset.test_inputs, 2 * (raw_test - lower) / (upper - lower) - 1, atol=1e-14)
    assert np.any(np.abs(dataset.test_inputs) > 1 + 1e-10)
