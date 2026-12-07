"""Tests of the time-series tasks."""
import jax.numpy as jnp
import numpy as np
import pytest

from cerberqml.qrc import temporal_reservoir
from cerberqml.qrc import time_series_tasks


def test_input_series_and_delay():
    inputs = time_series_tasks.generate_input_series(0, 100)
    assert inputs.shape == (100,) and inputs.min() >= -1 and inputs.max() <= 1
    assert np.allclose(time_series_tasks.get_delayed_series(inputs, 3)[3:], inputs[:-3])


def test_narma2_recursion():
    inputs = time_series_tasks.generate_input_series(0, 50)
    targets = time_series_tasks.generate_narma2_series(inputs)
    k = 17
    assert np.isclose(targets[k], 0.4 * targets[k - 1] + 0.4 * targets[k - 1] * targets[k - 2]
                      + 0.6 * (0.5 * inputs[k]) ** 3 + 0.1)


@pytest.mark.parametrize("order", [2, 3, 5, 10])
def test_narma_recursion_and_causality(order):
    inputs = time_series_tasks.generate_input_series(0, 400)
    targets = time_series_tasks.generate_narma_series(inputs, order)
    drive, k = (inputs + 1) / 4, 57
    expected = (0.3 * targets[k] + 0.05 * targets[k] * sum(targets[k - i] for i in range(order))
                + 1.5 * drive[k - order + 1] * drive[k] + 0.1)
    assert np.isclose(targets[k + 1], expected)
    changed = inputs.copy()
    changed[200] = -changed[200]
    changed_targets = time_series_tasks.generate_narma_series(changed, order)
    assert np.array_equal(changed_targets[:201], targets[:201])                # z_k does not contain u_k
    assert changed_targets[201] != targets[201]


def test_narma_order_is_checked():
    with pytest.raises(ValueError):
        time_series_tasks.generate_narma_series(np.zeros(10), 0)


def test_narma_divergence_is_reported():
    with pytest.raises(ValueError, match="diverges"):
        time_series_tasks.generate_narma_series(np.ones(2000), 10)                # constant maximal input


def test_mackey_glass_series_agrees_with_independent_integration():
    from scipy.integrate import solve_ivp
    series = time_series_tasks.generate_mackey_glass_series(3, 18, 17.0, 1.0, 0)
    history = 1.2 + 0.1 * np.random.default_rng(3).uniform(-1, 1)
    # on [0, tau] the delayed value is the constant history, so the equation is an ordinary differential equation
    solution = solve_ivp(lambda t, x: 0.2 * history / (1 + history ** 10) - 0.1 * x, (0, 17), [history],
                         t_eval=np.arange(18), rtol=1e-12, atol=1e-12)
    assert np.allclose(series, solution.y[0], atol=1e-7)
    long_series = time_series_tasks.generate_mackey_glass_series(3, 2000, 17.0, 1.0, 500)
    assert long_series.shape == (2000,) and 0.2 < long_series.min() < 0.6 and 1.1 < long_series.max() < 1.5
    with pytest.raises(ValueError):
        time_series_tasks.generate_mackey_glass_series(3, 10, 17.03, 1.0, 0)


def test_split_lengths():
    training, test = time_series_tasks.get_training_and_test_segments(np.arange(time_series_tasks.SERIES_LENGTH), washout=time_series_tasks.WASHOUT, training_cycles=time_series_tasks.TRAINING_CYCLES, test_cycles=time_series_tasks.TEST_CYCLES)
    assert len(training) == 6000 and len(test) == 3000 and training[0] == 300


def test_linear_target_is_reproduced_exactly():
    generator = np.random.default_rng(0)
    features = generator.normal(size=(9300, 5))
    targets = features @ generator.normal(size=5) + 0.3
    assert time_series_tasks.evaluate_normalized_rmse(features, targets, time_series_tasks.RIDGE_PENALTY, time_series_tasks.WASHOUT, time_series_tasks.TRAINING_CYCLES, time_series_tasks.TEST_CYCLES) < 1e-6
    assert time_series_tasks.evaluate_normalized_rmse(features, generator.normal(size=9300),
                                                    time_series_tasks.RIDGE_PENALTY, time_series_tasks.WASHOUT, time_series_tasks.TRAINING_CYCLES, time_series_tasks.TEST_CYCLES) > 0.99


def test_reservoir_memory_end_to_end():
    # physics check: with r = 0.2 the reservoir remembers u_{k-1}; with r = 0 (unitary) it cannot be read out
    inputs = time_series_tasks.generate_input_series(100, 1500)
    split = dict(ridge_penalty=time_series_tasks.RIDGE_PENALTY, washout=100, training_cycles=1000, test_cycles=400)
    stacked = temporal_reservoir.draw_stacked_reservoir_parameters([0], 4, input_weight_scale=temporal_reservoir.INPUT_WEIGHT_SCALE)
    parameters = temporal_reservoir.get_seed_reservoir_parameters(stacked, 0)
    with_reset, _, _ = temporal_reservoir.run_reservoir(parameters, 0.2, jnp.asarray(inputs), quadratic=True, sensing=False, initial_density_matrix=None)
    without_reset, _, _ = temporal_reservoir.run_reservoir(parameters, 0.0, jnp.asarray(inputs), quadratic=True, sensing=False, initial_density_matrix=None)
    previous_input = time_series_tasks.get_delayed_series(inputs, 1)
    assert time_series_tasks.evaluate_normalized_rmse(np.asarray(with_reset), previous_input, **split) < 0.85
    assert time_series_tasks.evaluate_normalized_rmse(np.asarray(without_reset), previous_input, **split) > 0.95


def test_waveforms_definition():
    signals, labels = time_series_tasks.generate_waveforms(np.random.default_rng(0), 300, length=32)
    assert signals.shape == (300, 32) and set(np.unique(labels)) == {0, 1, 2} and np.abs(signals).max() <= 1.5


def test_classification_of_separable_waveform_features():
    # trivially separable features: the class index plus small noise must be classified perfectly
    generator = np.random.default_rng(1)
    labels = generator.integers(0, 3, 900)
    features = np.eye(3)[labels] + 0.05 * generator.normal(size=(900, 3))
    accuracy, predictions, regularization = time_series_tasks.evaluate_waveform_classifier(features[:600], labels[:600],
                                                                                 features[600:], labels[600:], validation_size=300, inverse_regularisation_strengths=(0.1, 1, 10, 100))
    assert accuracy == 1.0 and predictions.shape == (300,)


def test_balanced_labels():
    labels = time_series_tasks.generate_balanced_labels(np.random.default_rng(0), 300, 3)
    assert np.all(np.bincount(labels) == 100)


def test_pulse_pair_shapes_labels_and_timing():
    generator = np.random.default_rng(1)
    signals, labels, pairs = time_series_tasks.generate_pulse_pair_signals(generator, 400, delay=5, noise_standard_deviation=0.0, number_of_leading_cycles=2, amplitude_range=(0.7, 1.0))
    assert signals.shape == (400, 2 + 7 + 5)
    assert np.all(np.bincount(labels) == 200)
    assert np.array_equal(labels, (pairs[:, 0] != pairs[:, 1]).astype(int))
    # quiet cycles before, between and after the pulses
    assert np.allclose(signals[:, :2], 0) and np.allclose(signals[:, 5:10], 0) and np.allclose(signals[:, -1], 0)


def test_pulse_pair_windows_without_first_pulse_carry_no_class_information():
    # without amplitude jitter and noise, the last window contains only the second pulse; its possible contents and
    # their frequencies are identical in the two classes
    generator = np.random.default_rng(2)
    signals, labels, _ = time_series_tasks.generate_pulse_pair_signals(generator, 4000, delay=3, amplitude_range=(1, 1),
                                                                      noise_standard_deviation=0.0, number_of_leading_cycles=2)
    window = signals[:, -time_series_tasks.PULSE_PAIR_WINDOW:]
    for class_index in (0, 1):
        contents, counts = np.unique(window[labels == class_index], axis=0, return_counts=True)
        assert len(contents) == 2 and np.allclose(counts, 1000)
        if class_index == 0:
            reference = contents
        else:
            assert np.allclose(contents, reference)


def test_memoryless_sensor_is_at_chance_on_pulse_pairs():
    # physics check: with full reset (r = 1) the features of the window do not depend on the first pulse
    generator = np.random.default_rng(3)
    signals, labels, pairs = time_series_tasks.generate_pulse_pair_signals(generator, 8, delay=2, amplitude_range=(1, 1),
                                                                          noise_standard_deviation=0.0, number_of_leading_cycles=2)
    parameters = temporal_reservoir.get_seed_reservoir_parameters(temporal_reservoir.draw_stacked_reservoir_parameters([0], 2, input_weight_scale=temporal_reservoir.INPUT_WEIGHT_SCALE), 0)
    features = np.asarray(temporal_reservoir.get_waveform_features(parameters, 1.0, jnp.asarray(signals), True,
                                                                   time_series_tasks.PULSE_PAIR_WINDOW))
    for first in range(8):
        for second in range(8):
            if pairs[first, 1] == pairs[second, 1]:
                assert np.allclose(features[first], features[second])


def test_frequency_signals():
    generator = np.random.default_rng(4)
    frequencies = [0.1, 0.2, 0.3]
    signals, labels = time_series_tasks.generate_frequency_signals(generator, 300, frequencies, length=200, noise_standard_deviation=0.0, amplitude=0.5)
    assert signals.shape == (300, 200) and np.all(np.bincount(labels) == 100)
    spectrum = np.abs(np.fft.rfft(signals, axis=1))
    peak_frequency = np.fft.rfftfreq(200)[np.argmax(spectrum, axis=1)]
    assert np.allclose(peak_frequency, np.array(frequencies)[labels], atol=1 / 200)


def test_fixed_penalty_classifier_on_separable_data():
    generator = np.random.default_rng(5)
    labels = generator.integers(0, 2, 600)
    features = np.eye(2)[labels] + 0.05 * generator.normal(size=(600, 2))
    accuracy, predictions = time_series_tasks.evaluate_linear_classifier(features[:400], labels[:400],
                                                                         features[400:], labels[400:], inverse_regularisation_strength=1.0)
    assert accuracy == 1.0 and predictions.shape == (200,)
