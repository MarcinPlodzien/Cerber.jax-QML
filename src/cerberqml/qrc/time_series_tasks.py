"""
cerberqml.qrc.time_series_tasks
===============================

Input series, targets, labelled signals and evaluation for the temporal reservoir.

Tasks
-----
Memory         z_k = u_{k-d}: reproduce the input of d cycles ago (regression; memory diagnostic).
NARMA2         z_k = 0.4 z_{k-1} + 0.4 z_{k-1} z_{k-2} + 0.6 (0.5 u_k)^3 + 0.1 (regression).
NARMA-n        z_{k+1} = 0.3 z_k + 0.05 z_k sum_{i=0}^{n-1} z_{k-i} + 1.5 v_{k-n+1} v_k + 0.1 with v_k = (u_k + 1) / 4
               in [0, 0.5] (regression). Its NARMA2 member differs from the NARMA2 series above.
Mackey-Glass   dx/dt = 0.2 x(t - tau) / (1 + x(t - tau)^10) - 0.1 x(t), chaotic for tau = 17; forecasting x(t + h).
Pulse pair     two short field pulses X then Y, X, Y in {A, B}, separated by `delay` quiet cycles; class 0 if X = Y,
               class 1 if X != Y. The readout window covers the second pulse and one cycle after it, so every window
               of the readout excludes the first pulse and carries no information on the class: a memoryless sensor
               is at chance by construction, and the task measures how long the qutrit remembers the first pulse.
Frequency      a weak oscillating field u_k = a sin(2 pi f_c k + phase) at one of several closely spaced
               frequencies f_c.
Waveforms      sine, square or triangle wave with random phase, period and amplitude.
All field signals contain white noise that belongs to the signal; the value u_k is the field in clock cycle k in units
of the rotation angle per rotation-pulse slot divided by 1.5 (see temporal_reservoir).

Evaluation
----------
Regression: ridge readout y_k = w . s_k + w_0 fitted on the training cycles,
NRMSE = sqrt(<(z - y)^2>_test / Var_test(z)).
Classification: multinomial logistic readout on standardised features, accuracy on the test signals.

Conventions
-----------
Regression series: u_k ~ U[-1, 1], T = 9300 cycles split into 300 washout, 6000 training and 3000 test cycles.
Classification signals: each row of the returned array is one signal (one separate run of the reservoir). Labels are
balanced exactly (each class occurs number / number_of_classes times, in random order). Random numbers come from a
numpy Generator passed by the caller.

Contents
--------
WASHOUT, TRAINING_CYCLES, TEST_CYCLES, SERIES_LENGTH, RIDGE_PENALTY, WAVEFORM_CLASSES, PULSE_SHAPES, PULSE_PAIR_WINDOW,
PULSE_PAIR_CLASSES
generate_input_series(seed, length)                         uniform random inputs
get_delayed_series(series, delay)                           z_k = u_{k-d}
generate_narma2_series(inputs)                              the NARMA2 target series
generate_narma_series(inputs, order)                        the NARMA-n target series
generate_mackey_glass_series(seed, length, delay_time, sampling_interval, transient_samples)   chaotic series
get_training_and_test_segments(array, washout, training_cycles, test_cycles)
fit_and_predict_readout(features, targets, ridge_penalty, washout, training_cycles, test_cycles)   ridge readout
evaluate_normalized_rmse(features, targets, ridge_penalty, washout, training_cycles, test_cycles)  NRMSE
generate_balanced_labels(random_number_generator, number_of_labels, number_of_classes)
generate_pulse_pair_signals(random_number_generator, number_of_signals, delay, number_of_leading_cycles,
                            amplitude_range, noise_standard_deviation)
generate_frequency_signals(random_number_generator, number_of_signals, frequencies, length, amplitude,
                           noise_standard_deviation)
generate_waveforms(random_number_generator, number_of_signals, length)
evaluate_linear_classifier(..., inverse_regularisation_strength)       logistic readout with fixed C; test accuracy
evaluate_waveform_classifier(..., validation_size, inverse_regularisation_strengths)   C chosen on a validation split
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from cerberqml.qrc import linear_readouts

WASHOUT, TRAINING_CYCLES, TEST_CYCLES = 300, 6000, 3000
SERIES_LENGTH = WASHOUT + TRAINING_CYCLES + TEST_CYCLES
RIDGE_PENALTY = 1e-8
"""Ridge penalty of the regression readout; with noiseless features it only conditions the linear solve."""
WAVEFORM_CLASSES = ("sine", "square", "triangle")
PULSE_SHAPES = {"A": np.array([0.5, 1.0, 0.5]), "B": np.array([1.0, 0.0, -1.0])}
"""Shapes of the two field pulses of the pulse-pair task (three cycles each): A unipolar, B bipolar."""
PULSE_PAIR_WINDOW = 4
"""Readout window of the pulse-pair task in cycles: the second pulse (3 cycles) and one quiet cycle after it."""
PULSE_PAIR_CLASSES = ("same", "different")


def generate_input_series(seed: int, length: int) -> np.ndarray:
    """Independent inputs u_k ~ U[-1, 1], shape (length,), from np.random.default_rng(seed)."""
    return np.random.default_rng(seed).uniform(-1, 1, length)


def get_delayed_series(series: np.ndarray, delay: int) -> np.ndarray:
    """Series shifted by `delay` cycles along the first axis, entry k = u_{k-d}; same shape as series.

    Implementation: np.roll; the first `delay` entries wrap around, which is harmless because they lie in the washout
    (delay < WASHOUT).
    """
    return np.roll(series, delay, axis=0)


def generate_narma2_series(inputs: np.ndarray) -> np.ndarray:
    """NARMA2 series z_k = 0.4 z_{k-1} + 0.4 z_{k-1} z_{k-2} + 0.6 (0.5 u_k)^3 + 0.1 with z_0 = z_1 = 0, shape (T,).

    Implementation: explicit recursion (each value needs the two previous ones).
    """
    targets = np.zeros(len(inputs))
    for k in range(2, len(inputs)):
        targets[k] = (0.4 * targets[k - 1] + 0.4 * targets[k - 1] * targets[k - 2]
                      + 0.6 * (0.5 * inputs[k]) ** 3 + 0.1)
    return targets


def generate_narma_series(inputs: np.ndarray, order: int) -> np.ndarray:
    """NARMA-n series of order n = `order` for inputs u_k in [-1, 1], shape (T,); the target z_k of cycle k.

    Formula: z_{k+1} = 0.3 z_k + 0.05 z_k sum_{i=0}^{n-1} z_{k-i} + 1.5 v_{k-n+1} v_k + 0.1, v_k = (u_k + 1) / 4, so
    v_k lies in the usual interval [0, 0.5]. The entries z_0, ..., z_{n-1} are 0. The target z_k depends on the inputs
    u_{k-1}, ..., u_{k-n} directly and on older inputs through its own past; it does not contain u_k.

    Raises ValueError if order < 1 or if a value exceeds 10. The recursion has a runaway solution that some input series
    reach for large n (n = 10: about 5 of 100 series of 9300 cycles); no stabilising function is applied, so such an
    input series has to be replaced. Regular series stay near or below 1.

    Implementation: explicit recursion.
    """
    if order < 1:
        raise ValueError("order must be at least 1")
    drive = (np.asarray(inputs) + 1) / 4
    targets = np.zeros(len(drive))
    for k in range(order - 1, len(drive) - 1):
        targets[k + 1] = (0.3 * targets[k] + 0.05 * targets[k] * targets[k - order + 1:k + 1].sum()
                          + 1.5 * drive[k - order + 1] * drive[k] + 0.1)
        if targets[k + 1] > 10:
            raise ValueError(f"the NARMA series of order {order} diverges at cycle {k + 1}")
    return targets


def generate_mackey_glass_series(seed: int, length: int, delay_time: float, sampling_interval: float,
                                 transient_samples: int) -> np.ndarray:
    """Samples x(j sampling_interval) of the Mackey-Glass equation, shape (length,), in its original units.

    Formula: dx/dt = 0.2 x(t - tau) / (1 + x(t - tau)^10) - 0.1 x(t), tau = delay_time. The history on [-tau, 0] is
    the constant 1.2 + 0.1 xi with xi ~ U[-1, 1] drawn from np.random.default_rng(seed). The first transient_samples
    samples are discarded.

    Raises ValueError unless tau and sampling_interval are multiples of the integration step 0.1.

    Implementation: fourth-order Runge-Kutta with step 0.1; the delayed value at the half step is the mean of the two
    neighbouring stored values.
    """
    step = 0.1
    delay_steps, steps_per_sample = round(delay_time / step), round(sampling_interval / step)
    if min(delay_steps, steps_per_sample) < 1 or not np.allclose(
            (delay_steps * step, steps_per_sample * step), (delay_time, sampling_interval)):
        raise ValueError("delay_time and sampling_interval must be positive multiples of 0.1")

    def get_derivative(value, delayed):
        return 0.2 * delayed / (1 + delayed ** 10) - 0.1 * value

    number_of_steps = (transient_samples + length) * steps_per_sample
    values = np.empty(delay_steps + number_of_steps + 1)
    values[:delay_steps + 1] = 1.2 + 0.1 * np.random.default_rng(seed).uniform(-1, 1)
    for j in range(delay_steps, delay_steps + number_of_steps):
        start, end, value = values[j - delay_steps], values[j - delay_steps + 1], values[j]
        middle = (start + end) / 2
        slope_1 = get_derivative(value, start)
        slope_2 = get_derivative(value + step * slope_1 / 2, middle)
        slope_3 = get_derivative(value + step * slope_2 / 2, middle)
        slope_4 = get_derivative(value + step * slope_3, end)
        values[j + 1] = value + step * (slope_1 + 2 * slope_2 + 2 * slope_3 + slope_4) / 6
    return values[delay_steps::steps_per_sample][transient_samples:transient_samples + length]


def get_training_and_test_segments(array: np.ndarray, washout: int, training_cycles: int,
                                   test_cycles: int) -> tuple[np.ndarray, np.ndarray]:
    """Discard the first `washout` cycles and return (training segment, test segment) along the first axis, of
    lengths training_cycles and test_cycles."""
    array = array[washout:]
    return array[:training_cycles], array[training_cycles:training_cycles + test_cycles]


def fit_and_predict_readout(features: np.ndarray, targets: np.ndarray, ridge_penalty: float, washout: int,
                            training_cycles: int, test_cycles: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit the ridge readout y_k = w . s_k + w_0 on the training cycles and predict the test cycles.

    Parameters
    ----------
    features : array (T, N)
    targets : array (T,) or (T, n_targets)
    ridge_penalty : lambda of linear_readouts.fit_ridge_regression
    washout, training_cycles, test_cycles : as in get_training_and_test_segments (the module constants WASHOUT,
        TRAINING_CYCLES, TEST_CYCLES are standard settings)

    Returns
    -------
    (test targets, test predictions), each (test_cycles,) or (test_cycles, n_targets)

    Implementation: closed-form ridge regression, one solve for all target columns.
    """
    training_features, test_features = get_training_and_test_segments(features, washout, training_cycles,
                                                                      test_cycles)
    training_targets, test_targets = get_training_and_test_segments(targets, washout, training_cycles, test_cycles)
    readout = linear_readouts.RidgeReadout(ridge_penalty=ridge_penalty).fit(training_features, training_targets)
    return test_targets, readout.get_predictions(test_features)


def evaluate_normalized_rmse(features: np.ndarray, targets: np.ndarray, ridge_penalty: float, washout: int,
                             training_cycles: int, test_cycles: int) -> float:
    """NRMSE = sqrt(<(z - y)^2>_test / Var_test(z)) of the trained ridge readout (fit_and_predict_readout).

    0 is perfect, 1 means no predictive power. Returns a Python float.
    """
    test_targets, test_predictions = fit_and_predict_readout(features, targets, ridge_penalty, washout,
                                                             training_cycles, test_cycles)
    return float(np.sqrt(np.mean((test_predictions - test_targets) ** 2) / np.var(test_targets)))


def generate_balanced_labels(random_number_generator: np.random.Generator, number_of_labels: int,
                             number_of_classes: int) -> np.ndarray:
    """Labels 0..number_of_classes-1, each exactly number_of_labels / number_of_classes times, in random order.

    Returns an integer array (number_of_labels,); raises ValueError if number_of_labels is not a multiple of
    number_of_classes.
    """
    if number_of_labels % number_of_classes:
        raise ValueError("number_of_labels must be a multiple of number_of_classes")
    return random_number_generator.permutation(np.arange(number_of_labels) % number_of_classes)


def generate_pulse_pair_signals(random_number_generator: np.random.Generator, number_of_signals: int, delay: int,
                                number_of_leading_cycles: int, amplitude_range: tuple[float, float],
                                noise_standard_deviation: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pulse-pair signals: pulse X, `delay` quiet cycles, pulse Y, one quiet cycle; X, Y in {A, B}.

    Timeline (cycles): number_of_leading_cycles quiet cycles, X (3 cycles), `delay` quiet cycles, Y (3 cycles),
    1 quiet cycle; length T = number_of_leading_cycles + 7 + delay. The last PULSE_PAIR_WINDOW = 4 cycles contain Y
    and the final quiet cycle, never X. Label 0 ("same"): (X, Y) = (A, A) or (B, B); label 1 ("different"): (A, B)
    or (B, A), each of the four pairs equally often. Hence Y is A or B with probability 1/2 in both classes, and any
    window that excludes X has the same distribution in both classes. Each pulse has its own amplitude
    ~ U[amplitude_range]; white noise of standard deviation noise_standard_deviation is added to every cycle.

    Returns signals (number_of_signals, T), labels (number_of_signals,), pairs (number_of_signals, 2) with
    0 = A, 1 = B.
    """
    pair_index = generate_balanced_labels(random_number_generator, number_of_signals, 4)   # 0: AA, 1: BB, 2: AB, 3: BA
    pairs = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])[pair_index]
    labels = (pair_index >= 2).astype(int)
    shapes = np.stack([PULSE_SHAPES["A"], PULSE_SHAPES["B"]])
    length = number_of_leading_cycles + 7 + delay
    signals = np.zeros((number_of_signals, length))
    amplitudes = random_number_generator.uniform(*amplitude_range, (number_of_signals, 2))
    first_start, second_start = number_of_leading_cycles, number_of_leading_cycles + 3 + delay
    signals[:, first_start:first_start + 3] = amplitudes[:, :1] * shapes[pairs[:, 0]]
    signals[:, second_start:second_start + 3] = amplitudes[:, 1:] * shapes[pairs[:, 1]]
    return signals + noise_standard_deviation * random_number_generator.normal(size=signals.shape), labels, pairs


def generate_frequency_signals(random_number_generator: np.random.Generator, number_of_signals: int,
                               frequencies: Sequence[float], length: int, amplitude: float,
                               noise_standard_deviation: float) -> tuple[np.ndarray, np.ndarray]:
    """Oscillating fields u_k = amplitude sin(2 pi f_c k + phase) + noise, f_c = frequencies[c] in cycles^-1.

    The class c is balanced (generate_balanced_labels), the phase uniform in [0, 2 pi), the noise white with standard
    deviation noise_standard_deviation. Returns signals (number_of_signals, length), labels (number_of_signals,).
    """
    frequencies = np.asarray(frequencies, dtype=float)
    labels = generate_balanced_labels(random_number_generator, number_of_signals, len(frequencies))
    phases = random_number_generator.uniform(0, 2 * np.pi, (number_of_signals, 1))
    cycles = np.arange(length)
    signals = amplitude * np.sin(2 * np.pi * frequencies[labels][:, None] * cycles + phases)
    return signals + noise_standard_deviation * random_number_generator.normal(size=signals.shape), labels


def generate_waveforms(random_number_generator: np.random.Generator, number_of_signals: int,
                       length: int) -> tuple[np.ndarray, np.ndarray]:
    """Labelled field waveforms (0 = sine, 1 = square, 2 = triangle).

    Each waveform: s(t) = sin(2 pi f t + phase) with 1.5 to 3 periods in `length` samples and a uniform random phase;
    square = sign(s), triangle = (2/pi) arcsin(s); amplitude ~ U[0.6, 1]; additive white noise of standard deviation
    0.15; clipped to [-1.5, 1.5]. The labels are uniform random (not balanced).

    Returns signals (number_of_signals, length), labels (number_of_signals,).
    """
    labels = random_number_generator.integers(0, 3, number_of_signals)
    time_index = np.arange(length)
    frequency = random_number_generator.uniform(1.5, 3.0, number_of_signals)[:, None] / length
    phase = random_number_generator.uniform(0, 2 * np.pi, number_of_signals)[:, None]
    sine = np.sin(2 * np.pi * frequency * time_index + phase)
    signals = np.where(labels[:, None] == 0, sine,
                       np.where(labels[:, None] == 1, np.sign(sine), 2 / np.pi * np.arcsin(sine)))
    signals = (signals * random_number_generator.uniform(0.6, 1.0, number_of_signals)[:, None]
               + 0.15 * random_number_generator.normal(size=signals.shape))
    return np.clip(signals, -1.5, 1.5), labels


def evaluate_linear_classifier(training_features: np.ndarray, training_labels: np.ndarray,
                               test_features: np.ndarray, test_labels: np.ndarray,
                               inverse_regularisation_strength: float) -> tuple[float, np.ndarray]:
    """Multinomial logistic readout (features standardised on the training set) with a fixed inverse regularisation
    strength C (linear_readouts.LogisticReadout, at most 5000 iterations).

    Returns (test accuracy, predicted test labels (n_test,)). A fixed C keeps large scans fast; it is never tuned on
    the test set.
    """
    readout = linear_readouts.LogisticReadout(inverse_regularisation_strength=inverse_regularisation_strength,
                                              maximum_iterations=5000).fit(training_features, training_labels)
    predictions = readout.get_predicted_classes(test_features)
    return float(np.mean(predictions == test_labels)), predictions


def evaluate_waveform_classifier(training_features: np.ndarray, training_labels: np.ndarray,
                                 test_features: np.ndarray, test_labels: np.ndarray, validation_size: int,
                                 inverse_regularisation_strengths: Sequence[float]) -> tuple[float, np.ndarray, float]:
    """Logistic readout for the waveform task with the inverse regularisation strength C chosen on a validation split.

    C is selected on the first `validation_size` training signals (readout trained on the rest; ties go to the first
    value), then the readout is refitted on all training signals.

    Returns (test accuracy A, predicted test labels (n_test,), selected C).
    """
    validation_accuracy = []
    for regularisation in inverse_regularisation_strengths:
        readout = linear_readouts.LogisticReadout(inverse_regularisation_strength=regularisation,
                                                  maximum_iterations=5000).fit(
            training_features[validation_size:], training_labels[validation_size:])
        validation_accuracy.append(readout.evaluate_accuracy(training_features[:validation_size],
                                                             training_labels[:validation_size]))
    best_regularisation = inverse_regularisation_strengths[int(np.argmax(validation_accuracy))]
    readout = linear_readouts.LogisticReadout(inverse_regularisation_strength=best_regularisation,
                                              maximum_iterations=5000).fit(training_features, training_labels)
    predictions = readout.get_predicted_classes(test_features)
    return float(np.mean(predictions == test_labels)), predictions, best_regularisation
