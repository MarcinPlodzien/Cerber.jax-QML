"""
cerberqml.variational.classifier_training
=========================================

The variational re-uploading classifier as a whole: parameters, prediction, loss, training vectorised over seeds,
and evaluation.

Model
-----
For a data point x the circuit of depth L (layer "quadratic" or "rotations") maps |m=+1> to |psi(x)>
(data_reuploading), the readout turns the measured state into class scores z_c(x) (readouts), and the predicted class
is argmax_c z_c(x). The trained parameters are the encoding parameters theta (L x 4 x (1 + D) numbers) and the
readout parameters. They minimise the cross entropy

    C = -(1/M) sum_i ln P(y_i | x_i),     P(c | x) = exp z_c(x) / sum_c' exp z_c'(x),

on the training set (loss_functions).

Training
--------
Independent trainings (one per seed, each with its own data and initial parameters) run as one vectorised and
compiled computation. The names and conventions of the gradient methods are those of cerberjax.variational and of
QrakenQML (qrakenqml.variational.classifier_training.train_classifiers_for_seeds), so that the same call means the
same thing. The gradient method is always chosen explicitly:

    "autodiff"         automatic differentiation of the simulated loss (no counterpart on an apparatus; with noise,
                       also through the noise model and its projection)
    "parameter_shift"  the derivatives of the measured numbers (populations or Bloch vector) with respect to every
                       pulse area by the parameter-shift rule (cerberjax.variational.gradients
                       .get_affine_parameter_shift_jacobian), passed through the readout and the cross entropy by the
                       chain rule; the readout parameters get their exact gradient
    "spsa"             simultaneous perturbation of all circuit parameters (cerberjax.variational.gradients
                       .get_spsa_gradient, two measured loss values per step); the readout parameters get their exact
                       gradient at the unperturbed measurement

The shift rule holds for expectation values, not for the loss, which is nonlinear in them; therefore the measured
numbers q_i = q(x_i) are differentiated by shifts and the chain rule gives

    dC / dtheta_lpj = sum_i sum_k (dC / dq_ik) (dq_ik / dphi_lp) x_ij,        x_i0 = 1,

where dq / dphi_lp comes from the four-term rule for a rotation (eigenvalue differences {1, 2}) and the two-term rule
for F_y^2 (eigenvalue difference {1}), and dC / dq is the exact derivative of the classical readout and loss. The
area phi_lp is shifted, not each theta_lpj, so one layer costs 14 (quadratic layer) or 16 (rotations) shifted
evaluations per input.

The update rule is "adam" (learning rate) or "spsa_gain_sequence" (theta <- theta - a_k g, a_k = a / (k + 1 + A)^alpha);
the SPSA constants are cerberjax.variational.optimization.SpsaSettings(a, c, A, alpha, gamma), all required. Optional:
measurement noise on every circuit evaluation (cerberqml.measurement_noise: Gaussian noise of standard deviation sigma
on the 8 Bloch components, or the shot-noise model, followed by the projection onto the physical density matrices),
each evaluation with its own key, and mini-batches of a fixed size drawn without replacement at every step.

Cost bookkeeping. One circuit evaluation is one state preparation and tomography for one input at one parameter
setting. Per step and batch of B inputs: autodiff B (the loss only), parameter_shift B (1 + 14 L) for the quadratic
layer and B (1 + 16 L) for the rotations (14 L B shifted evaluations and B unshifted ones, which give the loss and
dC / dq), spsa 3 B (unperturbed and two perturbed settings). On the apparatus one evaluation takes n_set T_cyc (n_set
tomography settings of cycle time T_cyc). The training returns the cumulative count after every step.

The key of prepare_initial_classifier_parameters fixes the initial parameters, the key of train_classifiers_for_seeds
the batches, perturbations and noise, so a run can be repeated.

Conventions
-----------
Classifier parameters are a dictionary {"circuit": array (L, 4, 1 + D), "readout": dict}. Functions named *_for_seeds
expect a leading seed axis S on parameters and data.

Contents
--------
prepare_initial_classifier_parameters(key, depth, readout_name, number_of_features)
get_number_of_classifier_parameters(depth, readout_name, number_of_features, pulses_per_layer)
get_classifier_scores(parameters, data_points, layer_name, readout_name)
get_predicted_classes(parameters, data_points, layer_name, readout_name)
get_training_loss(parameters, data_points, labels, layer_name, readout_name)
get_parameters_stacked_over_seeds(parameter_list), get_seed_parameters(parameters, seed_index)
train_classifiers_for_seeds(initial_parameters, data_points, labels, layer_name, readout_name, steps, gradient_method,
                            update_rule, learning_rate, spsa_settings, measurement_noise_model, batch_size, key)
evaluate_accuracy_for_seeds(parameters, data_points, labels, layer_name, readout_name)

Implementation notes
--------------------
The accuracy over seeds is jax.jit(jax.vmap(...)) compiled once per model structure (layer, readout) and cached with
functools.lru_cache; jit compiles again only for new array shapes.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Callable, Sequence

import jax
import jax.numpy as jnp

import numpy as np
import optax

from cerberjax import configuration
from cerberjax import operators
from cerberjax.variational import gradients, optimization, parametrized_circuits

from cerberqml import data_reuploading, measurement_noise
from . import loss_functions, readouts

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array


def prepare_initial_classifier_parameters(key: Array, depth: int, readout_name: str, number_of_features: int) -> dict:
    """Initial classifier parameters {"circuit": theta (depth, 4, 1 + number_of_features), "readout": dict}.

    Parameters
    ----------
    key : JAX PRNG key
    depth : number of layers L
    readout_name : "fixed", "calibrated" or "hybrid"
    number_of_features : dimension D of a data point

    Implementation: the key is split into a circuit key and a readout key. The circuit
    parameters come from data_reuploading.prepare_initial_encoding_parameters with four pulses per layer, the readout
    parameters from readouts.prepare_initial_readout_parameters.
    """
    circuit_key, readout_key = jax.random.split(key)
    return {"circuit": data_reuploading.prepare_initial_encoding_parameters(circuit_key, depth, number_of_features,
                                                                           pulses_per_layer=4),
            "readout": readouts.prepare_initial_readout_parameters(readout_key, readout_name)}


def get_number_of_classifier_parameters(depth: int, readout_name: str, number_of_features: int,
                                        pulses_per_layer: int) -> int:
    """Number of trained parameters, L P (1 + D) circuit parameters plus the readout parameters (0, 6 or 27).

    For D = 2 and P = 4: 12 L + 0 (fixed), 12 L + 6 (calibrated), 12 L + 27 (hybrid).
    """
    return depth * pulses_per_layer * (1 + number_of_features) + readouts.get_number_of_readout_parameters(readout_name)


def get_classifier_scores(parameters: dict, data_points: Array, layer_name: str, readout_name: str) -> Array:
    """Class scores z_c(x) = readout(|psi(x)>) for data points (n, D); returns an array (n, 3).

    Implementation: data_reuploading.get_reuploading_output_states, then readouts.get_class_scores.
    """
    output_states = data_reuploading.get_reuploading_output_states(parameters["circuit"], data_points, layer_name)
    return readouts.get_class_scores(output_states, parameters["readout"], readout_name)


def get_predicted_classes(parameters: dict, data_points: Array, layer_name: str, readout_name: str) -> Array:
    """Predicted classes argmax_c z_c(x) for data points (n, D); returns an integer array (n,)."""
    return jnp.argmax(get_classifier_scores(parameters, data_points, layer_name, readout_name), axis=-1)


def get_training_loss(parameters: dict, data_points: Array, labels: Array, layer_name: str, readout_name: str) -> Array:
    """Cross entropy C = -(1/M) sum_i ln P(y_i | x_i) of the classifier on data_points (M, D) with labels (M,).

    Returns a real scalar array; differentiable with respect to `parameters`.
    """
    class_scores = get_classifier_scores(parameters, data_points, layer_name, readout_name)
    return loss_functions.get_cross_entropy(class_scores, labels)


def get_parameters_stacked_over_seeds(parameter_list: Sequence[dict]) -> dict:
    """Stack a list of S parameter dictionaries (one per seed) along a new leading seed axis of every leaf."""
    return jax.tree_util.tree_map(lambda *arrays: jnp.stack(arrays), *parameter_list)


def get_seed_parameters(parameters: dict, seed_index: int) -> dict:
    """Parameters of the seed with index `seed_index` from parameters with a leading seed axis."""
    return jax.tree_util.tree_map(lambda array: array[seed_index], parameters)


def train_classifiers_for_seeds(initial_parameters: dict, data_points: Array, labels: Array, layer_name: str,
                                readout_name: str, steps: int, gradient_method: str, update_rule: str, learning_rate,
                                spsa_settings: optimization.SpsaSettings | None,
                                measurement_noise_model: measurement_noise.MeasurementNoiseModel | None,
                                batch_size: int | None, key: Array) -> tuple[dict, Array, np.ndarray]:
    """Train one classifier per seed on the cross entropy with an explicit gradient method (module header).

    Parameters
    ----------
    initial_parameters : dict with leading seed axis S (see get_parameters_stacked_over_seeds)
    data_points : array (S, M, D), the training inputs of every seed
    labels : array (S, M), the training labels of every seed
    layer_name, readout_name : model structure (static)
    steps : number of steps (for example 1500)
    gradient_method : "autodiff", "parameter_shift" or "spsa"
    update_rule : "adam" or "spsa_gain_sequence"
    learning_rate : Adam learning rate (for example 0.03) for "adam"; None for "spsa_gain_sequence"
    spsa_settings : cerberjax.variational.optimization.SpsaSettings(a, c, A, alpha, gamma) when the gradient method is
        "spsa" or the update rule is "spsa_gain_sequence" (alpha = 0.602 and gamma = 0.101 are the standard exponents
        of Spall, not defaults); None otherwise
    measurement_noise_model : cerberqml.measurement_noise.MeasurementNoiseModel, or None for noise-free measurements
    batch_size : inputs per step, drawn without replacement at every step; None for the full batch
    key : JAX PRNG key of the batches, SPSA perturbations and noise (split into one key per seed); required for every
        method, so that a call is reproducible by its arguments

    Returns
    -------
    (parameters, loss_history, cumulative_circuit_evaluations): trained parameters with leading seed axis, the
    training loss before every step, shape (S, steps) (on the step's batch, from the measured numbers), and the
    cumulative number of circuit evaluations after every step, a NumPy integer array (S, steps).

    With "autodiff", "adam", no noise and the full batch the computation is the one of earlier versions
    (cerberjax.variational.optimization.minimize_independent_runs), with bit-for-bit identical results. All other cases
    run one compiled program per model structure, method, rule, number of steps, noise kind and batch size
    (jax.lax.scan over the steps, jax.vmap over the seeds); new data, learning rates, SPSA settings, noise levels and
    keys compile nothing.
    """
    optimization.check_gradient_method_options(gradient_method, update_rule, learning_rate, spsa_settings)
    measurement_noise.check_measurement_noise_model(measurement_noise_model)
    number_of_seeds, number_of_inputs = data_points.shape[:2]
    if batch_size is not None and not 1 <= batch_size <= number_of_inputs:
        raise ValueError(f"batch_size must be None or between 1 and {number_of_inputs}, got {batch_size}")
    if key is None:
        raise ValueError("an explicit PRNG key is required")
    depth = initial_parameters["circuit"].shape[1]
    generators = [operators.GENERATORS[name] for name in parametrized_circuits.STANDARD_LAYERS[layer_name]]
    per_step = optimization.get_evaluations_per_step(gradient_method, generators, depth,
                                                     number_of_inputs if batch_size is None else batch_size)
    evaluations = np.tile(per_step * np.arange(1, int(steps) + 1), (number_of_seeds, 1))
    if (gradient_method, update_rule, measurement_noise_model, batch_size) == ("autodiff", "adam", None, None):
        def cost(parameters, seed_data_points, seed_labels):
            """Cross entropy of one seed's classifier on its training data (layer and readout fixed by the closure)."""
            return get_training_loss(parameters, seed_data_points, seed_labels, layer_name, readout_name)

        parameters, loss_history = optimization.minimize_independent_runs(cost, initial_parameters, data_points,
                                                                          labels, steps=steps,
                                                                          learning_rate=learning_rate)
        return parameters, loss_history, evaluations

    noise_kind = None if measurement_noise_model is None else measurement_noise_model.kind
    noise_value = 0.0 if measurement_noise_model is None else float(measurement_noise_model.value)
    run = _get_compiled_measured_training(layer_name, readout_name, int(steps), gradient_method, update_rule,
                                          noise_kind, batch_size)
    rate = 0.0 if learning_rate is None else learning_rate
    parameters, loss_history = run(initial_parameters, data_points, labels, jnp.asarray(rate),
                                   optimization.get_spsa_setting_values(spsa_settings), jnp.asarray(noise_value),
                                   jax.random.split(key, number_of_seeds))
    return parameters, loss_history, evaluations


@lru_cache(maxsize=None)
def _get_compiled_measured_training(layer_name: str, readout_name: str, steps: int, gradient_method: str,
                                    update_rule: str, noise_kind: str | None, batch_size: int | None) -> Callable:
    """Compiled training with measured gradients, jax.jit(jax.vmap(run)) over a leading seed axis of the parameters,
    data, labels and keys; run(parameters, data_points, labels, learning_rate, spsa_values, noise_value, key) ->
    (parameters, loss_history). Every step draws its keys from fold_in(key, step); every circuit evaluation of a
    noisy measurement gets its own key (module header)."""
    layer = parametrized_circuits.STANDARD_LAYERS[layer_name]
    generators = tuple(operators.GENERATORS[name] for name in layer)

    def measure(angles, noise_value, measurement_key):
        """The measured numbers (K,) of one circuit with angles (L, P): populations or Bloch vector."""
        output_state = parametrized_circuits.get_circuit_output_state(angles, layer, None)
        if noise_kind is None:
            return readouts.get_readout_measurements(output_state[None], readout_name)[0]
        density_matrix = jnp.outer(output_state, jnp.conj(output_state))
        measured = measurement_noise.get_noisy_measured_density_matrix(density_matrix, noise_kind, noise_value,
                                                                       measurement_key)
        return readouts.get_readout_measurements(measured[None], readout_name)[0]

    def measure_inputs(theta, points, noise_value, measurement_key):
        """Measured numbers (B, K) of all inputs, one key per evaluation."""
        angles = data_reuploading.get_pulse_angles(theta, points)
        keys = jax.random.split(measurement_key, points.shape[0])
        return jax.vmap(lambda a, k: measure(a, noise_value, k))(angles, keys)

    def post_process(measured, readout_parameters, point_labels):
        scores = readouts.get_class_scores_from_measurements(measured, readout_parameters, readout_name)
        return loss_functions.get_cross_entropy(scores, point_labels)

    def estimate(parameters, points, point_labels, step_index, spsa_values, noise_value, step_key):
        """(loss, gradient) of one step with the chosen gradient method."""
        theta, readout_parameters = parameters["circuit"], parameters["readout"]
        measurement_key, shift_key, perturbation_key, perturbation_noise_key = jax.random.split(step_key, 4)
        if gradient_method == "autodiff":
            return jax.value_and_grad(lambda p: post_process(measure_inputs(p["circuit"], points, noise_value,
                                                                            measurement_key),
                                                             p["readout"], point_labels))(parameters)
        measured = measure_inputs(theta, points, noise_value, measurement_key)
        loss, (measured_gradient, readout_gradient) = jax.value_and_grad(post_process, argnums=(0, 1))(
            measured, readout_parameters, point_labels)
        if gradient_method == "parameter_shift":
            if noise_kind is None:
                jacobian = jax.vmap(lambda x: gradients.get_affine_parameter_shift_jacobian(
                    lambda a: measure(a, noise_value, None), theta, x, generators, None)[0])(points)
            else:
                jacobian = jax.vmap(lambda x, k: gradients.get_affine_parameter_shift_jacobian(
                    lambda a, evaluation_key: measure(a, noise_value, evaluation_key), theta, x, generators, k)[0])(
                    points, jax.random.split(shift_key, points.shape[0]))
            circuit_gradient = jnp.einsum("bk,bklpj->lpj", measured_gradient, jacobian)
        else:
            _, perturbation_size = gradients.get_spsa_gains(step_index, *spsa_values)
            cost = lambda t, k: post_process(measure_inputs(t, points, noise_value, k), readout_parameters,
                                             point_labels)
            circuit_gradient, _ = gradients.get_spsa_gradient(cost, theta, perturbation_size, perturbation_key,
                                                              perturbation_noise_key)
        return loss, {"circuit": circuit_gradient, "readout": readout_gradient}

    def run(initial_parameters, data_points, labels, learning_rate, spsa_values, noise_value, key):
        optimizer = optax.adam(learning_rate)

        def one_step(carry, step_index):
            parameters, optimizer_state = carry
            batch_key, step_key = jax.random.split(jax.random.fold_in(key, step_index))
            if batch_size is None:
                points, point_labels = data_points, labels
            else:
                chosen = jax.random.permutation(batch_key, data_points.shape[0])[:batch_size]
                points, point_labels = data_points[chosen], labels[chosen]
            loss, gradient = estimate(parameters, points, point_labels, step_index, spsa_values, noise_value,
                                      step_key)
            if update_rule == "adam":
                updates, optimizer_state = optimizer.update(gradient, optimizer_state, parameters)
                parameters = optax.apply_updates(parameters, updates)
            else:
                step_size, _ = gradients.get_spsa_gains(step_index, *spsa_values)
                parameters = jax.tree_util.tree_map(lambda x, g: x - step_size * g, parameters, gradient)
            return (parameters, optimizer_state), loss

        (parameters, _), loss_history = jax.lax.scan(one_step, (initial_parameters, optimizer.init(initial_parameters)),
                                                     jnp.arange(steps))
        return parameters, loss_history

    return jax.jit(jax.vmap(run, in_axes=(0, 0, 0, None, None, None, 0)))


@lru_cache(maxsize=None)
def _get_compiled_accuracy_function(layer_name: str, readout_name: str) -> Callable:
    """Compiled accuracy function (parameters, data_points, labels) -> accuracies (S,), vectorised over a leading seed
    axis of all three arguments.

    Implementation: jax.jit(jax.vmap(accuracy)); cached per model structure (layer_name, readout_name), so that it is
    traced once per structure and compiled once per array shape.
    """
    def accuracy(parameters, data_points, labels):
        """Accuracy of one seed's classifier on its data."""
        class_scores = get_classifier_scores(parameters, data_points, layer_name, readout_name)
        return loss_functions.get_accuracy(class_scores, labels)
    return jax.jit(jax.vmap(accuracy))


def evaluate_accuracy_for_seeds(parameters: dict, data_points: Array, labels: Array, layer_name: str,
                                readout_name: str) -> Array:
    """Accuracy A = (1/M) sum_i [argmax_c z_c(x_i) = y_i] of every seed's classifier on its own data.

    Parameters
    ----------
    parameters : dict with leading seed axis S
    data_points : array (S, M, D)
    labels : array (S, M)
    layer_name, readout_name : model structure

    Returns
    -------
    array (S,) real
    """
    return _get_compiled_accuracy_function(layer_name, readout_name)(parameters, data_points, labels)
