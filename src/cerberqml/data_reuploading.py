"""
cerberqml.data_reuploading
==========================

Data re-uploading: the data point is written into the pulse angles of every layer of a parametrized qutrit circuit.

Mathematics
-----------
A data point x = (x_1, ..., x_D) enters the circuit through the pulse angles. Pulse p of layer l has the angle

    phi_lp(x) = theta_lp0 + sum_d theta_lpd x_d ,        l = 1..L, p = 1..P,

an affine function of the data with a trained offset theta_lp0 and trained weights theta_lpd. For a rotation phi_lp
is the rotation angle of exp(-i phi F_k), for the quadratic gate the angle of exp(-i phi F_y^2). The same x enters all
L * P pulses, each time with its own weights (re-uploading). The circuit (cerberjax.variational.parametrized_circuits)
maps |m=+1> to |psi(x)> = U_L(x) ... U_1(x) |m=+1>, U_l(x) = exp(-i phi_lP G_P) ... exp(-i phi_l1 G_1).

The general affine form used by the static reservoir and the angle-error ensembles is

    phi(x) = b + s sum_d W_d x_d                (get_affine_pulse_angles)

with offsets b, weights W and a common scale s; the re-uploading classifier has s = 1, b = theta_0, W = theta_{1..D}.

Because every gate exp(-i phi G) has a discrete spectrum, the populations of |psi(x)> are trigonometric polynomials
in x; with unit weights and one-dimensional x the largest frequency is L sum_p R_p, where R_p is the largest
eigenvalue gap of the generator of pulse p (R = 2 for a rotation, R = 1 for the quadratic gate): 7 L for the layer
"quadratic", 8 L for the layer "rotations".

Conventions
-----------
The encoding parameters of a circuit of depth L form an array theta of shape (L, P, 1 + D); index 0 of the last axis
is the offset theta_lp0, indices 1..D are the weights. Layers are named by the keys of
parametrized_circuits.STANDARD_LAYERS ("quadratic", "rotations"). States are in the basis (|m=+1>, |m=0>, |m=-1>).

Contents
--------
prepare_initial_encoding_parameters(key, depth, number_of_features, pulses_per_layer)   random initial theta
get_affine_pulse_angles(offsets, weights, scale, data_points)     phi = b + s W x
get_pulse_angles(encoding_parameters, data_points)                phi_lp(x) for one point or a batch
get_reuploading_output_states(encoding_parameters, data_points, layer_name)   |psi(x)> for a batch of points
get_encoding_parameter_gradient(angle_gradient, data_point)       chain rule d/dtheta_lpd = x_d d/dphi_lp
get_frequency_bound(depth, layer_name)                            largest frequency of the populations, unit weights
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from cerberjax import configuration
from cerberjax.variational import gradients, parametrized_circuits

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array


def prepare_initial_encoding_parameters(key: Array, depth: int, number_of_features: int,
                                        pulses_per_layer: int) -> Array:
    """Random initial encoding parameters theta of shape (depth, pulses_per_layer, 1 + number_of_features).

    Offsets theta_lp0 ~ U[-pi, pi] (every pulse angle is equally likely at the start); weights theta_lpd ~ N(0, 2/D)
    with D = number_of_features, so that the data term sum_d theta_lpd x_d is of order one for inputs in [-1, 1].

    Parameters
    ----------
    key : JAX PRNG key (the circuit part of a classifier key, see classifier_training)
    depth : number of layers L
    number_of_features : dimension D of a data point
    pulses_per_layer : number of pulses P per layer (4 for both standard layers)

    Returns
    -------
    array (L, P, 1 + D) real

    Implementation: the key is split into an offset key and a weight key, so that the same key gives the same initial
    parameters and results can be compared seed by seed.
    """
    offset_key, weight_key = jax.random.split(key)
    offsets = jax.random.uniform(offset_key, (depth, pulses_per_layer, 1), minval=-np.pi, maxval=np.pi)
    weights = np.sqrt(2.0 / number_of_features) * jax.random.normal(weight_key, (depth, pulses_per_layer,
                                                                                 number_of_features))
    return jnp.concatenate([offsets, weights], -1)


def get_affine_pulse_angles(offsets: Array, weights: Array, scale: float, data_points: Array) -> Array:
    """Pulse angles phi = b + s sum_d W_d x_d for every data point and every pulse.

    Parameters
    ----------
    offsets : array S of any shape (e.g. (L, P), or (K, L, P) for K sequences)
    weights : array S + (D,), the last axis indexes the features
    scale : the common input scale s (a float or a scalar array)
    data_points : array (D,) for one point or B + (D,) for a batch

    Returns
    -------
    array B + S: the leading axes of the data points followed by the shape of the offsets

    Implementation: jnp.tensordot over the feature axis of data_points and weights.
    """
    return offsets + scale * jnp.tensordot(data_points, weights, axes=([-1], [-1]))


def get_pulse_angles(encoding_parameters: Array, data_points: Array) -> Array:
    """Pulse angles phi_lp(x) = theta_lp0 + sum_d theta_lpd x_d.

    Parameters
    ----------
    encoding_parameters : array (L, P, 1 + D)
    data_points : array (D,) for one point or (n, D) for a batch

    Returns
    -------
    array (L, P) for one point, (n, L, P) for a batch

    Implementation: get_affine_pulse_angles with b = theta_0, W = theta_{1..D} and s = 1.
    """
    offsets, weights = encoding_parameters[..., 0], encoding_parameters[..., 1:]
    return get_affine_pulse_angles(offsets, weights, 1.0, data_points)


def get_reuploading_output_states(encoding_parameters: Array, data_points: Array, layer_name: str) -> Array:
    """Output state vectors |psi(x)> = U(x) |m=+1> for a batch of data points.

    Parameters
    ----------
    encoding_parameters : array (L, P, 1 + D)
    data_points : array (n, D)
    layer_name : key of parametrized_circuits.STANDARD_LAYERS (static)

    Returns
    -------
    array (n, 3) complex, state vectors in the basis (|m=+1>, |m=0>, |m=-1>)

    Implementation: the pulse angles of all points are computed at once, then the circuit of
    cerberjax.variational.parametrized_circuits is evaluated for every point with jax.vmap.
    """
    layer = parametrized_circuits.STANDARD_LAYERS[layer_name]
    pulse_angles = get_pulse_angles(encoding_parameters, data_points)          # (n, L, P)
    # initial_state None: every circuit starts in |m=+1>
    return jax.vmap(lambda angles: parametrized_circuits.get_circuit_output_state(angles, layer, None))(pulse_angles)


def get_encoding_parameter_gradient(angle_gradient: Array, data_point: Array) -> Array:
    """Gradient with respect to the encoding parameters from the gradient with respect to the pulse angles.

    Since phi_lp(x) = theta_lp0 + sum_d theta_lpd x_d, the chain rule gives d f / d theta_lpd = x_d d f / d phi_lp
    with x_0 = 1. The angle gradient can be obtained by the parameter-shift rule at the data point x; the derivatives
    with respect to all 1 + D parameters of a pulse then follow without further circuit evaluations.

    Parameters
    ----------
    angle_gradient : array (L, P), d f / d phi_lp at the data point
    data_point : array (D,)

    Returns
    -------
    array (L, P, 1 + D)
    """
    extended_point = jnp.concatenate([jnp.ones(1), jnp.asarray(data_point)])      # (x_0 = 1, x_1, ..., x_D)
    return angle_gradient[..., None] * extended_point


def get_frequency_bound(depth: int, layer_name: str) -> int:
    """Largest frequency omega_max = L sum_p R_p of a population as a function of a one-dimensional input when every
    pulse has weight 1.

    R_p is the largest eigenvalue gap of the generator of pulse p (cerberjax.variational.gradients.get_frequency_bound).
    Equals 7 L for "quadratic" and 8 L for "rotations".

    Parameters: depth L (int), layer_name (key of STANDARD_LAYERS). Returns an int.
    """
    layer = parametrized_circuits.STANDARD_LAYERS[layer_name]
    return depth * sum(gradients.get_frequency_bound(generator) for generator in layer)
