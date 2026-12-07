"""
cerberqml.qrc.echo_state_network
================================

A classical echo-state network, the reference model for the temporal quantum reservoir: a fixed random recurrent
network with a fading memory, read out by a trained linear map.

Mathematics
-----------
The network has N nodes with state x_k in R^N. For the input series u_1, u_2, ...,

    x_k = tanh(A x_{k-1} + v u_k + c),        x_0 = 0,

with a fixed random coupling matrix A (N x N), input weights v and offsets c (N). A is a Gaussian matrix rescaled to
the spectral radius rho (largest modulus of its eigenvalues); rho < 1 gives a fading memory in the usual regime
(Jaeger and Haas, Science 304, 78 (2004)). The input weights are uniform in [-s, s] with input scale s, and the offsets
uniform in [-0.5, 0.5]. All N node values are recorded in every cycle: N features per cycle.

Conventions
-----------
Parameters are a dictionary {"coupling": (N, N), "input_weights": (N,), "offsets": (N,)} drawn by
draw_network_parameters; the seed fixes the network. Stacked parameters carry a leading seed axis. Every signal is a
separate run from x_0 = 0, as every signal of the temporal quantum reservoir is a separate run from |m=+1>.

Contents
--------
draw_network_parameters(seed, number_of_nodes, spectral_radius, input_scale)            one network
draw_stacked_network_parameters(seeds, number_of_nodes, spectral_radius, input_scale)   several, leading seed axis
get_window_features_batch(stacked_parameters, signals, number_of_recorded_cycles)       S networks x n signals

Implementation notes
--------------------
jax.lax.scan over the cycles, jax.vmap over the signals and over the networks, compiled with jax.jit.
"""
from __future__ import annotations

from functools import partial
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from cerberjax import configuration

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array


def draw_network_parameters(seed: int, number_of_nodes: int, spectral_radius: float, input_scale: float) -> dict:
    """Random parameters of one echo-state network, drawn once and kept fixed.

    Returns numpy arrays
        coupling       (N, N)  Gaussian matrix rescaled to the spectral radius rho
        input_weights  (N,)    uniform in [-input_scale, input_scale]
        offsets        (N,)    uniform in [-0.5, 0.5]

    Implementation: np.random.default_rng(seed) with a fixed order of calls; the same seed gives the same network
    (the spectral radius and input scale only rescale it).
    """
    random_number_generator = np.random.default_rng(seed)
    coupling = random_number_generator.normal(size=(number_of_nodes, number_of_nodes))
    coupling *= spectral_radius / np.max(np.abs(np.linalg.eigvals(coupling)))
    input_weights = input_scale * random_number_generator.uniform(-1, 1, number_of_nodes)
    offsets = random_number_generator.uniform(-0.5, 0.5, number_of_nodes)
    return dict(coupling=coupling, input_weights=input_weights, offsets=offsets)


def draw_stacked_network_parameters(seeds: Sequence[int], number_of_nodes: int, spectral_radius: float,
                                    input_scale: float) -> dict:
    """Parameters of the networks with the given seeds as jax arrays with a leading seed axis."""
    draws = [draw_network_parameters(seed, number_of_nodes, spectral_radius, input_scale) for seed in seeds]
    return {name: jnp.asarray(np.stack([draw[name] for draw in draws])) for name in draws[0]}


@partial(jax.jit, static_argnames=("number_of_recorded_cycles",))
def get_window_features_batch(stacked_parameters: dict, signals: Array, number_of_recorded_cycles: int) -> Array:
    """Node values of the last `number_of_recorded_cycles` cycles for S networks and n signals per network.

    Parameters
    ----------
    stacked_parameters : network parameters with a leading seed axis (S networks)
    signals : array (S, n, T)
    number_of_recorded_cycles : W (static)

    Returns
    -------
    array (S, n, W N), cycle by cycle.
    """
    def features_of_one_signal(parameters, signal):
        def cycle(node_values, input_value):
            node_values = jnp.tanh(parameters["coupling"] @ node_values + parameters["input_weights"] * input_value
                                   + parameters["offsets"])
            return node_values, node_values

        initial_node_values = jnp.zeros(parameters["offsets"].shape[0])
        recorded = jax.lax.scan(cycle, initial_node_values, signal)[1]
        return recorded[-number_of_recorded_cycles:].reshape(-1)

    per_network = jax.vmap(features_of_one_signal, in_axes=(None, 0))
    return jax.vmap(per_network, in_axes=(0, 0))(stacked_parameters, signals)
