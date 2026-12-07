"""
cerberqml.variational.loss_functions
====================================

Objective and figure of merit of a classifier with class scores z_c(x), c = 0, 1, 2.

Mathematics
-----------
    cross entropy   C = -(1/M) sum_i ln P(y_i | x_i),    P(c | x) = exp z_c(x) / sum_c' exp z_c'(x)
    accuracy        A = (1/M) sum_i [argmax_c z_c(x_i) = y_i]

The cross entropy is small when the probability assigned to the correct class is close to one for every point; it
is differentiable and is minimised in training. The accuracy is the fraction of correctly classified points and is
reported on the test set.

Contents
--------
get_cross_entropy(class_scores, labels)
get_accuracy(class_scores, labels)
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from cerberjax import configuration

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array


def get_cross_entropy(class_scores: Array, labels: Array) -> Array:
    """C = -(1/M) sum_i ln softmax(z(x_i))_{y_i}.

    Parameters: class_scores, array (M, 3) real; labels, integer array (M,). Returns a real scalar array.

    Implementation: jax.nn.log_softmax, which subtracts the largest score before exponentiating (no overflow for
    large scores) and gives ln P directly.
    """
    log_probabilities = jax.nn.log_softmax(class_scores, axis=-1)
    return -jnp.mean(jnp.take_along_axis(log_probabilities, labels[:, None], axis=-1))


def get_accuracy(class_scores: Array, labels: Array) -> Array:
    """A = (1/M) sum_i [argmax_c z_c(x_i) = y_i], the fraction of correctly classified points.

    Parameters: class_scores, array (M, 3) real; labels, integer array (M,). Returns a real scalar array whose dtype
    is the real dtype of the configured precision (the mean is taken in that dtype).
    """
    return jnp.mean(jnp.argmax(class_scores, axis=-1) == labels, dtype=jnp.asarray(0.0).dtype)
