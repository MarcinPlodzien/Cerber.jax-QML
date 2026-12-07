"""
cerberqml.benchmark_datasets
============================

Three-class benchmark data sets on the input square x = (x_1, x_2) in [-1, 1]^2, and the wine data set rescaled to
[-1, 1]^13.

Definitions
-----------
    task           difficulty   training points   class boundaries
    annuli         easy         600               three concentric rings, radii 0.45 and 0.75
    spirals        easy         600               three interleaved spiral arms, one turn, noise 0.04
    spirals2       hard         1000              three spiral arms, two turns, noise 0.03
    checkerboard   hard         1000              4 x 4 cells, class (i + j) mod 3 of cell (i, j)
    spirals3       -            1500              three spiral arms, three turns, noise 0.02

Annuli: the radius is r = sqrt(u) r_max with u ~ U[0, 1] (uniform in area inside the disc of radius r_max = 1) and
the polar angle t ~ U[0, 2 pi); the class is the ring index, the number of inner radii (0.45, 0.75) not above r.
Spirals: the class c is uniform in {0, 1, 2}, the arm parameter v ~ U[0.1, 1], and the point is
x = v (cos t, sin t) + sigma xi with t = 2 pi n_turns v + 2 pi c / 3 and xi ~ N(0, I_2).
Checkerboard: x uniform in [-1, 1]^2, cell indices i = floor(2 (x_1 + 1)), j = floor(2 (x_2 + 1)), class (i + j) mod 3.

Conventions
-----------
The training set of seed s is drawn with the JAX key PRNGKey(s), the test set with PRNGKey(1000 + s).
Inputs are arrays (number_of_points, 2), labels integer arrays (number_of_points,) with values 0, 1, 2.

Contents
--------
NUMBER_OF_CLASSES, TASKS, DIFFICULTY
Dataset                                                      training and test inputs and labels
generate_annuli(key, number_of_points, radii)                concentric rings
generate_spirals(key, number_of_points, number_of_turns, noise_standard_deviation)
generate_checkerboard(key, number_of_points)                 4 x 4 cells
generate_task_dataset(task, seed, number_of_test_points)     training and test set of a named task
get_input_grid(points_per_axis, half_width)                  regular grid for decision-region plots
get_wine_dataset(seed)                                       wine data, seeded 70/30 split, scaled to [-1, 1]

Implementation notes
--------------------
The generators use jax.random, so a key fixes the data set; generate_task_dataset returns numpy
arrays. The JAX dtypes follow cerberjax.configuration (float64 in double precision), which must be chosen before this
module is imported.
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from cerberjax import configuration

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array

NUMBER_OF_CLASSES = 3


class Dataset(NamedTuple):
    """Training and test data of one task and seed, as numpy arrays.

    training_inputs  (M, D) real      training_labels  (M,) integer class labels 0, 1, 2
    test_inputs      (M', D) real     test_labels      (M',) integer class labels
    """
    training_inputs: np.ndarray
    training_labels: np.ndarray
    test_inputs: np.ndarray
    test_labels: np.ndarray


def generate_annuli(key: Array, number_of_points: int, radii: tuple[float, ...]) -> tuple[Array, Array]:
    """Concentric rings: r = sqrt(u) radii[-1], u ~ U[0, 1], polar angle t ~ U[0, 2 pi); class = ring index.

    Parameters
    ----------
    key : JAX PRNG key
    number_of_points : int
    radii : (r_0, r_1, ..., r_max); the inner radii radii[1:-1] separate the classes, radii[-1] is the outer radius
        (the task "annuli" uses (0.0, 0.45, 0.75, 1.0))

    Returns
    -------
    inputs (number_of_points, 2) real, labels (number_of_points,) int32

    Implementation: the key is split into one key for u and one for t; the label is jnp.digitize(r, radii[1:-1]).
    """
    radius_key, angle_key = jax.random.split(key)
    radius = jnp.sqrt(jax.random.uniform(radius_key, (number_of_points,)) * radii[-1] ** 2)
    polar_angle = jax.random.uniform(angle_key, (number_of_points,), minval=0, maxval=2 * np.pi)
    inputs = jnp.stack([radius * jnp.cos(polar_angle), radius * jnp.sin(polar_angle)], -1)
    labels = jnp.digitize(radius, jnp.array(radii[1:-1]))
    return inputs, labels.astype(jnp.int32)


def generate_spirals(key: Array, number_of_points: int, number_of_turns: float,
                     noise_standard_deviation: float) -> tuple[Array, Array]:
    """Three interleaved spiral arms: x = v (cos t, sin t) + sigma xi, t = 2 pi n_turns v + 2 pi c / 3.

    The class c is uniform in {0, 1, 2}, the arm parameter v ~ U[0.1, 1], xi ~ N(0, I_2), n_turns = number_of_turns
    and sigma = noise_standard_deviation.

    Parameters
    ----------
    key : JAX PRNG key
    number_of_points : int
    number_of_turns : float, turns of every arm between v = 0 and v = 1
    noise_standard_deviation : float

    Returns
    -------
    inputs (number_of_points, 2) real, labels (number_of_points,) int32

    Implementation: the key is split into three keys (labels, arm parameter, noise), in this order.
    """
    label_key, arm_key, noise_key = jax.random.split(key, 3)
    labels = jax.random.randint(label_key, (number_of_points,), 0, 3)
    arm_parameter = jax.random.uniform(arm_key, (number_of_points,), minval=0.1, maxval=1.0)
    polar_angle = 2 * np.pi * number_of_turns * arm_parameter + 2 * np.pi * labels / 3
    inputs = (jnp.stack([arm_parameter * jnp.cos(polar_angle), arm_parameter * jnp.sin(polar_angle)], -1)
              + noise_standard_deviation * jax.random.normal(noise_key, (number_of_points, 2)))
    return inputs, labels.astype(jnp.int32)


def generate_checkerboard(key: Array, number_of_points: int) -> tuple[Array, Array]:
    """Uniform points on [-1, 1]^2 in 4 x 4 cells (i, j), i = floor(2 (x_1 + 1)), j = floor(2 (x_2 + 1));
    class (i + j) mod 3.

    Returns inputs (number_of_points, 2) real and labels (number_of_points,) int32.
    """
    inputs = jax.random.uniform(key, (number_of_points, 2), minval=-1, maxval=1)
    cell_row = jnp.floor(2 * (inputs[:, 0] + 1)).astype(int)
    cell_column = jnp.floor(2 * (inputs[:, 1] + 1)).astype(int)
    return inputs, ((cell_row + cell_column) % 3).astype(jnp.int32)


TASKS: dict[str, tuple[Callable, int]] = {
    "annuli": (lambda key, number_of_points: generate_annuli(key, number_of_points, (0.0, 0.45, 0.75, 1.0)), 600),
    "spirals": (lambda key, number_of_points: generate_spirals(key, number_of_points, 1.0, 0.04), 600),
    "spirals2": (lambda key, number_of_points: generate_spirals(key, number_of_points, 2.0, 0.03), 1000),
    "checkerboard": (generate_checkerboard, 1000),
    "spirals3": (lambda key, number_of_points: generate_spirals(key, number_of_points, 3.0, 0.02), 1500),
}
"""Generator (key, number_of_points) -> (inputs, labels) and number of training points of each task."""

DIFFICULTY: dict[str, str] = {"annuli": "easy", "spirals": "easy", "spirals2": "hard", "checkerboard": "hard"}
"""Difficulty of the four tasks."""


def generate_task_dataset(task: str, seed: int, number_of_test_points: int) -> Dataset:
    """Training set (key PRNGKey(seed), TASKS[task][1] points) and test set (key PRNGKey(1000 + seed),
    number_of_test_points points) of the task named `task` (a key of TASKS).

    Returns a Dataset of numpy arrays: inputs (M, 2), labels (M,).
    """
    generate, number_of_training_points = TASKS[task]
    training_inputs, training_labels = generate(jax.random.PRNGKey(seed), number_of_training_points)
    test_inputs, test_labels = generate(jax.random.PRNGKey(1000 + seed), number_of_test_points)
    return Dataset(*(np.asarray(array) for array in (training_inputs, training_labels, test_inputs, test_labels)))


def get_input_grid(points_per_axis: int, half_width: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Regular grid over the square [-half_width, half_width]^2 for decision-region plots.

    Returns
    -------
    grid_points (points_per_axis^2, 2), and the two meshgrid arrays (points_per_axis, points_per_axis) of the first
    and of the second coordinate (np.meshgrid convention: the first coordinate varies along the columns).
    """
    axis_values = np.linspace(-half_width, half_width, points_per_axis)
    first_coordinate, second_coordinate = np.meshgrid(axis_values, axis_values)
    return (np.stack([first_coordinate.ravel(), second_coordinate.ravel()], -1), first_coordinate,
            second_coordinate)


def get_wine_dataset(seed: int) -> Dataset:
    """The wine data set (178 samples, 13 features, 3 classes; scikit-learn) with a seeded 70/30 split.

    The rows are permuted by np.random.default_rng(seed).permutation; the first 70 % (124 rows) form the training set.
    Every feature is mapped affinely to [-1, 1] with the minimum and maximum of the training rows only
    (MinMaxScaler fitted on the training rows), so test values outside the training range fall outside [-1, 1].

    Returns a Dataset: inputs (124, 13) and (54, 13), labels (124,) and (54,).
    """
    from sklearn.datasets import load_wine
    from sklearn.preprocessing import MinMaxScaler

    data = load_wine()
    indices = np.random.default_rng(seed).permutation(len(data.target))
    split = int(0.7 * len(indices))
    training_rows, test_rows = indices[:split], indices[split:]
    scaler = MinMaxScaler(feature_range=(-1, 1)).fit(data.data[training_rows])
    return Dataset(scaler.transform(data.data[training_rows]), data.target[training_rows],
                   scaler.transform(data.data[test_rows]), data.target[test_rows])
