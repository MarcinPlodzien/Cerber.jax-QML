"""
cerberqml.plotting
==================

Plotting helpers shared by the notebooks: class colours, two-dimensional data sets, decision regions and the
population triangle (simplex) of a qutrit.

Population triangle
-------------------
The populations (p_{+1}, p_0, p_{-1}) of a qutrit state, p_m >= 0, sum_m p_m = 1, form a two-dimensional simplex. It
is drawn as an equilateral triangle of unit side with corners |m=+1> at (0, 0), |m=-1> at (1, 0) and |m=0> at
(1/2, sqrt(3)/2); a point has the coordinates

    (u, v) = (p_{-1} + p_0 / 2, (sqrt(3) / 2) p_0),

the barycentric combination of the corners with weights p_m.

Conventions
-----------
Class c (0, 1, 2) is drawn in CLASS_COLOURS[c]; the region predicted as class c in REGION_COLOURS[c]. Every function
takes the matplotlib axis to draw on as its first argument.

Contents
--------
CLASS_COLOURS, REGION_COLOURS
plot_dataset(axis, inputs, labels, title, marker_size)
plot_decision_regions(axis, predict_classes, inputs, labels, points_per_axis, title)
get_simplex_coordinates(populations)
plot_simplex_outline(axis)
"""
from __future__ import annotations

from typing import Callable

import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np

from .benchmark_datasets import get_input_grid

CLASS_COLOURS = np.array(["#1f77b4", "#ff7f0e", "#2ca02c"])
REGION_COLOURS = ["#aec7e8", "#ffbb78", "#98df8a"]


def plot_dataset(axis: matplotlib.axes.Axes, inputs: np.ndarray, labels: np.ndarray, title: str | None,
                 marker_size: float) -> None:
    """Scatter plot of a two-dimensional data set coloured by class, on the square [-1.1, 1.1]^2.

    Parameters
    ----------
    axis : matplotlib axis
    inputs : array (M, 2)
    labels : integer array (M,), values 0, 1, 2
    title : axis title, or None for no title
    marker_size : matplotlib marker size s
    """
    axis.scatter(inputs[:, 0], inputs[:, 1], c=CLASS_COLOURS[np.asarray(labels)], s=marker_size, lw=0)
    axis.set_aspect("equal"); axis.set_xlim(-1.1, 1.1); axis.set_ylim(-1.1, 1.1)
    axis.set_xlabel(r"$x_1$"); axis.set_ylabel(r"$x_2$")
    if title:
        axis.set_title(title)


def plot_decision_regions(axis: matplotlib.axes.Axes, predict_classes: Callable[[np.ndarray], np.ndarray],
                          inputs: np.ndarray | None, labels: np.ndarray | None, points_per_axis: int,
                          title: str | None) -> None:
    """Colour the square [-1.05, 1.05]^2 by the predicted class and optionally overlay a data set.

    Parameters
    ----------
    axis : matplotlib axis
    predict_classes : function mapping grid points (points_per_axis^2, 2) to integer labels (points_per_axis^2,)
    inputs, labels : data to overlay, arrays (M, 2) and (M,), or None and None for no data
    points_per_axis : resolution of the grid (get_input_grid)
    title : axis title, or None for no title
    """
    from matplotlib.colors import ListedColormap
    grid_points, first_coordinate, second_coordinate = get_input_grid(points_per_axis, 1.05)
    predicted = np.asarray(predict_classes(grid_points)).reshape(first_coordinate.shape)
    axis.pcolormesh(first_coordinate, second_coordinate, predicted, cmap=ListedColormap(REGION_COLOURS), vmin=-0.5,
                    vmax=2.5, shading="auto")
    if inputs is not None:
        axis.scatter(inputs[:, 0], inputs[:, 1], c=CLASS_COLOURS[np.asarray(labels)], s=4, lw=0)
    axis.set_aspect("equal"); axis.set_xlabel(r"$x_1$"); axis.set_ylabel(r"$x_2$")
    if title:
        axis.set_title(title)


def get_simplex_coordinates(populations: np.ndarray) -> np.ndarray:
    """Coordinates (u, v) = (p_{-1} + p_0 / 2, (sqrt(3) / 2) p_0) in the population triangle (module header).

    Parameters: populations, array (..., 3) ordered (p_{+1}, p_0, p_{-1}). Returns an array (..., 2).
    """
    populations = np.asarray(populations)
    return np.stack([populations[..., 2] + 0.5 * populations[..., 1], np.sqrt(3) / 2 * populations[..., 1]], -1)


def plot_simplex_outline(axis: matplotlib.axes.Axes, corner_label_fontsize: float) -> None:
    """Outline and corner labels |m=+1>, |m=0>, |m=-1> of the population triangle; equal aspect, no axes.

    Parameters: axis, the matplotlib axes to draw on; corner_label_fontsize, font size of the corner labels in points.
    """
    corners = get_simplex_coordinates(np.eye(3))
    axis.plot(*np.vstack([corners, corners[:1]]).T, "k-", lw=0.8)
    for (horizontal, vertical), corner_label, vertical_offset in zip(
            corners, [r"$|m{=}{+}1\rangle$", r"$|m{=}0\rangle$", r"$|m{=}{-}1\rangle$"], (-0.07, 0.04, -0.07)):
        axis.text(horizontal, vertical + vertical_offset, corner_label, ha="center", fontsize=corner_label_fontsize)
    axis.set_aspect("equal"); axis.axis("off")
