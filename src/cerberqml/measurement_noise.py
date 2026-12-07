"""
cerberqml.measurement_noise
===========================

Finite-statistics noise on the measured generalised Bloch vector of the qutrit, followed by the projection of the
reconstructed matrix onto the physical density matrices. Names and conventions are those of qrakenqml.measurement_noise
(at d = 3), so that the same noise model means the same thing in CerberQML and QrakenQML.

Model
-----
Tomography estimates the 8 Bloch components s_a = Tr(rho lambda_a) (Gell-Mann matrices lambda_a) from a finite number
of measurements. Their errors are modelled as independent Gaussian variables,

    s_a -> s_a + sigma_a xi_a ,      xi_a ~ N(0, 1),                                                   (1)

with one of two choices of sigma_a:

    "gaussian_bloch"   sigma_a = sigma, a common standard deviation (the readout-noise model of
                       variational.angle_error_ensembles.get_compiled_noisy_accuracy_function)
    "shots"            sigma_a = sqrt((Tr(rho lambda_a^2) - s_a^2) / N), the standard error of the mean of N projective
                       measurements of lambda_a (central-limit approximation of N shots per component)

The matrix rho' = rho + (1/2) sum_a sigma_a xi_a lambda_a is Hermitian with unit trace but can have negative
eigenvalues. It is replaced by the closest density matrix in the Frobenius norm: with rho' = V diag(mu) V^dagger, the
eigenvalues mu are projected onto the probability simplex, mu_i -> max(mu_i - t, 0) with the threshold t that restores
unit trace (Smolin, Gambetta and Smith, Phys. Rev. Lett. 108, 070502 (2012), doi:10.1103/PhysRevLett.108.070502; the
sorted simplex projection of Duchi, Shalev-Shwartz, Singer and Chandra, Proc. ICML 2008, 272,
doi:10.1145/1390156.1390191). Every measured number (populations, Bloch components) is then computed from the projected
matrix.

Conventions
-----------
A noise model is MeasurementNoiseModel(kind, value) with kind "gaussian_bloch" (value = sigma >= 0) or "shots"
(value = N >= 1), or None for noise-free measurements; it is always passed explicitly. Random keys are explicit.

Contents
--------
MEASUREMENT_NOISE_KINDS, MeasurementNoiseModel
check_measurement_noise_model(measurement_noise_model)
add_gaussian_noise_to_bloch_components(density_matrices, standard_deviations, key)   eq. (1), unprojected
get_projection_onto_density_matrices(hermitian_matrix)          closest density matrix
get_noisy_measured_density_matrix(density_matrix, noise_kind, noise_value, key)
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from cerberjax import configuration, operators

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

from cerberjax.configuration import COMPLEX_DTYPE   # the complex dtype of the chosen precision

Array = jax.Array

MEASUREMENT_NOISE_KINDS: tuple[str, ...] = ("gaussian_bloch", "shots")


class MeasurementNoiseModel(NamedTuple):
    """Measurement noise: kind "gaussian_bloch" (value = standard deviation sigma >= 0) or "shots" (value = number of
    shots N per Bloch component, >= 1)."""
    kind: str
    value: float


def check_measurement_noise_model(measurement_noise_model: MeasurementNoiseModel | None) -> None:
    """ValueError unless measurement_noise_model is None or a MeasurementNoiseModel with an admissible kind and
    value."""
    if measurement_noise_model is None:
        return
    if not isinstance(measurement_noise_model, MeasurementNoiseModel):
        raise ValueError("measurement_noise_model must be None or MeasurementNoiseModel(kind, value)")
    kind, value = measurement_noise_model
    if kind not in MEASUREMENT_NOISE_KINDS:
        raise ValueError(f"noise kind must be one of {MEASUREMENT_NOISE_KINDS}, got {kind!r}")
    if kind == "gaussian_bloch" and not value >= 0:
        raise ValueError(f"the standard deviation of 'gaussian_bloch' must be >= 0, got {value}")
    if kind == "shots" and not value >= 1:
        raise ValueError(f"the number of shots must be >= 1, got {value}")


def add_gaussian_noise_to_bloch_components(density_matrices: Array, standard_deviations: Array, key: Array) -> Array:
    """rho + (1/2) sum_a sigma_a xi_a lambda_a for density matrices (..., 3, 3), eq. (1), without projection.

    standard_deviations : scalar or real array broadcastable to (..., 8)
    """
    gell_mann = operators.get_gell_mann_matrices()
    noise = standard_deviations * jax.random.normal(key, density_matrices.shape[:-2] + (8,))
    return density_matrices + 0.5 * jnp.einsum("...a,aij->...ij", noise, gell_mann)


def get_projection_onto_density_matrices(hermitian_matrix: Array) -> Array:
    """Closest density matrix (Frobenius norm) to a Hermitian unit-trace matrix (3, 3) (module header).

    Implementation: jnp.linalg.eigh, sorted simplex projection of the eigenvalues (threshold t = (sum of the k largest
    - 1) / k for the largest k with mu_k > t), V diag(mu') V^dagger. A density matrix is returned unchanged up to
    rounding.
    """
    hermitian = 0.5 * (hermitian_matrix + jnp.conj(hermitian_matrix.T))
    eigenvalues, eigenvectors = jnp.linalg.eigh(hermitian)
    decreasing = -jnp.sort(-eigenvalues)
    partial_sums = jnp.cumsum(decreasing)
    kept = jnp.sum(decreasing > (partial_sums - 1) / jnp.arange(1, 4))         # k >= 1 for unit trace
    threshold = (partial_sums[kept - 1] - 1) / kept
    probabilities = jnp.maximum(eigenvalues - threshold, 0.0).astype(COMPLEX_DTYPE)
    return (eigenvectors * probabilities) @ jnp.conj(eigenvectors.T)


def get_noisy_measured_density_matrix(density_matrix: Array, noise_kind: str, noise_value: Array,
                                      key: Array) -> Array:
    """The density matrix reconstructed from noisy Bloch components and projected onto the density matrices.

    Parameters
    ----------
    density_matrix : complex (3, 3)
    noise_kind : "gaussian_bloch" or "shots" (static)
    noise_value : sigma or N (may be traced)
    key : JAX PRNG key
    """
    if noise_kind == "gaussian_bloch":
        standard_deviations = noise_value
    elif noise_kind == "shots":
        gell_mann = operators.get_gell_mann_matrices()
        bloch = jnp.real(jnp.einsum("aij,ji->a", gell_mann, density_matrix))
        second_moments = jnp.real(jnp.einsum("aij,ajk,ki->a", gell_mann, gell_mann, density_matrix))
        standard_deviations = jnp.sqrt(jnp.clip(second_moments - bloch ** 2, 0.0, None) / noise_value)
    else:
        raise ValueError(f"noise kind must be one of {MEASUREMENT_NOISE_KINDS}, got {noise_kind!r}")
    return get_projection_onto_density_matrices(
        add_gaussian_noise_to_bloch_components(density_matrix, standard_deviations, key))
