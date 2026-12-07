"""Each precision must work from a fresh process, including the historical imports."""
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("precision", ["single", "double"])
def test_protocols_follow_cerber_configuration(precision):
    environment = dict(os.environ, CERBERJAX_PRECISION=precision, CERBERJAX_DEVICE="cpu")
    subprocess.run([sys.executable, "-W", "error::UserWarning", str(Path(__file__).resolve())],
                   env=environment, check=True)


def check_protocol_outputs():
    """Compare seeded reservoir and classifier states for exactly the same pulse angles."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from cerberjax import configuration
    from cerberjax.variational import parametrized_circuits
    from cerberqml import data_reuploading
    from cerberqml.qrc import static_reservoir, temporal_reservoir
    from cerberqml.variational import classifier_training, angle_error_ensembles, loss_functions

    assert jax.config.jax_enable_x64 == (configuration.get_precision() == "double")
    points = jnp.array([[0.2, 0.3], [0.7, -0.5]])
    parameters = classifier_training.prepare_initial_classifier_parameters(jax.random.key(42), 2, "calibrated", 2)
    circuit = parameters["circuit"]
    reservoir = static_reservoir.StaticReservoir(circuit[None, ..., 0], circuit[None, ..., 1:],
                                                 parametrized_circuits.STANDARD_LAYERS["quadratic"])
    pure = data_reuploading.get_reuploading_output_states(circuit, points, "quadratic")
    static = static_reservoir.get_output_states(reservoir, 1.0, points)
    np.testing.assert_allclose(static[:, 0], pure, atol=configuration.get_numerical_tolerance())
    nodes, weights = angle_error_ensembles.get_angle_error_quadrature_grid(0.0, 0.0, 0.0, 0.0)
    densities = angle_error_ensembles.get_ensemble_output_density_matrices(circuit, points, "quadratic", nodes, weights)
    np.testing.assert_allclose(densities, pure[:, :, None] * pure.conj()[:, None, :],
                               atol=configuration.get_numerical_tolerance())
    signals, _, temporal = temporal_reservoir.run_reservoir(
        temporal_reservoir.draw_reservoir_parameters(42, 1, 1.5), 0.3, points[:, 0], True, True, None)
    scores = classifier_training.get_classifier_scores(parameters, points, "quadratic", "calibrated")
    labels = jnp.array([0, 1])
    gradient = jax.grad(classifier_training.get_training_loss)(parameters, points, labels, "quadratic", "calibrated")
    for result in (pure, static, temporal, densities):
        assert result.dtype == configuration.get_complex_dtype()
        assert {device.platform for device in result.devices()} == {"cpu"}
    for result in (circuit, signals, scores, loss_functions.get_accuracy(scores, labels), gradient["circuit"]):
        assert result.dtype == configuration.get_real_dtype()
        assert np.isfinite(result).all()


if __name__ == "__main__":
    check_protocol_outputs()
