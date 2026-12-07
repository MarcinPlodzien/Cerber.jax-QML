"""
Temporal quantum reservoir on one qutrit
========================================

Input. A series of independent random numbers u_k in [-1, 1], one per clock cycle.

Reservoir. The qutrit is never prepared again between inputs. In every cycle the value u_k sets the angle of an input
pulse in each of n_enc = 4 blocks of fixed random pulses. At the end of the cycle the fraction r of the state is reset
to |m=+1>, so that old inputs fade. The expectation value <F_z> after each of the 20 pulses gives the features.

Training. A linear readout (ridge regression) of the features of cycle k is fitted to a target series.

Two targets are used. The delayed input u_{k-d} shows how many cycles the qutrit remembers. The NARMA2 series depends
nonlinearly on past inputs and on its own past. The error is the root-mean-square error divided by the standard
deviation of the target, so 0 is perfect and 1 means that the readout does no better than the mean.

Run:  python examples/temporal_reservoir.py
"""
from cerberjax import configuration

configuration.set_precision("double")
configuration.set_device("cpu")

import jax.numpy as jnp
import numpy as np

from cerberqml.qrc import temporal_reservoir
from cerberqml.qrc import time_series_tasks

WASHOUT, TRAINING_CYCLES, TEST_CYCLES = 100, 2000, 1000
RIDGE_PENALTY = 1e-6

inputs = time_series_tasks.generate_input_series(seed=0, length=WASHOUT + TRAINING_CYCLES + TEST_CYCLES)
parameters = temporal_reservoir.draw_reservoir_parameters(
    seed=0, number_of_blocks=4, input_weight_scale=temporal_reservoir.INPUT_WEIGHT_SCALE)
targets = {f"input delayed by {delay}": time_series_tasks.get_delayed_series(series=inputs, delay=delay)
           for delay in (0, 1, 2, 4, 8)}
targets["NARMA2"] = time_series_tasks.generate_narma2_series(inputs=inputs)

for reset_fraction in (0.2, 0.6):
    f_z_signals, _, _ = temporal_reservoir.run_reservoir(
        parameters=parameters, reset_fraction=reset_fraction, inputs=jnp.asarray(inputs),
        quadratic=True, sensing=False, initial_density_matrix=None)
    print(f"reset fraction r = {reset_fraction}, {f_z_signals.shape[1]} features per cycle")
    for name, target in targets.items():
        error = time_series_tasks.evaluate_normalized_rmse(
            features=np.asarray(f_z_signals), targets=target, ridge_penalty=RIDGE_PENALTY, washout=WASHOUT,
            training_cycles=TRAINING_CYCLES, test_cycles=TEST_CYCLES)
        print(f"    {name:20s} normalised error {error:.3f}")
