"""
cerberqml.qrc.temporal_reservoir
================================

The temporal quantum reservoir on the qutrit (protocols B and C): a time series is fed into the qutrit cycle by
cycle, the state is not re-prepared between inputs, and a partial reset at the end of every cycle gives it a fading
memory of past inputs.

Mathematics
-----------
Protocol B. The input is a series u_1, u_2, ..., one number per clock cycle. One clock cycle consists of n_enc blocks
followed by one partial reset. Block j (j = 1..n_enc) contains five pulses,

    R_y(w_j u_k + b_j)                                               input pulse: the data enter through its angle
    R_x(alpha_j1), R_z(alpha_j2), R_x(alpha_j3), Q_y(alpha_j4)       fixed random pulses (never trained),

with R_a(phi) = exp(-i phi F_a) and Q_y(phi) = exp(-i phi F_y^2), and the reset is the partial reset
rho -> (1 - r) rho + r |m=+1><m=+1| (cerberjax.quantum_channels.apply_partial_reset). After every pulse the
expectation value <F_z> = p_{+1} - p_{-1} is recorded: 5 n_enc features per cycle. For comparison the eight Bloch
components s_a = Tr(rho lambda_a) are recorded after every block (8 n_enc per cycle), which would require state
tomography to measure.

Protocol C. The input is a rotation about z (the signal to be analysed), constant within a clock cycle, with
rotation angle phi_B = 1.5 u_k per pulse slot. It acts in every pulse slot simultaneously with the control pulse of
that slot: the generator of the slot is alpha G + phi_B F_z, where alpha G is the control generator (G = F_x, F_z or
F_y^2); the input slot of protocol B carries no control pulse. Each signal is a separate run from |m=+1>.

Idealisation: ideal unitary pulses, no relaxation, no measurement back-action, no measurement noise. The only
non-unitary element is the partial reset (and, optionally, a channel after every block), therefore the state is a
3 x 3 density matrix and every pulse acts as rho -> U rho U^dagger (cerberjax.gates.apply_unitary).

Conventions
-----------
Reservoir parameters are a dictionary {"w": (n_enc,), "b": (n_enc,), "alpha": (n_enc, 4)} drawn by
draw_reservoir_parameters; the seed fixes the reservoir. Stacked parameters carry a
leading seed axis. quadratic=False replaces Q_y(alpha_j4) by R_z(alpha_j4) (the reservoir without the quadratic gate);
sensing=True selects protocol C.

Contents
--------
PULSES_PER_BLOCK, INPUT_WEIGHT_SCALE, SENSING_ANGLE_PER_SLOT
draw_reservoir_parameters(seed, number_of_blocks, input_weight_scale)          random parameters of one reservoir
draw_stacked_reservoir_parameters(seeds, number_of_blocks, input_weight_scale)  several reservoirs, leading seed axis
get_seed_reservoir_parameters(stacked_parameters, seed_index)                  one reservoir from a stacked dictionary
get_rotation_about_vector(rotation_vector)              exp(-i phi_vec . F), a rotation about a tilted axis
get_block_unitaries(parameters, block_index, input_value, quadratic, sensing)  the five pulses of one block
run_reservoir(parameters, reset_fraction, inputs, quadratic, sensing, initial_density_matrix)   one run
run_reservoir_with_block_channel(..., block_superoperator)                     one run with a channel per block
run_reservoir_batch(stacked_parameters, reset_fraction, inputs, quadratic, sensing, initial_density_matrix)
get_waveform_features(parameters, reset_fraction, waveforms, quadratic, number_of_recorded_cycles)   protocol C
get_window_features_batch(stacked_parameters, reset_fraction, signals, quadratic, sensing, number_of_recorded_cycles)
                                                        window features of S reservoirs x n signals, one compiled call

Implementation notes
--------------------
The runs are compiled with jax.jit, the flags quadratic and sensing being static; the loop over cycles is
jax.lax.scan, the loops over blocks and pulses are Python loops unrolled at compile time.
"""
from __future__ import annotations

from functools import partial
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from cerberjax import configuration
from cerberjax import matrix_exponential
from cerberjax import expectation_values
from cerberjax import gates
from cerberjax import lindblad_dynamics
from cerberjax import measurement_models
from cerberjax import operators
from cerberjax import quantum_channels
from cerberjax import states

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array

PULSES_PER_BLOCK = 5
"""Pulses per block (input pulse, R_x, R_z, R_x, Q_y); each is followed by one <F_z> value."""
INPUT_WEIGHT_SCALE = 1.5
"""Standard deviation of the input weights w_j."""
SENSING_ANGLE_PER_SLOT = 1.5
"""Rotation angle about z of the signal per pulse slot for u_k = 1 (protocol C)."""


def draw_reservoir_parameters(seed: int, number_of_blocks: int, input_weight_scale: float) -> dict:
    """Random parameters of one reservoir, drawn once and kept fixed.

    Returns a dictionary of numpy arrays
        w      (n_enc,)     input weights,  w_j ~ N(0, input_weight_scale^2)
        b      (n_enc,)     input offsets,  b_j ~ U[-pi, pi]
        alpha  (n_enc, 4)   angles of R_x, R_z, R_x, Q_y in every block, ~ U[-pi, pi]
    with n_enc = number_of_blocks.

    Implementation: np.random.default_rng(seed) with a fixed order of calls, so the same seed gives the same reservoir.
    """
    random_number_generator = np.random.default_rng(seed)
    return dict(w=input_weight_scale * random_number_generator.normal(size=number_of_blocks),
                b=random_number_generator.uniform(-np.pi, np.pi, number_of_blocks),
                alpha=random_number_generator.uniform(-np.pi, np.pi, (number_of_blocks, 4)))


def draw_stacked_reservoir_parameters(seeds: Sequence[int], number_of_blocks: int,
                                      input_weight_scale: float) -> dict:
    """Parameters of the reservoirs with the given seeds (draw_reservoir_parameters) as jax arrays with a leading
    seed axis: w (S, n_enc), b (S, n_enc), alpha (S, n_enc, 4). Input of run_reservoir_batch."""
    draws = [draw_reservoir_parameters(seed, number_of_blocks, input_weight_scale) for seed in seeds]
    return {name: jnp.asarray(np.stack([draw[name] for draw in draws])) for name in draws[0]}


def get_seed_reservoir_parameters(stacked_parameters: dict, seed_index: int) -> dict:
    """Parameters of the reservoir with index `seed_index` along the leading seed axis of a stacked dictionary."""
    return {name: values[seed_index] for name, values in stacked_parameters.items()}


def get_rotation_about_vector(rotation_vector: Array) -> Array:
    """Rotation exp(-i phi_vec . F) by the angle phi = |phi_vec| about the axis phi_vec / phi.

    It describes a rotation pulse about a tilted axis, e.g. a control pulse about x applied while the signal rotation
    about z is present (protocol C).

    Formula: with G = phi_vec . F, the operator G / phi is a spin-1 component along a unit vector, so (G/phi)^3 = G/phi
    and exp(-i G) = I - i (sin phi / phi) G + ((cos phi - 1) / phi^2) G^2.

    Parameters: rotation_vector, array (3,) real. Returns: (3, 3) complex unitary.

    Implementation: sin(phi)/phi = sinc(phi/pi) and (cos phi - 1)/phi^2 = -sinc(phi/(2 pi))^2 / 2 (numpy convention
    sinc(t) = sin(pi t)/(pi t)), which keeps phi_vec = 0 regular and differentiable.
    """
    angle = jnp.sqrt(jnp.sum(rotation_vector ** 2))
    generator = (rotation_vector[0] * operators.F_X + rotation_vector[1] * operators.F_Y
                 + rotation_vector[2] * operators.F_Z)
    return (operators.IDENTITY - 1j * jnp.sinc(angle / jnp.pi) * generator
            - 0.5 * jnp.sinc(angle / (2 * jnp.pi)) ** 2 * (generator @ generator))


def get_block_unitaries(parameters: dict, block_index: int, input_value: Array, quadratic: bool,
                        sensing: bool) -> list[Array]:
    """The five unitaries of block j = block_index for the input value u_k, in the order in which they act.

    Protocol B (sensing=False):  R_y(w_j u_k + b_j), R_x(alpha_j1), R_z(alpha_j2), R_x(alpha_j3), Q_y(alpha_j4).
    Protocol C (sensing=True), phi_B = 1.5 u_k: the signal acts in every slot together with the control pulse,
        R_z(phi_B), exp(-i(alpha_j1 F_x + phi_B F_z)), R_z(alpha_j2 + phi_B), exp(-i(alpha_j3 F_x + phi_B F_z)),
        exp(-i(alpha_j4 F_y^2 + phi_B F_z)).
    quadratic=False replaces Q_y(alpha_j4) by R_z(alpha_j4) (in protocol C the last slot becomes R_z(alpha_j4 + phi_B)):
    the reservoir without the quadratic gate.

    Parameters
    ----------
    parameters : reservoir parameters {"w", "b", "alpha"} of one reservoir
    block_index : int, 0..n_enc-1
    input_value : real scalar u_k
    quadratic, sensing : bool

    Returns
    -------
    list of five (3, 3) complex unitaries
    """
    angles = parameters["alpha"][block_index]
    last_pulse = (gates.get_quadratic_gate_unitary(angles[3]) if quadratic
                  else gates.get_rotation_unitary("z", angles[3]))
    if sensing:
        signal_angle = SENSING_ANGLE_PER_SLOT * input_value
        unit_x, unit_z = jnp.array([1.0, 0.0, 0.0]), jnp.array([0.0, 0.0, 1.0])
        return [gates.get_rotation_unitary("z", signal_angle),                          # signal rotation alone
                get_rotation_about_vector(angles[0] * unit_x + signal_angle * unit_z),   # x pulse and signal together
                gates.get_rotation_unitary("z", angles[1] + signal_angle),              # z pulse and signal commute
                get_rotation_about_vector(angles[2] * unit_x + signal_angle * unit_z),
                # quadratic gate and signal together (they do not commute); without Q_y: R_z(alpha_j4 + phi_B)
                (matrix_exponential.expm(-1j * (angles[3] * operators.F_Y @ operators.F_Y + signal_angle * operators.F_Z))
                 if quadratic else gates.get_rotation_unitary("z", angles[3] + signal_angle))]
    input_angle = parameters["w"][block_index] * input_value + parameters["b"][block_index]    # the data enter here
    return [gates.get_rotation_unitary("y", input_angle),
            gates.get_rotation_unitary("x", angles[0]),
            gates.get_rotation_unitary("z", angles[1]),
            gates.get_rotation_unitary("x", angles[2]),
            last_pulse]


@partial(jax.jit, static_argnames=("quadratic", "sensing"))
def run_reservoir(parameters: dict, reset_fraction: Array, inputs: Array, quadratic: bool,
                  sensing: bool, initial_density_matrix: Array | None) -> tuple[Array, Array, Array]:
    """Run one reservoir on the input series `inputs` (shape (T,)).

    Per cycle k: apply the 5 n_enc pulses as rho -> U rho U^dagger, record <F_z> after every pulse and the Bloch
    vector after every block, then apply the partial reset rho -> (1 - r) rho + r |m=+1><m=+1| with r = reset_fraction.

    Parameters
    ----------
    parameters : reservoir parameters {"w", "b", "alpha"} of one reservoir
    reset_fraction : r in [0, 1]
    inputs : array (T,) real
    quadratic, sensing : bool (static)
    initial_density_matrix : (3, 3) density matrix, or None for |m=+1><m=+1|

    Returns
    -------
    f_z_signals       (T, 5 n_enc)  <F_z> after every pulse (the features)
    bloch_vectors     (T, 8 n_enc)  Bloch vector after every block (comparison readout)
    density_matrices  (T, 3, 3)     state at the end of every cycle, after the reset

    Implementation: run_reservoir_with_block_channel without a block channel; jax.lax.scan over cycles (compiled
    once, constant memory per step); the loop over blocks and pulses is unrolled at compile time because n_enc is
    fixed by the parameter shapes.
    """
    return run_reservoir_with_block_channel(parameters, reset_fraction, inputs, quadratic, sensing,
                                            initial_density_matrix, None)


@partial(jax.jit, static_argnames=("quadratic", "sensing"))
def run_reservoir_with_block_channel(parameters: dict, reset_fraction: Array, inputs: Array, quadratic: bool,
                                     sensing: bool, initial_density_matrix: Array | None,
                                     block_superoperator: Array | None) -> tuple[Array, Array, Array]:
    """As run_reservoir, with a channel rho -> E(rho) applied at the end of every block.

    The channel is given by its row-major (9, 9) superoperator, vec(E(rho)) = block_superoperator vec(rho)
    (cerberjax.lindblad_dynamics.apply_superoperator), or None for no channel. The <F_z> values of a block are
    recorded before the channel; the Bloch vector of the block and the input state of the next block include it.

    Returns (f_z_signals (T, 5 n_enc), bloch_vectors (T, 8 n_enc), density_matrices (T, 3, 3)).
    """
    number_of_blocks = parameters["alpha"].shape[0]
    if initial_density_matrix is None:
        initial_density_matrix = states.get_density_matrix(states.prepare_basis_state(+1))

    def clock_cycle(density_matrix, input_value):
        """One clock cycle for the input u_k: pulses with <F_z> after each, optional block channel, Bloch vector after
        each block, partial reset; returns the new state and the recorded (signals, Bloch vectors, state)."""
        f_z_signals, bloch_vectors = [], []
        for block_index in range(number_of_blocks):
            for unitary in get_block_unitaries(parameters, block_index, input_value, quadratic, sensing):
                # ideal pulse rho -> U rho U^dagger, then the noise-free expectation value <F_z>
                density_matrix = gates.apply_unitary(density_matrix, unitary)
                f_z_signals.append(measurement_models.measure_expectation_value(density_matrix, operators.F_Z, 0.0,
                                                                                None))
            if block_superoperator is not None:
                density_matrix = lindblad_dynamics.apply_superoperator(density_matrix, block_superoperator)
            bloch_vectors.append(expectation_values.get_bloch_vector(density_matrix))
        # partial reset to |m=+1> (target_state None)
        density_matrix = quantum_channels.apply_partial_reset(density_matrix, reset_fraction, None)
        return density_matrix, (jnp.stack(f_z_signals), jnp.concatenate(bloch_vectors), density_matrix)

    _, (f_z_signals, bloch_vectors, density_matrices) = jax.lax.scan(clock_cycle, initial_density_matrix, inputs)
    return f_z_signals, bloch_vectors, density_matrices


_run_reservoir_batch_compiled = jax.jit(jax.vmap(run_reservoir, in_axes=(0, None, 0, None, None, None)),
                                        static_argnums=(3, 4))
"""jax.jit(jax.vmap(run_reservoir)) over a leading seed axis of the parameters and the inputs."""


def run_reservoir_batch(stacked_parameters: dict, reset_fraction: Array, inputs: Array, quadratic: bool,
                        sensing: bool, initial_density_matrix: Array | None) -> tuple[Array, Array, Array]:
    """run_reservoir for S reservoirs at once, each with its own input series.

    Parameters
    ----------
    stacked_parameters : reservoir parameters with a leading seed axis (draw_stacked_reservoir_parameters)
    reset_fraction : r, shared
    inputs : array (S, T)
    quadratic, sensing : bool (static)
    initial_density_matrix : shared (3, 3) density matrix, or None for |m=+1><m=+1|

    Returns
    -------
    f_z_signals (S, T, 5 n_enc), bloch_vectors (S, T, 8 n_enc), density_matrices (S, T, 3, 3)

    Implementation: one compiled jax.vmap of run_reservoir (module-level, so compiled once per argument shapes).
    """
    return _run_reservoir_batch_compiled(stacked_parameters, reset_fraction, inputs, quadratic, sensing,
                                         initial_density_matrix)


@partial(jax.jit, static_argnames=("quadratic", "number_of_recorded_cycles"))
def get_waveform_features(parameters: dict, reset_fraction: Array, waveforms: Array, quadratic: bool,
                          number_of_recorded_cycles: int) -> Array:
    """Protocol C features of a batch of signals.

    Every row of `waveforms` (shape (n, T)) is a separate run from |m=+1> with the signal u_k in cycle k; the
    features are the <F_z> values of the last `number_of_recorded_cycles` cycles.

    Returns an array (n, number_of_recorded_cycles * 5 n_enc), cycle by cycle.
    Implementation: jax.vmap of run_reservoir (sensing=True) over the batch of signals.
    """
    f_z_signals = jax.vmap(lambda waveform: run_reservoir(parameters, reset_fraction, waveform, quadratic,
                                                          True, initial_density_matrix=None)[0])(waveforms)
    return f_z_signals[:, -number_of_recorded_cycles:, :].reshape(waveforms.shape[0], -1)


def _record_f_z_signals(parameters: dict, reset_fraction: Array, inputs: Array, quadratic: bool,
                        sensing: bool) -> Array:
    """<F_z> after every pulse of every cycle (T, 5 n_enc) for one run from |m=+1>, without the Bloch vectors and
    states of run_reservoir; the lean version used by get_window_features_batch (less memory under jax.vmap)."""
    number_of_blocks = parameters["alpha"].shape[0]

    def clock_cycle(density_matrix, input_value):
        recorded = []
        for block_index in range(number_of_blocks):
            for unitary in get_block_unitaries(parameters, block_index, input_value, quadratic, sensing):
                density_matrix = gates.apply_unitary(density_matrix, unitary)
                recorded.append(jnp.real(jnp.trace(density_matrix @ operators.F_Z)))
        density_matrix = quantum_channels.apply_partial_reset(density_matrix, reset_fraction, None)
        return density_matrix, jnp.stack(recorded)

    initial_density_matrix = states.get_density_matrix(states.prepare_basis_state(+1))
    return jax.lax.scan(clock_cycle, initial_density_matrix, inputs)[1]


@partial(jax.jit, static_argnames=("quadratic", "sensing", "number_of_recorded_cycles"))
def get_window_features_batch(stacked_parameters: dict, reset_fraction: Array, signals: Array, quadratic: bool,
                              sensing: bool, number_of_recorded_cycles: int) -> Array:
    """Window features of many reservoirs and many signals in one compiled call.

    Every signal (row of signals[s]) is a separate run of reservoir s from |m=+1>; the features are the <F_z> values
    of the last `number_of_recorded_cycles` cycles, cycle by cycle (as get_waveform_features).

    Parameters
    ----------
    stacked_parameters : reservoir parameters with a leading seed axis (draw_stacked_reservoir_parameters), S reservoirs
    reset_fraction : r, shared by all reservoirs (traced: a scan over r needs no new compilation)
    signals : array (S, n, T), the signals of every reservoir
    quadratic, sensing : bool (static)
    number_of_recorded_cycles : W (static)

    Returns
    -------
    array (S, n, W * 5 n_enc)

    Implementation: jax.vmap over the seeds of jax.vmap over the signals of a jax.lax.scan over the cycles; compiled
    once per (shapes, quadratic, sensing, W).
    """
    def features_of_one_signal(parameters, signal):
        recorded = _record_f_z_signals(parameters, reset_fraction, signal, quadratic, sensing)
        return recorded[-number_of_recorded_cycles:].reshape(-1)

    per_reservoir = jax.vmap(features_of_one_signal, in_axes=(None, 0))
    return jax.vmap(per_reservoir, in_axes=(0, 0))(stacked_parameters, signals)
