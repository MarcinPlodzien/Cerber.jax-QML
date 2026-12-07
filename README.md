# Cerber.jax-QML

**Quantum machine learning protocols on spin-1 qutrits, built on Cerber.jax.**

The package `cerberqml` contains two families of protocols for a single qutrit, together with their data sets,
readouts and figures of merit:
- variational data re-uploading classifiers, in which the pulse angles depend on the data and are trained,
- quantum reservoirs with fixed random pulses, in which only a linear readout is trained. The static reservoir
  processes independent data points, and the temporal reservoir processes signals.

The qutrit physics (operators, gates, channels, expectation values) comes from
[Cerber.jax](https://github.com/MarcinPlodzien/Cerber.jax). Its notebooks *quantum_mechanics_of_one_qutrit* and
*quantum_information_of_many_qutrits* introduce the physics.

## Installation

```bash
git clone https://github.com/MarcinPlodzien/Cerber.jax
git clone https://github.com/MarcinPlodzien/Cerber.jax-QML
pip install -e ./Cerber.jax
pip install -e "./Cerber.jax-QML[test]"
```

Requirements: Python 3.10 or newer, Cerber.jax, JAX, NumPy, scikit-learn, Matplotlib.

## Example

A classifier with two layers is trained on three concentric rings for three seeds.

```python
from cerberjax import configuration
configuration.set_precision("double")                  # required before any other import from cerberjax or cerberqml
configuration.set_device("cpu")

import jax
import jax.numpy as jnp
import numpy as np
from cerberqml import benchmark_datasets
from cerberqml.variational import classifier_training

seeds = (0, 1, 2)
datasets = [benchmark_datasets.generate_task_dataset("annuli", seed, 1000) for seed in seeds]
stack = lambda name: jnp.asarray(np.stack([getattr(dataset, name) for dataset in datasets]))

start = classifier_training.get_parameters_stacked_over_seeds(
    [classifier_training.prepare_initial_classifier_parameters(jax.random.PRNGKey(seed), 2, "calibrated", 2) for seed in seeds])
parameters, loss_history, evaluations = classifier_training.train_classifiers_for_seeds(
    start, stack("training_inputs"), stack("training_labels"), "quadratic", "calibrated", steps=500, learning_rate=0.03,
    gradient_method="autodiff", update_rule="adam", spsa_settings=None, measurement_noise_model=None,
    batch_size=None, key=jax.random.PRNGKey(0))
print(classifier_training.evaluate_accuracy_for_seeds(
    parameters, stack("test_inputs"), stack("test_labels"), "quadratic", "calibrated"))      # test accuracy per seed
```

## Protocols

**Variational data re-uploading.** The qutrit starts in $|m{=}{+}1\rangle$ and passes $L$ layers of four pulses. Every
pulse angle is an affine function of the data point $\mathbf x$,

$$\varphi_{lj}(\mathbf x)=\theta_{lj0}+\theta_{lj1}x_1+\theta_{lj2}x_2 .$$

The layer "quadratic" uses the pulses $\hat F_x,\hat F_z,\hat F_x,\hat F_y^2$. The layer "rotations" replaces the last
pulse by $\hat F_z$. The readout turns the populations or the spin moments into class scores, and Adam minimises the
cross entropy.

**Gradient methods.** `train_classifiers_for_seeds` takes the gradient method explicitly. "autodiff" differentiates
the simulated loss. "parameter_shift" and "spsa" use only quantities that can be measured, so they show what training
on the apparatus would cost (next section).

**Static reservoir.** $K$ random pulse sequences are drawn once. Each data point passes all sequences, and the measured
quantities of the output states are the features of a linear readout.

**Temporal reservoir.** One signal value enters per clock cycle as a pulse angle. A partial reset with fraction $r$ at
the end of each cycle,

$$\hat\rho\to(1-r)\hat\rho+r|{+}1\rangle\langle{+}1| ,$$

sets the memory time. The recorded values of $\langle\hat F_z\rangle$ are the features of a linear readout.

**Figures of merit.** Classification accuracy, the normalised root-mean-square error and the information processing
capacity are evaluated on test data that are not used for training.

## Training with measured gradients

On the apparatus only expectation values are measured: the populations $p_m$ or the Bloch components $s_a$ of the
output state. Two estimators of the gradient use nothing else. Both are in `cerberjax.variational.gradients`, and the
training loop is in `cerberqml.variational.classifier_training`. Names and conventions are those of QrakenQML.

**Parameter-shift rule.** If one pulse is $e^{-i\varphi \hat G}$, a measured value $f(\varphi)$ is a trigonometric
polynomial whose frequencies are the differences of the eigenvalues of $\hat G$. A spin-1 rotation (eigenvalues
$-1, 0, 1$, differences $\{1, 2\}$) gives

$$f(\varphi)=a_0+a_1\cos\varphi+b_1\sin\varphi+a_2\cos2\varphi+b_2\sin2\varphi .$$

With $h_\omega=-a_\omega\sin\omega\varphi+b_\omega\cos\omega\varphi$ the derivative is $f'=h_1+2h_2$, and a symmetric
difference gives $f(\varphi+s)-f(\varphi-s)=2\sin(s)h_1+2\sin(2s)h_2$. At $s=\pi/4$ this is $\sqrt2 h_1+2h_2$, at
$s=3\pi/4$ it is $\sqrt2 h_1-2h_2$. Solving for $h_1+2h_2$ gives the four-term rule

$$f'(\varphi)=\tfrac{2+\sqrt2}{4}\bigl[f(\varphi+\tfrac\pi4)-f(\varphi-\tfrac\pi4)\bigr]-\tfrac{2-\sqrt2}{4}\bigl[f(\varphi+\tfrac{3\pi}4)-f(\varphi-\tfrac{3\pi}4)\bigr].$$

The quadratic gate $e^{-i\varphi\hat F_y^2}$ (eigenvalues $0, 1, 1$, difference $\{1\}$) needs only the two-term rule
$f'=\tfrac12[f(\varphi+\tfrac\pi2)-f(\varphi-\tfrac\pi2)]$ (Mitarai et al., Phys. Rev. A 98, 032309 (2018),
[doi:10.1103/PhysRevA.98.032309](https://doi.org/10.1103/PhysRevA.98.032309); Schuld et al., Phys. Rev. A 99, 032331
(2019), [doi:10.1103/PhysRevA.99.032331](https://doi.org/10.1103/PhysRevA.99.032331)). Both rules are special cases of
the general rule of Wierichs et al., Quantum 6, 677 (2022),
[doi:10.22331/q-2022-03-30-677](https://doi.org/10.22331/q-2022-03-30-677). Since the pulse area
$\varphi_{lp}=\theta_{lp0}+\sum_j\theta_{lpj}x_j$ is affine in the parameters, the area is shifted and
$\partial f/\partial\theta_{lpj}=x_j\,\partial f/\partial\varphi_{lp}$ with $x_0=1$. One layer then costs
$3\times4+2=14$ shifted evaluations per input (16 for the rotations-only layer).

The cross entropy is not an expectation value, so the rule is not applied to it. The measured numbers $q$ are
differentiated by shifts, and the readout and the loss, classical functions of $q$, by the chain rule,
$\partial C/\partial\theta=\sum_k(\partial C/\partial q_k)(\partial q_k/\partial\theta)$. The readout parameters get
their exact gradient.

**SPSA.** Simultaneous perturbation (Spall, IEEE Trans. Autom. Control 37, 332 (1992),
[doi:10.1109/9.119632](https://doi.org/10.1109/9.119632)) perturbs all circuit parameters at once along a random
vector $\Delta$ of independent signs $\pm1$ and estimates
$\hat g_i=[C(\theta+c_k\Delta)-C(\theta-c_k\Delta)]/(2c_k\Delta_i)$ from two loss values, whatever the number of
parameters. The gains are $a_k=a/(k+1+A)^\alpha$ and $c_k=c/(k+1)^\gamma$. Spall recommends $\alpha=0.602$ and
$\gamma=0.101$ (Spall, IEEE Trans. Aerosp. Electron. Syst. 34, 817 (1998),
[doi:10.1109/7.705889](https://doi.org/10.1109/7.705889)); they are passed explicitly in
`SpsaSettings(a, c, A, alpha, gamma)`, as are $a$, $c$ and $A$. The estimate feeds either the plain update
$\theta\leftarrow\theta-a_k\hat g$ (`update_rule="spsa_gain_sequence"`) or Adam (`update_rule="adam"`). The readout parameters again get their exact gradient.

**Noise and mini-batches.** `measurement_noise_model` (module `cerberqml.measurement_noise`) adds Gaussian noise to the
8 Bloch components of every measured state, with a common standard deviation (`MeasurementNoiseModel("gaussian_bloch",
sigma)`) or the standard error of $N$ shots per component (`MeasurementNoiseModel("shots", N)`), and projects the
result onto the physical density matrices (Smolin, Gambetta and Smith,
Phys. Rev. Lett. 108, 070502 (2012), [doi:10.1103/PhysRevLett.108.070502](https://doi.org/10.1103/PhysRevLett.108.070502)).
`batch_size` draws a fixed number of inputs without replacement at every step. Pass `None` for noise-free
measurements and for the full batch. Every circuit evaluation draws its noise with its own key.

**Cost bookkeeping.** One circuit evaluation is one state preparation and tomography for one input at one parameter
setting. Per step and batch of $B$ inputs the parameter-shift gradient takes $B(1+14L)$ evaluations for the quadratic
layer and $B(1+16L)$ for the rotations: $14LB$ shifted evaluations and $B$ unshifted ones, which give the loss and
$\partial C/\partial q$. SPSA takes $3B$ (unperturbed and two perturbed settings), and automatic differentiation $B$
(the loss alone; its gradient cannot be measured). The training returns the cumulative count after every step. With
$n_{\rm set}$ tomography settings of cycle time $T_{\rm cyc}$, one evaluation takes $n_{\rm set}T_{\rm cyc}$ on the
apparatus.

```python
from cerberjax.variational import optimization

from cerberqml import measurement_noise

settings = optimization.SpsaSettings(a=0.3, c=0.1, A=10.0, alpha=0.602, gamma=0.101)
parameters, loss_history, evaluations = classifier_training.train_classifiers_for_seeds(
    start, stack("training_inputs"), stack("training_labels"), "quadratic", "calibrated", steps=500,
    gradient_method="spsa", update_rule="spsa_gain_sequence", learning_rate=None, spsa_settings=settings,
    measurement_noise_model=measurement_noise.MeasurementNoiseModel("gaussian_bloch", 0.02), batch_size=50,
    key=jax.random.PRNGKey(0))
```

## Modules

| module | contents |
|---|---|
| `benchmark_datasets` | annuli, spirals and checkerboard data sets, the wine data set, input grids |
| `data_reuploading` | encoding of data into pulse angles, output states, frequency bound |
| `variational.readouts` | fixed, calibrated and hybrid readouts |
| `variational.loss_functions` | cross entropy and accuracy |
| `variational.classifier_training` | training and evaluation for several seeds |
| `variational.angle_error_ensembles` | classifiers averaged over errors of the pulse angles |
| `measurement_noise` | Gaussian and shot noise on the measured Bloch vector, projection onto density matrices |
| `qrc.static_reservoir` | random pulse sequences and their features, hyperparameter selection on validation data |
| `qrc.temporal_reservoir` | reservoir with partial reset for signals, block channels with decoherence |
| `qrc.linear_readouts` | ridge regression and logistic regression |
| `qrc.processing_capacity` | Legendre targets and the information processing capacity |
| `qrc.time_series_tasks` | NARMA and Mackey-Glass series, pulse-pair, frequency and waveform tasks, data splits |
| `qrc.batched_readouts` | logistic readouts of many reservoirs trained at once |
| `qrc.echo_state_network` | classical echo-state network as a reference for the temporal reservoir |
| `hyperparameter_search` | selection of reservoir and readout hyperparameters on validation data with Optuna |
| `plotting` | data sets, decision regions and the population triangle |

## Tests

```bash
python -m pytest tests
```

## Conventions

The qutrit conventions (basis order, sign of the rotations, spin moments) are those of Cerber.jax, listed in its
`CONVENTIONS.md`. Precision and device have no default and are chosen with `cerberjax.configuration` before the import of
any other module. Functions take all arguments explicitly.

## Citation and licence

MIT licence. Please cite the software with the entry in `CITATION.cff`.
