"""
Variational data re-uploading classifier on one qutrit
======================================================

Task. Points x = (x_1, x_2) on a square belong to one of three concentric rings (data set "annuli"). One qutrit has to
name the ring.

Circuit. The qutrit starts in |m=+1>. Each of the L = 4 layers applies four pulses, exp(-i phi F_x), exp(-i phi F_z),
exp(-i phi F_x) and exp(-i phi F_y^2). Every pulse angle depends on the data, phi = theta_0 + theta_1 x_1 + theta_2 x_2,
and the numbers theta are trained.

Readout. The populations p_c of the three levels give the class scores z_c = alpha_c p_c + beta_c ("calibrated"
readout, alpha and beta trained). The predicted class has the largest score.

Training. Adam minimises the cross entropy. Three independent trainings (seeds) run at the same time.

Run:  python examples/variational_classifier.py
Writes variational_classifier.png to the current directory.
"""
from cerberjax import configuration

# Precision and device have no default and are chosen before any other import from cerberjax or cerberqml.
configuration.set_precision("double")
configuration.set_device("cpu")

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cerberqml import benchmark_datasets
from cerberqml import plotting
from cerberqml.variational import classifier_training

TASK = "annuli"
DEPTH = 4                          # number of layers L
LAYER_NAME = "quadratic"           # pulses F_x, F_z, F_x, F_y^2; "rotations" replaces F_y^2 by F_z
READOUT_NAME = "calibrated"        # "fixed", "calibrated" or "hybrid"
SEEDS = (0, 1, 2)
NUMBER_OF_TEST_POINTS = 1000

# ---------------------------------------------------------------------------------------------------------- data
datasets = [benchmark_datasets.generate_task_dataset(task=TASK, seed=seed, number_of_test_points=NUMBER_OF_TEST_POINTS)
            for seed in SEEDS]
training_inputs = jnp.stack([dataset.training_inputs for dataset in datasets])      # (seeds, points, 2)
training_labels = jnp.stack([dataset.training_labels for dataset in datasets])      # (seeds, points)
test_inputs = jnp.stack([dataset.test_inputs for dataset in datasets])
test_labels = jnp.stack([dataset.test_labels for dataset in datasets])

# ------------------------------------------------------------------------------------------------------ training
initial_parameters = classifier_training.get_parameters_stacked_over_seeds([
    classifier_training.prepare_initial_classifier_parameters(
        key=jax.random.PRNGKey(10000 + seed), depth=DEPTH, readout_name=READOUT_NAME, number_of_features=2)
    for seed in SEEDS])
parameters, loss_history, _ = classifier_training.train_classifiers_for_seeds(
    initial_parameters=initial_parameters, data_points=training_inputs, labels=training_labels,
    layer_name=LAYER_NAME, readout_name=READOUT_NAME, steps=1500, gradient_method="autodiff", update_rule="adam",
    learning_rate=0.03, spsa_settings=None, measurement_noise_model=None, batch_size=None, key=jax.random.PRNGKey(0))

# ---------------------------------------------------------------------------------------------------- evaluation
number_of_parameters = classifier_training.get_number_of_classifier_parameters(
    depth=DEPTH, readout_name=READOUT_NAME, number_of_features=2, pulses_per_layer=4)
accuracies = classifier_training.evaluate_accuracy_for_seeds(
    parameters=parameters, data_points=test_inputs, labels=test_labels,
    layer_name=LAYER_NAME, readout_name=READOUT_NAME)
print(f"task {TASK}, {DEPTH} layers, {number_of_parameters} trained parameters")
for seed, accuracy, losses in zip(SEEDS, np.asarray(accuracies), np.asarray(loss_history)):
    print(f"seed {seed}: training loss {losses[0]:.3f} -> {losses[-1]:.3f}, test accuracy {accuracy:.3f}")

# -------------------------------------------------------------------------------------- decision regions, seed 0
parameters_of_first_seed = classifier_training.get_seed_parameters(parameters=parameters, seed_index=0)


def predict_classes(points):
    return np.asarray(classifier_training.get_predicted_classes(
        parameters=parameters_of_first_seed, data_points=jnp.asarray(points),
        layer_name=LAYER_NAME, readout_name=READOUT_NAME))


figure, axis = plt.subplots(figsize=(4, 4), constrained_layout=True)
plotting.plot_decision_regions(axis=axis, predict_classes=predict_classes, inputs=datasets[0].test_inputs,
                               labels=datasets[0].test_labels, points_per_axis=150, title=None)
figure.savefig("variational_classifier.png", dpi=150)
print("decision regions written to variational_classifier.png")
