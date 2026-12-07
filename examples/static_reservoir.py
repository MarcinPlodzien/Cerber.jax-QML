"""
Static quantum reservoir on one qutrit
======================================

Task. The same three-ring data set as in variational_classifier.py.

Reservoir. K = 8 pulse sequences with random angles are drawn once and never trained. Every data point x is sent
through all K sequences, and the eight spin moments of each output state are recorded. One point therefore gives
N = 8 K = 64 numbers, its features.

Training. Only a linear readout of the features is fitted (logistic regression). The input scale s and the strength C
of the readout regularisation are chosen on a validation part of the training set. The test set is used once.

Run:  python examples/static_reservoir.py
"""
from cerberjax import configuration

configuration.set_precision("double")
configuration.set_device("cpu")

from cerberjax.variational import parametrized_circuits

from cerberqml import benchmark_datasets
from cerberqml.qrc import static_reservoir

dataset = benchmark_datasets.generate_task_dataset(task="annuli", seed=0, number_of_test_points=1000)
reservoir = static_reservoir.draw_random_reservoir(
    seed=0, number_of_sequences=8, depth=4, layer=parametrized_circuits.STANDARD_LAYERS["quadratic"],
    input_dimension=2)

for number_of_sequences in (1, 2, 4, 8):
    smaller_reservoir = static_reservoir.get_first_sequences(
        reservoir=reservoir, number_of_sequences=number_of_sequences)
    features_by_scale = {
        scale: tuple(static_reservoir.get_reservoir_features(
            reservoir=smaller_reservoir, scale=scale, inputs=inputs, feature_kind="complete")
            for inputs in (dataset.training_inputs, dataset.test_inputs))
        for scale in (0.25, 0.5, 1.0)}
    result = static_reservoir.evaluate_with_validated_hyperparameters(
        features_by_scale=features_by_scale, training_labels=dataset.training_labels,
        test_labels=dataset.test_labels, inverse_regularisation_strengths=(1.0, 10.0, 100.0),
        validation_fraction=0.25, record_scan=False)
    print(f"K = {number_of_sequences}, {8 * number_of_sequences:2d} features: test accuracy "
          f"{result['test_accuracy']:.3f} (s = {result['scale']}, C = {result['regularisation']})")
