"""
cerberqml
=========

Learning protocols for one spin-1 qutrit simulated with cerberjax: the variational data re-uploading classifier
(cerberqml.variational), the static and the temporal quantum reservoir (cerberqml.qrc), the benchmark data sets and
plotting helpers.

Configuration
-------------
cerberqml never chooses the numerical precision or the device. They are set by the user, either through the
environment variables CERBERJAX_PRECISION (double | single) and CERBERJAX_DEVICE (default | cpu | gpu) before Python
starts, or through cerberjax.configuration.set_precision and set_device before any other module of cerberjax or
cerberqml is imported. Importing this package imports cerberjax.configuration, which reads the environment variables,
so that the choice is made before a data set or a protocol creates a JAX array.

Modules
-------
benchmark_datasets                 three-class data sets on the square, wine data
data_reuploading                   pulse angles affine in the data, circuit output states
plotting                           class colours, decision regions, population triangle
measurement_noise                  tomography noise on the Bloch vector, projection onto density matrices
variational.readouts               class scores from the measured populations or Bloch vector
variational.loss_functions         cross entropy and accuracy
variational.classifier_training    initial parameters, training over seeds, evaluation
variational.angle_error_ensembles  classifier averaged over systematic errors of the pulse angles
qrc.linear_readouts                ridge and logistic readouts
qrc.static_reservoir               fixed random re-uploading sequences (protocol A)
qrc.temporal_reservoir             qutrit with partial reset driven by a time series (protocols B and C)
qrc.time_series_tasks              input series, targets and signals for the temporal reservoir
qrc.processing_capacity            memory and information processing capacity
"""
from cerberjax import configuration
