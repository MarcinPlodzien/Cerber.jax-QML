"""
cerberqml.qrc
=============

Quantum reservoir computing with one qutrit: a fixed (untrained) quantum system maps the input to measured features,
and only a linear readout of these features is trained.

Modules
-------
linear_readouts        ridge regression and multinomial logistic regression on measured features
static_reservoir       protocol A: K fixed random re-uploading sequences, features from the output spin moments
temporal_reservoir     protocols B and C: a time series drives the qutrit cycle by cycle, with a partial reset
time_series_tasks      input series, regression targets, labelled signals and their evaluation
processing_capacity    memory and information processing capacity with Legendre-polynomial targets
"""
