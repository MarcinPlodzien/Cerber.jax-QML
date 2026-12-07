"""
cerberqml.variational
=====================

The variational re-uploading classifier: the encoding parameters of the circuit and the readout parameters are
trained together by gradient descent on the cross entropy.

Modules
-------
readouts                  class scores z_c from the measured populations or the Bloch vector of the output state
loss_functions            cross entropy and accuracy
classifier_training       initial parameters, prediction, training vectorised over seeds, evaluation
angle_error_ensembles     the classifier averaged over static relative errors of the pulse angles (Gauss-Hermite
                          quadrature), trained and evaluated on the averaged density matrices
"""
