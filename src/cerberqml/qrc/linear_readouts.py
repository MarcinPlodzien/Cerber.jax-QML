"""
cerberqml.qrc.linear_readouts
=============================

The trained part of a reservoir computer: a linear map from measured features to the output.

Mathematics
-----------
Given a feature matrix S of shape (n_samples, n_features) (one row per input, e.g. the measured spin moments or the
recorded <F_z> values), the readout is

    y_hat = S w + w_0                                    (regression, one or several real outputs)
    z_c   = sum_a W_ca S_a + b_c,  class = argmax_c z_c   (classification)

Only w, w_0 (or W, b) are fitted; the quantum reservoir that produced S is never changed.

Ridge regression minimises sum_i (y_i - S_i w - w_0)^2 + lambda |w|^2 and has the closed-form solution

    w = (S_c^T S_c + lambda I)^(-1) S_c^T y_c,     w_0 = mean(y) - mean(S) w,

with column-centred S_c, y_c, so the offset w_0 is not penalised. Multinomial logistic regression (classification)
minimises the cross entropy of softmax(z) plus the penalty |W|^2 / (2 C), C being the inverse regularisation strength;
it has no closed form and is convex, so the optimum is unique.

Conventions
-----------
Features are numpy arrays (n_samples, n_features); targets (n_samples,) or (n_samples, n_outputs); labels integer
arrays (n_samples,).

Contents
--------
get_standardized_features(training_features, *other_features)   centring and scaling with training statistics
fit_ridge_regression(features, targets, ridge_penalty)          closed-form ridge weights (w, w_0)
RidgeReadout(ridge_penalty)                                     fit(features, targets), get_predictions(features)
LogisticReadout(inverse_regularisation_strength, maximum_iterations)
                                                                fit, get_predicted_classes, get_class_probabilities,
                                                                evaluate_accuracy

Implementation notes
--------------------
The ridge solution is computed with numpy.linalg.solve (no explicit inverse). The logistic regression is delegated to
scikit-learn's LogisticRegression (default lbfgs solver), on features standardised with the training statistics.
"""
from __future__ import annotations

import numpy as np


def get_standardized_features(training_features: np.ndarray, *other_features: np.ndarray) -> tuple[np.ndarray, ...]:
    """Centre and scale every feature, f -> (f - mu) / sigma, with the mean mu and standard deviation sigma of the
    training set only.

    Parameters
    ----------
    training_features : array (n_samples, n_features)
    other_features : any number of arrays (n_other, n_features) (validation, test)

    Returns
    -------
    tuple of the transformed training matrix followed by the transformed other matrices, so that no information from
    the test set enters the training. Features with zero variance are only centred (sigma replaced by 1).
    """
    mean, standard_deviation = training_features.mean(0), training_features.std(0)
    standard_deviation = np.where(standard_deviation > 0, standard_deviation, 1.0)
    return tuple((features - mean) / standard_deviation for features in (training_features, *other_features))


def fit_ridge_regression(features: np.ndarray, targets: np.ndarray,
                         ridge_penalty: float) -> tuple[np.ndarray, np.ndarray]:
    """Ridge-regression weights w = (S_c^T S_c + lambda I)^(-1) S_c^T y_c and offset w_0 = mean(y) - mean(S) w.

    Parameters
    ----------
    features : array S (n_samples, n_features)
    targets : array (n_samples,) or (n_samples, n_outputs); several outputs (e.g. many target functions in a capacity
        calculation) are fitted in one linear solve
    ridge_penalty : lambda >= 0

    Returns
    -------
    weights (n_features,) or (n_features, n_outputs), offset () or (n_outputs,)
    """
    feature_mean, target_mean = features.mean(0), targets.mean(0)
    centred_features, centred_targets = features - feature_mean, targets - target_mean   # offset is then not penalised
    regularised_gram = centred_features.T @ centred_features + ridge_penalty * np.eye(features.shape[1])
    weights = np.linalg.solve(regularised_gram, centred_features.T @ centred_targets)    # no explicit inverse
    return weights, target_mean - feature_mean @ weights


class RidgeReadout:
    """Linear regression readout y_hat = S w + w_0 fitted by ridge regression with penalty lambda = ridge_penalty.

    Attributes: ridge_penalty; weights and offset (None until `fit` is called).
    """

    def __init__(self, ridge_penalty: float) -> None:
        """Readout with penalty lambda = ridge_penalty, not yet fitted."""
        self.ridge_penalty = ridge_penalty
        self.weights: np.ndarray | None = None
        self.offset: np.ndarray | None = None

    def __repr__(self) -> str:
        return f"RidgeReadout(ridge_penalty={self.ridge_penalty!r})"

    def fit(self, features: np.ndarray, targets: np.ndarray) -> "RidgeReadout":
        """Fit w and w_0 (fit_ridge_regression) on features (n_samples, n_features) and targets; returns self."""
        self.weights, self.offset = fit_ridge_regression(np.asarray(features), np.asarray(targets), self.ridge_penalty)
        return self

    def get_predictions(self, features: np.ndarray) -> np.ndarray:
        """Predictions y_hat = S w + w_0 for features (n_samples, n_features); shape (n_samples,) or
        (n_samples, n_outputs)."""
        return np.asarray(features) @ self.weights + self.offset


class LogisticReadout:
    """Multinomial logistic-regression readout (classification) with the penalty |W|^2 / (2 C), C =
    inverse_regularisation_strength (scikit-learn LogisticRegression).

    Features are standardised with the training-set mean and standard deviation inside `fit`, which makes the penalty
    act equally on all features; the same transformation is applied to every later input.
    """

    def __init__(self, inverse_regularisation_strength: float, maximum_iterations: int) -> None:
        """Readout with inverse regularisation strength C and at most maximum_iterations solver iterations."""
        self.inverse_regularisation_strength = inverse_regularisation_strength
        self.maximum_iterations = maximum_iterations

    def __repr__(self) -> str:
        return (f"LogisticReadout(inverse_regularisation_strength={self.inverse_regularisation_strength!r}, "
                f"maximum_iterations={self.maximum_iterations!r})")

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "LogisticReadout":
        """Store the training mean and standard deviation, then fit W, b on the standardised features
        (n_samples, n_features) and integer labels (n_samples,); returns self."""
        from sklearn.linear_model import LogisticRegression
        features = np.asarray(features)
        self._mean, standard_deviation = features.mean(0), features.std(0)
        self._standard_deviation = np.where(standard_deviation > 0, standard_deviation, 1.0)   # constant features
        self._model = LogisticRegression(C=self.inverse_regularisation_strength,
                                         max_iter=self.maximum_iterations).fit(self._get_scaled(features), labels)
        return self

    def _get_scaled(self, features: np.ndarray) -> np.ndarray:
        """Standardise features with the training-set mean and standard deviation stored by fit,
        (f - mu) / sigma."""
        return (np.asarray(features) - self._mean) / self._standard_deviation

    def get_predicted_classes(self, features: np.ndarray) -> np.ndarray:
        """Predicted class labels argmax_c z_c, shape (n_samples,)."""
        return self._model.predict(self._get_scaled(features))

    def get_class_probabilities(self, features: np.ndarray) -> np.ndarray:
        """Class probabilities softmax(z), shape (n_samples, n_classes)."""
        return self._model.predict_proba(self._get_scaled(features))

    def evaluate_accuracy(self, features: np.ndarray, labels: np.ndarray) -> float:
        """Accuracy A = (1/M) sum_i [predicted class of sample i = labels_i], a Python float."""
        return float(np.mean(self.get_predicted_classes(features) == np.asarray(labels)))
