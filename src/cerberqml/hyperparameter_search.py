"""
cerberqml.hyperparameter_search
===============================

Selection of continuous hyperparameters (memory parameters of reservoirs, regularisation constants of readouts) on
validation data with the tree-structured Parzen estimator (TPE) of Optuna.

Bayesian optimisation
---------------------
A hyperparameter vector x (here a reset fraction or spectral radius and a regularisation constant) determines a
validation error f(x) whose evaluation is expensive (it requires the reservoir features of all signals) and has no
gradient. Bayesian optimisation evaluates f at a sequence of points x_1, x_2, ..., each chosen from a probabilistic
model of f built from the previous evaluations, and returns the best point found. The model is used through an
acquisition function, here the expected improvement over a threshold y*,

    EI_{y*}(x) = integral max(y* - y, 0) p(y | x) dy .

Tree-structured Parzen estimator
--------------------------------
Instead of modelling p(y | x), TPE (Bergstra et al., NeurIPS 2011) models p(x | y) with two densities. The completed
trials are split at the gamma-quantile y* of their errors into a good group (y < y*) and the rest, and

    l(x) = p(x | y < y*),      g(x) = p(x | y >= y*)

are kernel (Parzen) density estimates over the points of each group. With these densities the expected improvement
is proportional to (gamma + (1 - gamma) g(x) / l(x))^(-1), so it is maximised by the point with the largest ratio
l(x) / g(x). In every trial TPE draws candidates from l, evaluates the ratio and proposes the best candidate. The
first n_startup trials are drawn uniformly (on a logarithmic scale where requested) to seed the densities.
Parameters on a logarithmic scale are modelled in log x, so that, for example, 1e-6 and 1e-5 are as far apart as 1e-2
and 1e-1. With multivariate=True the densities are joint over all parameters, which captures the correlation of a
memory parameter with the regularisation (Falkner et al., ICML 2018).

Protocol
--------
The search is run once per model and task on validation data only. The selected hyperparameters are then used to fit
the readout on all training data, and the test data are evaluated once. A fixed sampler seed makes the sequence of
trials reproducible for a deterministic objective.

Contents
--------
search_hyperparameters(objective, search_space, number_of_trials, number_of_startup_trials, sampler_seed)
    best hyperparameters (dict), their validation error, and the table of all trials (pandas DataFrame)

Conventions
-----------
search_space maps each name to (low, high, scale) with scale "log" or "linear". The objective takes a dict
{name: value} and returns the validation error to be minimised (a float; use 1 - accuracy for classification).

References
----------
J. Bergstra, R. Bardenet, Y. Bengio and B. Kegl, Algorithms for hyper-parameter optimization, NeurIPS 24 (2011).
T. Akiba, S. Sano, T. Yanase, T. Ohta and M. Koyama, Optuna: a next-generation hyperparameter optimization framework,
KDD 2019, doi:10.1145/3292500.3330701.
S. Falkner, A. Klein and F. Hutter, BOHB: robust and efficient hyperparameter optimization at scale, ICML 2018.
"""
from __future__ import annotations

from typing import Callable

import optuna
import pandas as pd


def search_hyperparameters(objective: Callable[[dict], float], search_space: dict, number_of_trials: int,
                           number_of_startup_trials: int, sampler_seed: int) -> tuple[dict, float, pd.DataFrame]:
    """Minimise objective(hyperparameters) over search_space with the multivariate TPE sampler of Optuna.

    objective: dict {name: value} -> validation error (float).
    search_space: {name: (low, high, "log" | "linear")}.
    number_of_trials: total number of evaluations of the objective; the first number_of_startup_trials are drawn
    uniformly (in log scale for "log") before TPE takes over.
    sampler_seed: seed of the sampler (reproducible sequence of trials).
    Returns (best hyperparameters, best validation error, DataFrame with one row per trial: number, value, and one
    column per hyperparameter).
    Implementation: optuna.create_study(direction="minimize") with TPESampler(multivariate=True, seed=sampler_seed);
    Optuna's own logging is reduced to warnings.
    """
    for name, (low, high, scale) in search_space.items():
        if scale not in ("log", "linear") or not low < high or (scale == "log" and low <= 0):
            raise ValueError(f"invalid search range for {name!r}: {(low, high, scale)}")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(n_startup_trials=number_of_startup_trials, seed=sampler_seed,
                                         multivariate=True)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    def optuna_objective(trial):
        """Draw every hyperparameter from its range and return the validation error."""
        values = {name: trial.suggest_float(name, low, high, log=(scale == "log"))
                  for name, (low, high, scale) in search_space.items()}
        return float(objective(values))

    study.optimize(optuna_objective, n_trials=number_of_trials)
    table = pd.DataFrame([dict(number=trial.number, value=trial.value, **trial.params) for trial in study.trials])
    return dict(study.best_params), float(study.best_value), table
