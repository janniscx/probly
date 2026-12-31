"""=======================================
Bayesian Optimization with a Trial Log
=======================================

:class:`~probly.bayesian_optimization.torch_loop.BayesianOptimizer` searches for good parameters with
any probly model as the surrogate and writes every trial to a log file. This example tunes the
learning rate and the width of a pretend network, whose validation loss is a simple formula, so that
it runs in seconds.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
import sys
import tempfile

import matplotlib.pyplot as plt

from probly.bayesian_optimization import Range, Trial, read_log
from probly.bayesian_optimization.acquisition import RiskAwareUCB
from probly.bayesian_optimization.torch import TorchEnsembleSurrogate
from probly.bayesian_optimization.torch_loop import BayesianOptimizer

logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

# %%
# Objective
# ---------
#
# The objective gets a trial with its parameters and returns the value to optimize. It can also return
# a dictionary of metrics, which are only logged. ``trial.index`` can seed the training.


def train_and_validate(trial: Trial) -> tuple[float, dict[str, float]]:
    """Pretend to train a network that works best with a learning rate of 0.01 and a width of 64."""
    lr, width = trial.parameters["lr"], trial.parameters["width"]
    loss = 0.3 + 0.2 * (math.log10(lr) + 2) ** 2 + 0.1 * (math.log2(width) - 6) ** 2
    return loss, {"num_weights": width**2}


# %%
# Search
# ------
#
# The surrogate is a deep ensemble. The acquisition function rewards epistemic and penalizes aleatoric
# uncertainty. Leave ``acquisition`` out for expected improvement, or pass ``gp_surrogate`` from the
# same module as the surrogate for a Gaussian process baseline.

log_path = Path(tempfile.mkdtemp()) / "search.jsonl"
optimizer = BayesianOptimizer(
    parameters=[Range("lr", 1e-5, 1.0, log=True), Range("width", 8, 512, log=True, integer=True)],
    surrogate=TorchEnsembleSurrogate(num_members=5, steps=300),
    acquisition=lambda model, _: RiskAwareUCB(model, beta=1.0, lam=1.0),
    minimize=True,
    num_initial=6,
    log_path=log_path,
)
optimizer.run(train_and_validate, total_trials=16)
print("best:", optimizer.best_trial)

# %%
# Read the log
# ------------
#
# The log holds the settings of the run and all trials. An interrupted run continues from it when the
# optimizer is created with the same settings and ``resume=True``.

settings, trials = read_log(log_path)
losses = [trial.value for trial in trials]
best_so_far = [min(losses[: i + 1]) for i in range(len(losses))]

fig, ax = plt.subplots(figsize=(6, 3.5))
for source, color in [("sobol", "tab:gray"), ("bo", "tab:blue")]:
    chosen = [trial for trial in trials if trial.source == source]
    ax.scatter([t.index for t in chosen], [t.value for t in chosen], color=color, label=source)
ax.step(range(len(trials)), best_so_far, where="post", color="black", label="best so far")
ax.set(xlabel="trial", ylabel="validation loss")
ax.legend()
fig.tight_layout()
plt.show()
