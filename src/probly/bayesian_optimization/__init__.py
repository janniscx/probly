"""Bayesian optimization with probly models as surrogates.

The backend-agnostic helpers live here. The BoTorch bridge is in
:mod:`probly.bayesian_optimization.botorch` (needs the optional ``botorch`` dependency group),
the optimization loop with its trial log is in :mod:`probly.bayesian_optimization.torch_loop`,
torch surrogate factories for deep ensembles, MC dropout and SNGP are in
:mod:`probly.bayesian_optimization.torch`, and SNGP regression is in
:mod:`probly.bayesian_optimization.torch_sngp`.
"""

from __future__ import annotations

from ._common import UNCERTAINTIES, SurrogateFactory, estimate_noise_variance, schedule_for, uncertainties
from ._trials import Range, Trial, read_log

__all__ = [
    "UNCERTAINTIES",
    "Range",
    "SurrogateFactory",
    "Trial",
    "estimate_noise_variance",
    "read_log",
    "schedule_for",
    "uncertainties",
]
