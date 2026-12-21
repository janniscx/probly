"""Bayesian optimization with probly models as surrogates.

The backend-agnostic helpers live here. The BoTorch bridge is in
:mod:`probly.bayesian_optimization.botorch` (needs the optional ``botorch`` dependency group),
torch surrogate factories for deep ensembles, MC dropout and SNGP are in
:mod:`probly.bayesian_optimization.torch`, and SNGP regression is in
:mod:`probly.bayesian_optimization.torch_sngp`.
"""

from __future__ import annotations

from ._common import UNCERTAINTIES, SurrogateFactory, estimate_noise_variance, schedule_for, uncertainties

__all__ = [
    "UNCERTAINTIES",
    "SurrogateFactory",
    "estimate_noise_variance",
    "schedule_for",
    "uncertainties",
]
