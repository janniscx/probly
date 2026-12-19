"""Bayesian optimization with probly models as surrogates.

The backend-agnostic helpers live here. The BoTorch bridge is in
:mod:`probly.bayesian_optimization.botorch` (needs the optional ``botorch`` dependency group).
"""

from __future__ import annotations

from ._common import UNCERTAINTIES, estimate_noise_variance, schedule_for, uncertainties

__all__ = [
    "UNCERTAINTIES",
    "estimate_noise_variance",
    "schedule_for",
    "uncertainties",
]
