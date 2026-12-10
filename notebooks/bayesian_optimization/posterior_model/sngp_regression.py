"""SNGP for regression: probly's SNGP only does classification, this file adds regression.

Overview:
1. sngp(..., task="regression"): builds the SNGP model.
2. SNGPRegressionRepresenter: gives mean, AU and EU per point.
3. SNGPRegressionDecomposition: gives AU, EU and TU = AU + EU.
4. uncertainties(): mean, AU and EU for every method (SNGP, ensemble, dropout).
5. Optional: set_noise_variance() weights the GP layer with the noise.

The network must end in a linear layer with 2 outputs: mean and raw noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
import math
from typing import Any, Protocol, runtime_checkable

import torch
from torch import nn

from probly.layers.torch import SNGPLayer
from probly.method.sngp import SNGPPredictor, sngp as probly_sngp
from probly.predictor import predict
from probly.quantification import AdditiveDecomposition, decompose
from probly.quantification.decomposition.variance import SecondOrderVarianceDecomposition
from probly.representation.sample import Sample
from probly.representer import Representer, representer

TASKS = ("classification", "regression")
NUM_OUTPUTS = 2  # column 0: mean, column 1: raw noise level
MIN_VARIANCE = 1e-6


# 1. Transformation


@runtime_checkable
class SNGPRegressor[**In, Out](SNGPPredictor[In, Out], Protocol):
    """Name tag for SNGP models that do regression instead of classification."""


@cache
def _regression_class(cls: type) -> type:
    """Give the model the SNGPRegressor name tag, so probly knows it does regression."""
    subclass = type(f"Regression{cls.__name__}", (cls,), {"__module__": cls.__module__})
    SNGPRegressor.register(subclass)
    return subclass


def sngp(
    base: nn.Module,
    task: str = "classification",
    noise_variance: float | None = None,
    **kwargs: Any,  # noqa: ANN401
) -> nn.Module:
    """Turn a network into an SNGP model, for classification or regression.

    Args:
        base: The network. For regression its last layer needs 2 outputs: mean and noise.
        task: "classification" (probly's normal SNGP) or "regression".
        noise_variance: Optional. Weights the GP layer with the noise (see set_noise_variance).
        **kwargs: Passed on to probly's sngp, for example num_random_features.

    Returns:
        The SNGP model.
    """
    if task not in TASKS:
        msg = f"task must be one of {TASKS}, got {task!r}"
        raise ValueError(msg)
    if noise_variance is not None and task != "regression":
        msg = 'noise_variance is only used with task="regression"'
        raise ValueError(msg)
    model = probly_sngp(base, **kwargs)
    if task == "regression":
        model.__class__ = _regression_class(type(model))
        if noise_variance is not None:
            set_noise_variance(model, noise_variance)
    return model


# Optional: noise-weighted precision matrix


class NoiseWeightedSNGPLayer(SNGPLayer):
    """probly's SNGP layer, but it takes the noise of the data into account.
    Where there is reliable data, the model becomes more sure (EU gets smaller).
    """

    noise_variance: float

    def update_precision_matrix(self, phi: torch.Tensor) -> None:
        """Same as probly's version, but each data point is weighted with 1 / noise."""
        super().update_precision_matrix(phi / math.sqrt(self.noise_variance))


def set_noise_variance(model: nn.Module, noise_variance: float, x: torch.Tensor | None = None) -> None:
    """Tell the SNGP model how noisy the data is.

    Args:
        model: The SNGP regression model.
        noise_variance: How noisy one data point is.
        x: Optional. The training data, needed if the model is already trained.
    """
    if noise_variance <= 0:
        msg = f"noise_variance must be positive, got {noise_variance}"
        raise ValueError(msg)
    layers = [m for m in model.modules() if isinstance(m, SNGPLayer)]
    if not layers:
        msg = "model has no SNGP layer"
        raise ValueError(msg)
    for layer in layers:
        layer.__class__ = NoiseWeightedSNGPLayer
        layer.noise_variance = float(noise_variance)
    if x is None:
        return
    modes = [layer.training for layer in layers]
    for layer in layers:
        layer.reset_precision_matrix()
        layer.train()  # only the GP layers: in training mode they fill the precision matrix
    with torch.no_grad():
        model(x)
    for layer, mode in zip(layers, modes, strict=True):
        layer.train(mode)


def estimate_noise_variance(rep: Representer, x: torch.Tensor) -> float:
    """Guess how noisy the data is: the average AU over the points x."""
    with torch.no_grad():
        _, au, _ = uncertainties(rep, x)
    return au.mean().item()


# 2. Representer


@dataclass(frozen=True)
class GaussianRegressionRepresentation:
    """What SNGP says for each point: mean, AU (noise) and EU (model unsure)."""

    mean: torch.Tensor
    aleatoric_variance: torch.Tensor
    epistemic_variance: torch.Tensor


@representer.register(SNGPRegressor)
class SNGPRegressionRepresenter(Representer):
    """Asks the SNGP model and returns mean, AU and EU for each point."""

    def represent(self, x: torch.Tensor) -> GaussianRegressionRepresentation:
        """Get mean, AU and EU for the points x."""
        dist = predict(self.predictor, x)  # Gaussian over the outputs of the GP head
        if dist.mean.shape[-1] != NUM_OUTPUTS:
            msg = (
                f"SNGP regression needs a head with {NUM_OUTPUTS} outputs (mean, noise level), "
                f"got {dist.mean.shape[-1]}"
            )
            raise ValueError(msg)
        return GaussianRegressionRepresentation(
            mean=dist.mean[:, 0],
            aleatoric_variance=nn.functional.softplus(dist.mean[:, 1]) + MIN_VARIANCE,
            epistemic_variance=dist.var[:, 0],
        )


# 3. Decomposition


@decompose.register(GaussianRegressionRepresentation)
@dataclass(frozen=True, slots=True, weakref_slot=True, repr=False)
class SNGPRegressionDecomposition(AdditiveDecomposition):
    """Splits the uncertainty: AU = noise, EU = model unsure, TU = AU + EU."""

    representation: GaussianRegressionRepresentation

    @property
    def _aleatoric(self) -> torch.Tensor:
        return self.representation.aleatoric_variance

    @property
    def _epistemic(self) -> torch.Tensor:
        return self.representation.epistemic_variance


# One code path for every method


def uncertainties(rep: Representer, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Get mean, AU and EU for the points x. Works for SNGP, ensemble and dropout."""
    representation = rep.predict(x)
    if isinstance(representation, Sample):  # ensemble, dropout: several Gaussians per point
        mean = representation.tensor.mean.mean(dim=-1).squeeze(-1)
        dec = SecondOrderVarianceDecomposition(representation)  # variance, not probly's default entropy
    else:  # SNGP: one Gaussian per point
        mean = representation.mean
        dec = decompose(representation)
    return mean, dec.aleatoric.squeeze(-1), dec.epistemic.squeeze(-1)
