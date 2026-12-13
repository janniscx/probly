"""SNGP regression building blocks for Bayesian optimization surrogates.

Extends ``probly``'s classification-oriented SNGP transformation to heteroscedastic
regression with three model variants matching the BO posterior-model workflow:

- ``"sngp"`` (:class:`TorchSNGPNet`): single 2-output :class:`SNGPLayer`
  predicting ``(mean, raw_noise)``.
- ``"sngp_split"`` (:class:`TorchSNGPSplitNet`): plain linear ``noise_head`` for
  aleatoric noise paired with a 1-output :class:`SNGPLayer` ``mean_head`` for
  epistemic GP variance.
- ``"sngp_noise"`` (:class:`TorchNoiseWeightedSNGPLayer`): SNGP regression whose
  GP precision matrix is weighted by ``1 / noise_variance``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
import math
from typing import Any, Literal, Protocol, cast, override, runtime_checkable

import torch
from torch import Tensor, nn

from probly.layers.torch import SNGPLayer
from probly.method.sngp import SNGPPredictor, sngp as probly_sngp
from probly.predictor import predict
from probly.quantification import AdditiveDecomposition, decompose
from probly.representation.representation import Representation
from probly.representer import Representer, representer

SNGPVariant = Literal["sngp", "sngp_split", "sngp_noise"]

_NUM_REGRESSION_OUTPUTS = 2
_DEFAULT_MIN_VARIANCE = 1e-6


@runtime_checkable
class TorchSNGPRegressor[**In, Out](SNGPPredictor[In, Out], Protocol):
    """Protocol tagging SNGP models configured for heteroscedastic regression."""


@cache
def _torch_regression_class(cls: type) -> type:
    """Create a cached subclass registered with :class:`TorchSNGPRegressor`."""
    subclass = type(f"TorchRegression{cls.__name__}", (cls,), {"__module__": cls.__module__})
    TorchSNGPRegressor.register(subclass)
    return subclass


class TorchSNGPNet(nn.Module):
    """Two-output MLP backbone whose final linear layer becomes an ``SNGPLayer``.

    Output column 0 is the predicted mean and column 1 is the raw aleatoric
    noise level (mapped through ``softplus`` to a positive variance).
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64) -> None:
        """Initialize the 2-output SNGP regression network.

        Args:
            input_dim: Input feature dimensionality ``d``.
            hidden_dim: Width of the two hidden ``Tanh`` layers.

        Raises:
            ValueError: If ``input_dim`` or ``hidden_dim`` is not positive.
        """
        if input_dim <= 0:
            msg = f"`input_dim` must be positive, got {input_dim}."
            raise ValueError(msg)
        if hidden_dim <= 0:
            msg = f"`hidden_dim` must be positive, got {hidden_dim}."
            raise ValueError(msg)
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.head = nn.Linear(hidden_dim, _NUM_REGRESSION_OUTPUTS)

    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        """Compute ``(mean, raw_noise)`` (and GP variance once wrapped by SNGP)."""
        return self.head(self.body(x))


class TorchSNGPSplitNet(nn.Module):
    """Split-head SNGP regression network with separate AU linear head and GP mean head.

    ``mean_head`` is registered after ``noise_head`` so ``probly.method.sngp.sngp``
    replaces only ``mean_head`` with a 1-output :class:`SNGPLayer` while
    ``noise_head`` remains a plain linear layer predicting raw aleatoric noise.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64) -> None:
        """Initialize the split-head SNGP regression network.

        Args:
            input_dim: Input feature dimensionality ``d``.
            hidden_dim: Width of the two hidden ``Tanh`` layers.

        Raises:
            ValueError: If ``input_dim`` or ``hidden_dim`` is not positive.
        """
        if input_dim <= 0:
            msg = f"`input_dim` must be positive, got {input_dim}."
            raise ValueError(msg)
        if hidden_dim <= 0:
            msg = f"`hidden_dim` must be positive, got {hidden_dim}."
            raise ValueError(msg)
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.noise_head = nn.Linear(hidden_dim, 1)
        self.mean_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        """Return ``(outputs, variance)`` after SNGP wrapping or raw outputs before."""
        h = self.body(x)
        noise = self.noise_head(h)
        gp = self.mean_head(h)
        if isinstance(gp, tuple):
            mean, var = gp
            outputs = torch.cat([mean, noise], dim=-1)
            variances = torch.cat([var, torch.full_like(var, 1e-12)], dim=-1)
            return outputs, variances
        return torch.cat([gp, noise], dim=-1)


class TorchNoiseWeightedSNGPLayer(SNGPLayer):
    """``SNGPLayer`` subclass that scales precision updates by ``1 / noise_variance``."""

    noise_variance: float

    @override
    def update_precision_matrix(self, phi: Tensor) -> None:
        """Accumulate noise-weighted random Fourier feature precision statistics."""
        super().update_precision_matrix(phi / math.sqrt(self.noise_variance))


def torch_set_noise_variance(
    model: nn.Module,
    noise_variance: float,
    x: Tensor | None = None,
) -> None:
    """Attach a positive observation noise variance to every ``SNGPLayer`` in ``model``.

    When ``x`` is provided, resets and refills the GP precision matrix in a
    single forward pass without altering the model's original training mode.

    Args:
        model: An SNGP regression model containing at least one :class:`SNGPLayer`.
        noise_variance: Strictly positive scalar observation noise variance.
        x: Optional training inputs used to recompute the weighted precision matrix.

    Raises:
        ValueError: If ``noise_variance <= 0`` or ``model`` has no ``SNGPLayer``.
    """
    if noise_variance <= 0:
        msg = f"`noise_variance` must be positive, got {noise_variance}."
        raise ValueError(msg)
    layers = [m for m in model.modules() if isinstance(m, SNGPLayer)]
    if not layers:
        msg = "Model has no SNGPLayer to weight with noise variance."
        raise ValueError(msg)
    for layer in layers:
        layer.__class__ = TorchNoiseWeightedSNGPLayer
        weighted_layer = cast("TorchNoiseWeightedSNGPLayer", layer)
        weighted_layer.noise_variance = float(noise_variance)
    if x is None:
        return
    modes = [layer.training for layer in layers]
    for layer in layers:
        layer.reset_precision_matrix()
        layer.train()
    try:
        with torch.no_grad():
            model(x)
    finally:
        for layer, mode in zip(layers, modes, strict=True):
            layer.train(mode)


def torch_estimate_noise_variance(
    model: nn.Module,
    x: Tensor,
    *,
    min_au_var: float = _DEFAULT_MIN_VARIANCE,
) -> float:
    """Estimate mean predicted aleatoric noise variance over ``x``.

    Args:
        model: A 2-output SNGP regression model returning ``(outputs, gp_var)``.
        x: Inputs of shape ``(N, d)`` on the model's device and dtype.
        min_au_var: Positive lower floor added to ``softplus(raw_noise)``.

    Returns:
        Mean predicted aleatoric variance across ``x`` as a Python float.
    """
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            outputs, _ = model(x)
            au_var = nn.functional.softplus(outputs[:, 1]) + min_au_var
            return float(au_var.mean().item())
    finally:
        model.train(was_training)


def torch_sngp_regression(
    base: nn.Module,
    *,
    noise_variance: float | None = None,
    **kwargs: Any,  # noqa: ANN401
) -> nn.Module:
    """Wrap a PyTorch regression network as a ``probly`` SNGP regression model.

    Applies :func:`probly.method.sngp.sngp`, removes spectral normalization from
    ``noise_head`` when ``base`` is a :class:`TorchSNGPSplitNet`, registers the
    resulting module under :class:`TorchSNGPRegressor` (enabling
    :func:`probly.representer.representer` and :func:`probly.quantification.decompose`),
    and optionally configures noise-weighted GP precision updates.

    Args:
        base: Regression network whose transformed forward returns 2 output
            columns ``(mean, raw_noise)``.
        noise_variance: Optional positive observation noise variance forwarded
            to :func:`torch_set_noise_variance`.
        **kwargs: Keyword arguments forwarded to :func:`probly.method.sngp.sngp`.

    Returns:
        Transformed SNGP regression ``nn.Module`` conforming to
        :class:`TorchSNGPRegressor`.
    """
    model = cast("nn.Module", probly_sngp(base, **kwargs))
    if isinstance(base, TorchSNGPSplitNet):
        noise_head = getattr(model, "noise_head", None)
        if isinstance(noise_head, nn.Module) and nn.utils.parametrize.is_parametrized(noise_head, "weight"):
            nn.utils.parametrize.remove_parametrizations(noise_head, "weight")
    model.__class__ = _torch_regression_class(type(model))
    if noise_variance is not None:
        torch_set_noise_variance(model, noise_variance)
    return model


@dataclass(frozen=True)
class TorchGaussianRegressionRepresentation(Representation):
    """Per-point regression prediction decomposed into mean, AU, and EU variance."""

    mean: Tensor
    aleatoric_variance: Tensor
    epistemic_variance: Tensor


@representer.register(TorchSNGPRegressor)
class TorchSNGPRegressionRepresenter(Representer[Any, Any, Any, TorchGaussianRegressionRepresentation]):
    """Representer extracting ``(mean, AU, EU)`` from a :class:`TorchSNGPRegressor`."""

    @override
    def represent(self, x: Tensor) -> TorchGaussianRegressionRepresentation:
        """Compute mean, aleatoric variance, and epistemic GP variance for ``x``."""
        dist = predict(self.predictor, x)
        if dist.mean.shape[-1] != _NUM_REGRESSION_OUTPUTS:
            msg = (
                f"SNGP regression needs {_NUM_REGRESSION_OUTPUTS} output columns "
                f"(mean, raw noise), got {dist.mean.shape[-1]}."
            )
            raise ValueError(msg)
        return TorchGaussianRegressionRepresentation(
            mean=dist.mean[:, 0],
            aleatoric_variance=nn.functional.softplus(dist.mean[:, 1]) + _DEFAULT_MIN_VARIANCE,
            epistemic_variance=dist.var[:, 0],
        )


@decompose.register(TorchGaussianRegressionRepresentation)
@dataclass(frozen=True, slots=True, weakref_slot=True, repr=False)
class TorchSNGPRegressionDecomposition(AdditiveDecomposition[Tensor, Tensor, Tensor]):
    """Additive variance decomposition (``TU = AU + EU``) for SNGP regression."""

    representation: TorchGaussianRegressionRepresentation

    @override
    @property
    def _aleatoric(self) -> Tensor:
        """Aleatoric (observation noise) variance."""
        return self.representation.aleatoric_variance

    @override
    @property
    def _epistemic(self) -> Tensor:
        """Epistemic (model) variance."""
        return self.representation.epistemic_variance
