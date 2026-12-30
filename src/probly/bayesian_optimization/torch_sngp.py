"""SNGP regression for torch, used as a surrogate model for Bayesian optimization.

:func:`~probly.method.sngp.sngp` covers classification only, as does the paper it is based on
(:cite:`liuSimplePrincipled2020`). This module adds a regression variant: the network has two
outputs, the mean and a raw noise level, and the SNGP output layer puts a Gaussian over both.
The GP posterior variance of the mean is the epistemic uncertainty, the predicted noise the
aleatoric uncertainty (:cite:`kendallWhatUncertainties2017`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Protocol, cast, override, runtime_checkable

import torch
from torch import nn

from probly.layers.torch import SNGPLayer
from probly.method.sngp import SNGPPredictor, sngp
from probly.predictor import predict
from probly.quantification import decompose
from probly.quantification.decomposition.decomposition import AdditiveDecomposition
from probly.representation.distribution import GaussianDistribution
from probly.representer import Representer, representer

SNGP_REGRESSION_NUM_OUTPUTS = 2
"""Number of outputs of an SNGP regression head: the mean and the raw (pre-softplus) noise level."""

MIN_VARIANCE = 1e-6
"""Lower bound added to the softplus of the raw noise level."""


@runtime_checkable
class SNGPRegressor[**In, Out: GaussianDistribution](SNGPPredictor[In, Out], Protocol):
    """An SNGP predictor for heteroscedastic regression.

    The wrapped network outputs two values per input: the mean and a raw noise level. The GP
    output layer puts a Gaussian over both, whose variance on the mean output is the epistemic
    uncertainty.
    """


class TorchNoiseWeightedSNGPLayer(SNGPLayer):
    """SNGP layer whose precision-matrix update is weighted with the inverse noise variance.

    For a Gaussian likelihood with noise variance ``sigma^2``, the Hessian factor
    ``p_hat * (1 - p_hat)`` of Eq. 9 in :cite:`liuSimplePrincipled2020` becomes
    ``1 / sigma^2``, giving ``inv(Sigma) = I + sum_i phi_i phi_i^T / sigma^2``. This is Bayesian
    linear regression on learned network features, as used for Bayesian optimization by
    :cite:`snoekScalableBayesian2015`. Noisy data then shrinks the epistemic variance less.

    Attributes:
        noise_variance: Observation noise variance ``sigma^2``. ``1.0`` gives the unweighted
            update of :class:`~probly.layers.torch.SNGPLayer`.
    """

    noise_variance: float = 1.0

    @override
    def update_precision_matrix(self, phi: torch.Tensor) -> None:
        """Update the precision matrix with features scaled by ``1 / sqrt(noise_variance)``."""
        super().update_precision_matrix(phi / math.sqrt(self.noise_variance))


def _torch_sngp_layers(predictor: nn.Module) -> list[SNGPLayer]:
    """Return all ``SNGPLayer`` instances of a torch predictor."""
    return [module for module in predictor.modules() if isinstance(module, SNGPLayer)]


@SNGPRegressor.register_factory
def sngp_regression(base: nn.Module, noise_variance: float = 1.0, **kwargs: Any) -> nn.Module:  # noqa: ANN401
    """Wrap a heteroscedastic regression model with an SNGP output layer.

    Applies :func:`~probly.method.sngp.sngp` (spectral normalization and a random Fourier
    feature GP output layer) and marks the result as an :class:`SNGPRegressor`, so that the
    representer returns a mean together with an aleatoric and an epistemic variance instead of
    a categorical sample.

    The model's output must have two columns: the regression mean and a raw noise level, which
    is mapped to the aleatoric variance by ``softplus(raw) + 1e-6``. Usually this is a final
    ``nn.Linear`` with two outputs that becomes the GP layer.

    Training mirrors classification SNGP: optimize a Gaussian negative log-likelihood on the
    first output of the training-mode forward pass and call
    :func:`~probly.method.sngp.reset_precision_matrix` at the start of every epoch in the
    default accumulate mode.

    Args:
        base: The regression model to wrap. Its output must have two columns (mean and raw
            noise level).
        noise_variance: Observation noise variance used to weight the precision-matrix update
            of the GP layer (see :class:`TorchNoiseWeightedSNGPLayer`). Use
            :func:`set_noise_variance` to change it after training. Defaults to ``1.0``
            (unweighted).
        **kwargs: Passed on to :func:`~probly.method.sngp.sngp`, e.g. ``num_random_features``.

    Returns:
        An :class:`SNGPRegressor` whose ``predict(...)`` returns a Gaussian over the two outputs.

    Raises:
        ValueError: If ``noise_variance`` is not positive.
    """
    _check_noise_variance(noise_variance)
    model = cast("nn.Module", sngp(base, **kwargs))
    for layer in _torch_sngp_layers(model):
        layer.__class__ = TorchNoiseWeightedSNGPLayer
        cast("TorchNoiseWeightedSNGPLayer", layer).noise_variance = float(noise_variance)
    return model


def _check_noise_variance(noise_variance: float) -> None:
    if noise_variance <= 0:
        msg = f"noise_variance must be positive, got {noise_variance}."
        raise ValueError(msg)


def set_noise_variance(predictor: nn.Module, noise_variance: float, x: torch.Tensor | None = None) -> None:
    """Set the observation noise variance of every GP layer of an SNGP regression model.

    The noise variance scales the precision-matrix update of the GP layer by
    ``1 / noise_variance``, so the epistemic variance shrinks less where the data is noisy. A
    common choice is the mean aleatoric variance of the trained model on its training inputs
    (see :func:`~probly.bayesian_optimization.estimate_noise_variance`).

    Changing the noise variance only affects future precision-matrix updates. Pass the training
    inputs ``x`` to rebuild the precision matrix of an already trained model with one forward
    pass over ``x``; this pass leaves all weights and the train/eval mode of the model
    unchanged. In EMA mode (``momentum > 0``) the rebuilt precision matrix is the single-batch
    EMA update, not an exact refit.

    Args:
        predictor: A model returned by :func:`sngp_regression`.
        noise_variance: The observation noise variance. Must be positive.
        x: Optional training inputs used to rebuild the precision matrix.

    Raises:
        ValueError: If ``noise_variance`` is not positive or ``predictor`` has no noise-weighted
            SNGP layer.
    """
    _check_noise_variance(noise_variance)
    layers = [layer for layer in _torch_sngp_layers(predictor) if isinstance(layer, TorchNoiseWeightedSNGPLayer)]
    if not layers:
        msg = (
            f"set_noise_variance: no noise-weighted SNGP layer found in predictor of type "
            f"{type(predictor).__name__}; build the model with sngp_regression."
        )
        raise ValueError(msg)
    for layer in layers:
        layer.noise_variance = float(noise_variance)
    if x is None:
        return
    # Only the GP layers go to training mode: there the forward pass updates the
    # precision matrix, while e.g. dropout or batch norm elsewhere stay untouched.
    modes = [layer.training for layer in layers]
    for layer in layers:
        layer.reset_precision_matrix()
        layer.train()
    try:
        with torch.no_grad():
            predictor(x)
    finally:
        for layer, mode in zip(layers, modes, strict=True):
            layer.train(mode)


@dataclass(frozen=True, slots=True, weakref_slot=True)
class TorchSNGPRegressionRepresentation:
    """Mean, aleatoric and epistemic variance of an SNGP regression prediction.

    Args:
        mean: The predicted mean, shape ``(batch,)``.
        aleatoric_variance: The predicted observation noise variance, shape ``(batch,)``.
        epistemic_variance: The GP posterior variance of the mean, shape ``(batch,)``.
    """

    mean: torch.Tensor
    aleatoric_variance: torch.Tensor
    epistemic_variance: torch.Tensor


@representer.register(SNGPRegressor)
class TorchSNGPRegressionRepresenter[**In, Out: GaussianDistribution](
    Representer[Any, In, Out, TorchSNGPRegressionRepresentation]
):
    """Representer that turns an SNGP regressor's Gaussian into mean, aleatoric and epistemic variance."""

    @override
    def represent(self, *args: In.args, **kwargs: In.kwargs) -> TorchSNGPRegressionRepresentation:
        distribution = predict(self.predictor, *args, **kwargs)
        num_outputs = distribution.mean.shape[-1]
        if num_outputs != SNGP_REGRESSION_NUM_OUTPUTS:
            msg = (
                f"SNGP regression needs {SNGP_REGRESSION_NUM_OUTPUTS} outputs (mean, raw noise level), "
                f"got {num_outputs}."
            )
            raise ValueError(msg)
        return TorchSNGPRegressionRepresentation(
            mean=distribution.mean[..., 0],
            aleatoric_variance=nn.functional.softplus(distribution.mean[..., 1]) + MIN_VARIANCE,
            epistemic_variance=distribution.var[..., 0],
        )


@decompose.register(TorchSNGPRegressionRepresentation)
@dataclass(frozen=True, slots=True, weakref_slot=True, repr=False)
class TorchSNGPRegressionDecomposition(AdditiveDecomposition[torch.Tensor, torch.Tensor, torch.Tensor]):
    """Additive variance decomposition of an SNGP regression prediction.

    - Aleatoric uncertainty: the predicted observation noise variance.
    - Epistemic uncertainty: the GP posterior variance of the mean.
    - Total uncertainty: their sum, the variance of the predictive Gaussian.

    This split follows the heteroscedastic regression decomposition of
    :cite:`kendallWhatUncertainties2017` with the SNGP GP variance as the epistemic part.
    :cite:`liuSimplePrincipled2020` proposes no aleatoric or total uncertainty measure.
    """

    representation: TorchSNGPRegressionRepresentation

    @override
    @property
    def _aleatoric(self) -> torch.Tensor:
        """The aleatoric uncertainty: the predicted observation noise variance."""
        return self.representation.aleatoric_variance

    @override
    @property
    def _epistemic(self) -> torch.Tensor:
        """The epistemic uncertainty: the GP posterior variance of the mean."""
        return self.representation.epistemic_variance
