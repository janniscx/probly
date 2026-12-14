"""Torch SNGP implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from probly.layers.torch import SNGPLayer, _SpectralNormParametrization
from probly.representation.distribution._common import create_categorical_distribution_from_logits
from probly.representation.distribution.torch_categorical import TorchCategoricalDistributionSample
from probly.representation.distribution.torch_gaussian import TorchGaussianDistribution
from probly.representation.sample.torch import TorchSample

from ._common import (
    EPS,
    LAST_LAYER,
    MOMENTUM,
    N_POWER_ITERATIONS,
    NAME,
    NOISE_VARIANCE,
    NORM_MULTIPLIER,
    NUM_RANDOM_FEATURES,
    RANDOM_FEATURE_INIT_STD,
    RIDGE_PENALTY,
    SNGPRegressionRepresentation,
    _collect_skipped_param_bearing_layer_classes,
    compute_categorical_sample_from_logits,
    create_sngp_regression_representation,
    reset_precision_matrix,
    set_noise_variance,
    sngp_traverser,
)

MIN_VARIANCE = 1e-6
"""Lower bound added to the softplus of the raw noise level."""

if TYPE_CHECKING:
    from pytraverse import State


def _register_spectral_norm(obj: nn.Module, state: State) -> None:
    """Register `_SpectralNormParametrization` on `obj`'s weight (in place)."""
    name = state[NAME]
    nn.utils.parametrize.register_parametrization(
        obj,
        name,
        _SpectralNormParametrization(
            getattr(obj, name),
            n_power_iterations=state[N_POWER_ITERATIONS],
            norm_multiplier=state[NORM_MULTIPLIER],
            eps=state[EPS],
        ),
    )


@sngp_traverser.register(nn.Linear)
def replace_linear_with_sngp(obj: nn.Linear, state: State) -> tuple[nn.Module, State]:
    """Replace the last linear layer with an `SNGPLayer`; spec-norm the rest."""
    if state[LAST_LAYER]:
        state[LAST_LAYER] = False
        return SNGPLayer(
            in_features=obj.in_features,
            num_classes=obj.out_features,
            num_random_features=state[NUM_RANDOM_FEATURES],
            ridge_penalty=state[RIDGE_PENALTY],
            momentum=state[MOMENTUM],
            random_feature_init_std=state[RANDOM_FEATURE_INIT_STD],
            noise_variance=state[NOISE_VARIANCE],
        ), state
    _register_spectral_norm(obj, state)
    return obj, state


@sngp_traverser.register(nn.Conv2d)
def replace_conv_with_spectral_norm(obj: nn.Conv2d, state: State) -> tuple[nn.Module, State]:
    """Register a spectral-norm parametrization on the conv's weight (in place)."""
    _register_spectral_norm(obj, state)
    return obj, state


@sngp_traverser.register(nn.Module)
def skip_other_modules(obj: nn.Module, state: State) -> tuple[nn.Module, State]:
    """Skip other modules."""
    return obj, state


@sngp_traverser.register(nn.Softmax)
def remove_layer(obj: nn.Softmax, state: State) -> tuple[nn.Module, State]:
    """Remove the softmax layer."""
    if state[LAST_LAYER]:
        return nn.Identity(), state
    return obj, state


@compute_categorical_sample_from_logits.register(TorchSample)
def torch_compute_categorical_sample_from_logits(
    sample: TorchSample[Any],
) -> TorchCategoricalDistributionSample:
    """Convert a TorchSample of SNGP logits to a categorical distribution sample."""
    tensor = sample.tensor
    sample_dim = sample.sample_dim
    if tensor.ndim >= 3 and sample_dim == 0:
        tensor = tensor.transpose(0, 1)
        sample_dim = 1

    categorical_dist = create_categorical_distribution_from_logits(tensor)
    return TorchCategoricalDistributionSample(tensor=categorical_dist, sample_dim=sample_dim)  # ty: ignore[invalid-argument-type]


@reset_precision_matrix.register(nn.Module)
def _torch_reset_precision_matrix(predictor: nn.Module) -> None:
    """Zero the precision matrix of every ``SNGPLayer`` in a torch predictor."""
    found = 0
    for module in predictor.modules():
        if isinstance(module, SNGPLayer):
            module.reset_precision_matrix()
            found += 1
    if found == 0:
        print(  # noqa: T201
            f"reset_precision_matrix: no SNGPLayer instances found in predictor "
            f"(passed object of type {type(predictor).__name__}).",
        )


def _sngp_layers(predictor: nn.Module) -> list[SNGPLayer]:
    """Return all ``SNGPLayer`` instances of a torch predictor."""
    return [module for module in predictor.modules() if isinstance(module, SNGPLayer)]


@set_noise_variance.register(nn.Module)
def _torch_set_noise_variance(predictor: nn.Module, noise_variance: float, x: torch.Tensor | None = None) -> None:
    """Set the noise variance of every ``SNGPLayer`` and optionally rebuild the precision matrix."""
    if noise_variance <= 0:
        msg = f"noise_variance must be positive, got {noise_variance}."
        raise ValueError(msg)
    layers = _sngp_layers(predictor)
    if not layers:
        msg = f"set_noise_variance: no SNGPLayer instances found in predictor of type {type(predictor).__name__}."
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
class TorchSNGPRegressionRepresentation(SNGPRegressionRepresentation):
    """SNGP regression representation backed by torch tensors.

    Args:
        mean: The predicted mean, shape ``(batch,)``.
        aleatoric_variance: The predicted observation noise variance, shape ``(batch,)``.
        epistemic_variance: The GP posterior variance of the mean, shape ``(batch,)``.
    """

    mean: torch.Tensor
    aleatoric_variance: torch.Tensor
    epistemic_variance: torch.Tensor


@create_sngp_regression_representation.register(TorchGaussianDistribution)
def torch_create_sngp_regression_representation(
    distribution: TorchGaussianDistribution,
) -> TorchSNGPRegressionRepresentation:
    """Build the representation from the Gaussian over (mean, raw noise level)."""
    return TorchSNGPRegressionRepresentation(
        mean=distribution.mean[..., 0],
        aleatoric_variance=nn.functional.softplus(distribution.mean[..., 1]) + MIN_VARIANCE,
        epistemic_variance=distribution.var[..., 0],
    )


@_collect_skipped_param_bearing_layer_classes.register(nn.Module)
def _torch_collect_skipped_param_bearing_layer_classes(predictor: nn.Module) -> list[str]:
    """Return sorted unique class names of param-bearing layers the SNGP traverser skipped.

    A torch layer is "handled" if it is one of:
    - :class:`probly.layers.torch.SNGPLayer` (the GP output layer);
    - :class:`probly.layers.torch._SpectralNormParametrization` (the SN
      parametrization machinery);
    - any ``nn.Linear`` or ``nn.Conv2d`` (the two layer types the traverser
      wraps with spectral normalization);
    - :class:`torch.nn.utils.parametrize.ParametrizationList` (the container
      that the parametrize API uses to hold the original pre-parametrization
      weight as a direct ``Parameter``);
    - any norm layer (``BatchNorm{1,2,3}d``, ``LayerNorm``, ``GroupNorm``)
      which we intentionally do not spec-norm.

    Anything else with direct (non-recursive) parameters - ``Conv1d``,
    ``Conv3d``, ``ConvTranspose*d``, ``LSTM``, ``MultiheadAttention``, custom
    user layers, etc. - is "skipped" by SNGP.
    """
    handled_classes: tuple[type, ...] = (
        nn.Linear,
        nn.Conv2d,
        SNGPLayer,
        _SpectralNormParametrization,
        nn.utils.parametrize.ParametrizationList,
        nn.modules.batchnorm._NormBase,  # noqa: SLF001
        nn.LayerNorm,
        nn.GroupNorm,
    )

    skipped: set[str] = set()
    for module in predictor.modules():
        if isinstance(module, handled_classes):
            continue
        # Direct (non-recursive) parameters only.
        has_direct_params = any(True for _ in module.parameters(recurse=False))
        if has_direct_params:
            skipped.add(type(module).__name__)
    return sorted(skipped)
