"""SNGP: Spectral-normalized Neural Gaussian Process implementation."""

from __future__ import annotations

from probly.lazy_types import TORCH_MODULE, TORCH_TENSOR, TORCH_TENSOR_LIKE

from ._common import (
    SNGPDecomposition,
    SNGPPredictor,
    SNGPRegressionDecomposition,
    SNGPRegressionRepresentation,
    SNGPRegressionRepresenter,
    SNGPRegressor,
    SNGPRepresenter,
    _collect_skipped_param_bearing_layer_classes,
    compute_categorical_sample_from_logits,
    create_sngp_regression_representation,
    reset_precision_matrix,
    set_noise_variance,
    sngp,
    sngp_regression,
    sngp_traverser,
)


## Torch
@sngp_traverser.delayed_register(TORCH_MODULE)
@reset_precision_matrix.delayed_register(TORCH_MODULE)
@set_noise_variance.delayed_register(TORCH_MODULE)
@create_sngp_regression_representation.delayed_register(
    "probly.representation.distribution.torch_gaussian.TorchGaussianDistribution"
)
@_collect_skipped_param_bearing_layer_classes.delayed_register(TORCH_MODULE)
@compute_categorical_sample_from_logits.delayed_register((TORCH_TENSOR_LIKE, TORCH_TENSOR))
def _(_: type) -> None:
    from . import torch as torch  # noqa: PLC0415


__all__ = [
    "SNGPDecomposition",
    "SNGPPredictor",
    "SNGPRegressionDecomposition",
    "SNGPRegressionRepresentation",
    "SNGPRegressionRepresenter",
    "SNGPRegressor",
    "SNGPRepresenter",
    "compute_categorical_sample_from_logits",
    "create_sngp_regression_representation",
    "reset_precision_matrix",
    "set_noise_variance",
    "sngp",
    "sngp_regression",
    "sngp_traverser",
]
