"""Torch implementations of regression measures."""

from __future__ import annotations

import torch

from probly.representation.distribution.torch_gaussian import TorchGaussianDistributionSample
from probly.representation.sample.torch import TorchSample

from ._common import LogBase, _gaussian_sample_expected_conditional_variance, expected_conditional_variance


@expected_conditional_variance.register(TorchSample)
def torch_sample_expected_conditional_variance(
    sample: TorchSample,
    base: LogBase = None,  # noqa: ARG001
) -> torch.Tensor:
    """Compute the expected conditional variance of a raw tensor sample."""
    return torch.zeros_like(torch.mean(sample.tensor, dim=sample.sample_axis))


# A TorchSample of Gaussians matches both TorchSample and GaussianDistributionSample. Registering their
# common subtype makes the dispatch unambiguous.
@expected_conditional_variance.register(TorchGaussianDistributionSample)
def torch_gaussian_sample_expected_conditional_variance(
    sample: TorchGaussianDistributionSample,
    base: LogBase = None,
) -> torch.Tensor:
    """Compute the expected conditional variance of a Gaussian sample, the mean of the member variances."""
    return _gaussian_sample_expected_conditional_variance(sample, base)
