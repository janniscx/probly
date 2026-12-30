"""Jax implementations of regression variance measures."""

from __future__ import annotations

from jax import numpy as jnp

from probly.representation.distribution.jax_gaussian import JaxGaussianDistributionSample
from probly.representation.sample.jax import JaxSample

from ._common import LogBase, _gaussian_sample_expected_conditional_variance, expected_conditional_variance


@expected_conditional_variance.register(JaxSample)
def jax_sample_expected_conditional_variance(
    sample: JaxSample,
    base: LogBase = None,  # noqa: ARG001
) -> jnp.ndarray:
    """Compute the expected conditional variance of a raw jax array sample (zero for point predictions)."""
    return jnp.zeros_like(jnp.mean(sample.array, axis=sample.sample_axis))


# A JaxSample of Gaussians matches both JaxSample and GaussianDistributionSample. Registering their
# common subtype makes the dispatch unambiguous.
@expected_conditional_variance.register(JaxGaussianDistributionSample)
def jax_gaussian_sample_expected_conditional_variance(
    sample: JaxGaussianDistributionSample,
    base: LogBase = None,
) -> jnp.ndarray:
    """Compute the expected conditional variance of a Gaussian sample, the mean of the member variances."""
    return _gaussian_sample_expected_conditional_variance(sample, base)
