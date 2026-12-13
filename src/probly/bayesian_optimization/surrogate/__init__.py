"""Surrogate models for Bayesian optimization with decomposed uncertainty."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._common import (
    SURROGATE_REGISTRY,
    DecomposedSurrogate,
    build_surrogate,
    register_surrogate,
)

if TYPE_CHECKING:
    from .torch_ddu import (
        TorchDDURegressionSurrogate as TorchDDURegressionSurrogate,
        TorchHeteroscedasticHead as TorchHeteroscedasticHead,
        TorchResidualBlock as TorchResidualBlock,
        TorchResidualMLP as TorchResidualMLP,
    )
    from .torch_density import (
        DensityType as DensityType,
        TorchFeatureDensity as TorchFeatureDensity,
    )
    from .torch_sngp import (
        SNGPVariant as SNGPVariant,
        TorchGaussianRegressionRepresentation as TorchGaussianRegressionRepresentation,
        TorchNoiseWeightedSNGPLayer as TorchNoiseWeightedSNGPLayer,
        TorchSNGPNet as TorchSNGPNet,
        TorchSNGPRegressionDecomposition as TorchSNGPRegressionDecomposition,
        TorchSNGPRegressionRepresenter as TorchSNGPRegressionRepresenter,
        TorchSNGPRegressor as TorchSNGPRegressor,
        TorchSNGPSplitNet as TorchSNGPSplitNet,
        torch_estimate_noise_variance as torch_estimate_noise_variance,
        torch_set_noise_variance as torch_set_noise_variance,
        torch_sngp_regression as torch_sngp_regression,
    )
    from .torch_sngp_ddu import (
        EUMode as EUMode,
        TorchSNGPDDUSurrogate as TorchSNGPDDUSurrogate,
    )

_TORCH_DDU_EXPORTS = frozenset(
    {
        "TorchDDURegressionSurrogate",
        "TorchHeteroscedasticHead",
        "TorchResidualBlock",
        "TorchResidualMLP",
    }
)
_TORCH_DENSITY_EXPORTS = frozenset({"DensityType", "TorchFeatureDensity"})
_TORCH_SNGP_DDU_EXPORTS = frozenset({"EUMode", "TorchSNGPDDUSurrogate"})
_TORCH_SNGP_REGRESSION_EXPORTS = frozenset(
    {
        "SNGPVariant",
        "TorchGaussianRegressionRepresentation",
        "TorchNoiseWeightedSNGPLayer",
        "TorchSNGPNet",
        "TorchSNGPRegressionDecomposition",
        "TorchSNGPRegressionRepresenter",
        "TorchSNGPRegressor",
        "TorchSNGPSplitNet",
        "torch_estimate_noise_variance",
        "torch_set_noise_variance",
        "torch_sngp_regression",
    }
)


def __getattr__(name: str) -> object:
    if name in _TORCH_DDU_EXPORTS:
        from . import torch_ddu  # noqa: PLC0415

        return getattr(torch_ddu, name)
    if name in _TORCH_DENSITY_EXPORTS:
        from . import torch_density  # noqa: PLC0415

        return getattr(torch_density, name)
    if name in _TORCH_SNGP_DDU_EXPORTS:
        from . import torch_sngp_ddu  # noqa: PLC0415

        return getattr(torch_sngp_ddu, name)
    if name in _TORCH_SNGP_REGRESSION_EXPORTS:
        from . import torch_sngp  # noqa: PLC0415

        return getattr(torch_sngp, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


__all__ = [
    "SURROGATE_REGISTRY",
    "DecomposedSurrogate",
    "DensityType",
    "EUMode",
    "SNGPVariant",
    "TorchDDURegressionSurrogate",
    "TorchFeatureDensity",
    "TorchGaussianRegressionRepresentation",
    "TorchHeteroscedasticHead",
    "TorchNoiseWeightedSNGPLayer",
    "TorchResidualBlock",
    "TorchResidualMLP",
    "TorchSNGPDDUSurrogate",
    "TorchSNGPNet",
    "TorchSNGPRegressionDecomposition",
    "TorchSNGPRegressionRepresenter",
    "TorchSNGPRegressor",
    "TorchSNGPSplitNet",
    "build_surrogate",
    "register_surrogate",
    "torch_estimate_noise_variance",
    "torch_set_noise_variance",
    "torch_sngp_regression",
]
