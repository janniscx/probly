"""Bayesian optimization utilities built on top of probly and BoTorch."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .surrogate import (
    SURROGATE_REGISTRY,
    DecomposedSurrogate,
    build_surrogate,
    register_surrogate,
)

if TYPE_CHECKING:
    from .acquisition import (
        ACQUISITION_REGISTRY as ACQUISITION_REGISTRY,
        DecomposedAcquisitionFunction as DecomposedAcquisitionFunction,
        RiskAwareUCB as RiskAwareUCB,
        build_acquisition_function as build_acquisition_function,
    )
    from .surrogate.torch_ddu import (
        TorchDDURegressionSurrogate as TorchDDURegressionSurrogate,
    )
    from .surrogate.torch_density import (
        TorchFeatureDensity as TorchFeatureDensity,
    )
    from .surrogate.torch_sngp import (
        TorchSNGPNet as TorchSNGPNet,
        TorchSNGPSplitNet as TorchSNGPSplitNet,
        torch_sngp_regression as torch_sngp_regression,
    )
    from .surrogate.torch_sngp_ddu import (
        TorchSNGPDDUSurrogate as TorchSNGPDDUSurrogate,
    )

_ACQUISITION_EXPORTS = frozenset(
    {
        "ACQUISITION_REGISTRY",
        "DecomposedAcquisitionFunction",
        "RiskAwareUCB",
        "build_acquisition_function",
    }
)
_SNGP_REGRESSION_EXPORTS = frozenset(
    {
        "TorchSNGPNet",
        "TorchSNGPSplitNet",
        "torch_sngp_regression",
    }
)


def __getattr__(name: str) -> object:
    if name in _ACQUISITION_EXPORTS:
        from . import acquisition  # noqa: PLC0415

        return getattr(acquisition, name)
    if name == "TorchDDURegressionSurrogate":
        from .surrogate.torch_ddu import TorchDDURegressionSurrogate  # noqa: PLC0415

        return TorchDDURegressionSurrogate
    if name == "TorchFeatureDensity":
        from .surrogate.torch_density import TorchFeatureDensity  # noqa: PLC0415

        return TorchFeatureDensity
    if name == "TorchSNGPDDUSurrogate":
        from .surrogate.torch_sngp_ddu import TorchSNGPDDUSurrogate  # noqa: PLC0415

        return TorchSNGPDDUSurrogate
    if name in _SNGP_REGRESSION_EXPORTS:
        from . import surrogate  # noqa: PLC0415

        return getattr(surrogate, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


__all__ = [
    "ACQUISITION_REGISTRY",
    "SURROGATE_REGISTRY",
    "DecomposedAcquisitionFunction",
    "DecomposedSurrogate",
    "RiskAwareUCB",
    "TorchDDURegressionSurrogate",
    "TorchFeatureDensity",
    "TorchSNGPDDUSurrogate",
    "TorchSNGPNet",
    "TorchSNGPSplitNet",
    "build_acquisition_function",
    "build_surrogate",
    "register_surrogate",
    "torch_sngp_regression",
]
