"""Acquisition functions leveraging decomposed epistemic and aleatoric uncertainty."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .base import DecomposedAcquisitionFunction
from .risk_aware_ucb import RiskAwareUCB

if TYPE_CHECKING:
    from botorch.models.model import Model

ACQUISITION_REGISTRY: dict[str, type[DecomposedAcquisitionFunction]] = {
    "risk_aware_ucb": RiskAwareUCB,
}


def build_acquisition_function(
    name: str,
    model: Model,
    **kwargs: Any,  # noqa: ANN401
) -> DecomposedAcquisitionFunction:
    """Instantiate a registered decomposed acquisition function by name.

    Args:
        name: Registry name of the acquisition function (case-insensitive,
            hyphens normalized to underscores).
        model: A fitted single-outcome BoTorch model exposing
            ``predict_decomposed(X)`` directly or via ``model.probly_model``.
        **kwargs: Additional keyword arguments forwarded to the acquisition
            function constructor.

    Returns:
        The instantiated acquisition function.

    Raises:
        ValueError: If ``name`` is not found in ``ACQUISITION_REGISTRY``.
    """
    key = name.strip().lower().replace("-", "_")
    if key not in ACQUISITION_REGISTRY:
        available = list(ACQUISITION_REGISTRY)
        msg = f"Unknown acquisition function: {name!r}. Available: {available}"
        raise ValueError(msg)
    return ACQUISITION_REGISTRY[key](model=model, **kwargs)


__all__ = [
    "ACQUISITION_REGISTRY",
    "DecomposedAcquisitionFunction",
    "RiskAwareUCB",
    "build_acquisition_function",
]
