"""Backend-agnostic protocols and registry for BO surrogate models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Callable


@runtime_checkable
class DecomposedSurrogate(Protocol):
    """Protocol for BO surrogate models returning decomposed (EU / AU) predictions."""

    def predict_decomposed(self, X: Any) -> tuple[Any, Any, Any]:  # noqa: ANN401, N803
        """Return ``(mean, eu_var, au_var)`` for input ``X``."""
        ...


def _torch_build_ddu(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
    """Lazily import and construct :class:`TorchDDURegressionSurrogate`."""
    from .torch_ddu import TorchDDURegressionSurrogate  # noqa: PLC0415

    return TorchDDURegressionSurrogate(*args, **kwargs)


def _torch_build_sngp(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
    """Lazily import and construct a pure-GP :class:`TorchSNGPDDUSurrogate`."""
    from .torch_sngp_ddu import TorchSNGPDDUSurrogate  # noqa: PLC0415

    kwargs.setdefault("eu_mode", "gp")
    return TorchSNGPDDUSurrogate(*args, **kwargs)


def _torch_build_sngp_ddu(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
    """Lazily import and construct :class:`TorchSNGPDDUSurrogate`."""
    from .torch_sngp_ddu import TorchSNGPDDUSurrogate  # noqa: PLC0415

    return TorchSNGPDDUSurrogate(*args, **kwargs)


def _torch_build_sngp_split_ddu(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
    """Lazily import and construct a split-head :class:`TorchSNGPDDUSurrogate`."""
    from .torch_sngp_ddu import TorchSNGPDDUSurrogate  # noqa: PLC0415

    kwargs.setdefault("variant", "sngp_split")
    return TorchSNGPDDUSurrogate(*args, **kwargs)


def _torch_build_sngp_noise_ddu(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
    """Lazily import and construct a noise-weighted :class:`TorchSNGPDDUSurrogate`."""
    from .torch_sngp_ddu import TorchSNGPDDUSurrogate  # noqa: PLC0415

    kwargs.setdefault("variant", "sngp_noise")
    return TorchSNGPDDUSurrogate(*args, **kwargs)


SURROGATE_REGISTRY: dict[str, Callable[..., Any]] = {
    "ddu": _torch_build_ddu,
    "sngp": _torch_build_sngp,
    "sngp_ddu": _torch_build_sngp_ddu,
    "sngp_split_ddu": _torch_build_sngp_split_ddu,
    "sngp_noise_ddu": _torch_build_sngp_noise_ddu,
}


def _normalize_name(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def register_surrogate(name: str, builder: Callable[..., Any]) -> None:
    """Register a surrogate factory under ``name``.

    Args:
        name: Registry key (case-insensitive, hyphens normalized to underscores).
        builder: Callable constructing the surrogate model.

    Raises:
        ValueError: If ``name`` is empty after normalization.
    """
    key = _normalize_name(name)
    if not key:
        msg = "Surrogate name must be a non-empty string."
        raise ValueError(msg)
    SURROGATE_REGISTRY[key] = builder


def build_surrogate(name: str, **kwargs: Any) -> Any:  # noqa: ANN401
    """Instantiate a registered BO surrogate model by name.

    Args:
        name: Registry name of the surrogate model (case-insensitive,
            hyphens normalized to underscores).
        **kwargs: Keyword arguments forwarded to the surrogate constructor.

    Returns:
        The instantiated surrogate model.

    Raises:
        ValueError: If ``name`` is not found in ``SURROGATE_REGISTRY``.
    """
    key = _normalize_name(name)
    if key not in SURROGATE_REGISTRY:
        available = list(SURROGATE_REGISTRY)
        msg = f"Unknown surrogate model: {name!r}. Available: {available}"
        raise ValueError(msg)
    return SURROGATE_REGISTRY[key](**kwargs)
