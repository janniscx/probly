"""Backend-agnostic tests for the BO surrogate registry and protocol."""

from __future__ import annotations

import pytest

from probly.bayesian_optimization.surrogate import (
    SURROGATE_REGISTRY,
    DecomposedSurrogate,
    build_surrogate,
    register_surrogate,
)


class _DummyCommonSurrogate:
    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

    def predict_decomposed(self, X: object) -> tuple[object, object, object]:
        return X, X, X


def test_default_surrogates_registered() -> None:
    assert "ddu" in SURROGATE_REGISTRY
    assert "sngp" in SURROGATE_REGISTRY
    assert "sngp_ddu" in SURROGATE_REGISTRY
    assert "sngp_split_ddu" in SURROGATE_REGISTRY
    assert "sngp_noise_ddu" in SURROGATE_REGISTRY


def test_register_and_build_surrogate_normalization() -> None:
    key = "_test_dummy_surrogate"
    try:
        register_surrogate("  _Test-Dummy-Surrogate  ", _DummyCommonSurrogate)
        assert key in SURROGATE_REGISTRY
        model = build_surrogate("_Test-Dummy-Surrogate", scale=2.5)
        assert isinstance(model, _DummyCommonSurrogate)
        assert isinstance(model, DecomposedSurrogate)
        assert model.scale == 2.5
    finally:
        SURROGATE_REGISTRY.pop(key, None)


def test_register_surrogate_rejects_empty_name() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        register_surrogate("   ", _DummyCommonSurrogate)


def test_build_surrogate_unknown_name_raises() -> None:
    with pytest.raises(ValueError, match="Unknown surrogate model"):
        build_surrogate("nonexistent_surrogate")
