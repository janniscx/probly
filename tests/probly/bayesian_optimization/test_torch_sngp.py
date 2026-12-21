"""Tests for SNGP regression in probly.bayesian_optimization.torch_sngp."""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from probly.bayesian_optimization.torch_sngp import (  # noqa: E402
    SNGPRegressor,
    TorchNoiseWeightedSNGPLayer,
    TorchSNGPRegressionDecomposition,
    TorchSNGPRegressionRepresentation,
    TorchSNGPRegressionRepresenter,
    set_noise_variance,
    sngp_regression,
)
from probly.layers.torch import SNGPLayer  # noqa: E402
from probly.method.sngp import SNGPPredictor, SNGPRepresenter, sngp  # noqa: E402
from probly.quantification import decompose  # noqa: E402
from probly.representer import representer  # noqa: E402


def _fitted_regressor(noise_variance: float = 1.0) -> tuple[Any, torch.Tensor]:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 2))
    predictor = sngp_regression(model, noise_variance=noise_variance, num_random_features=64)
    x = torch.linspace(-1, 1, 16).reshape(-1, 1)
    predictor.train()
    _ = predictor(x)
    predictor.eval()
    return predictor, x


def _gp_layer(predictor: nn.Module) -> SNGPLayer:
    return next(m for m in predictor.modules() if isinstance(m, SNGPLayer))


def test_sngp_regression_marks_predictor_as_regressor() -> None:
    predictor, _ = _fitted_regressor()

    assert isinstance(predictor, SNGPRegressor)
    assert isinstance(predictor, SNGPPredictor)


def test_sngp_classification_is_not_a_regressor() -> None:
    predictor = sngp(nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 3)), num_random_features=16)

    assert not isinstance(predictor, SNGPRegressor)
    assert isinstance(representer(predictor), SNGPRepresenter)


def test_sngp_regression_does_not_mutate_base_model() -> None:
    model = nn.Sequential(nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 2))

    _ = sngp_regression(model, num_random_features=16)

    assert isinstance(model[2], nn.Linear)


def test_sngp_regression_uses_noise_weighted_layer() -> None:
    predictor, _ = _fitted_regressor(noise_variance=0.25)

    layer = _gp_layer(predictor)

    assert isinstance(layer, TorchNoiseWeightedSNGPLayer)
    assert layer.noise_variance == 0.25


def test_sngp_regression_rejects_non_positive_noise_variance() -> None:
    with pytest.raises(ValueError, match="noise_variance"):
        sngp_regression(nn.Sequential(nn.Linear(1, 2)), noise_variance=0.0)


def test_sngp_regression_representer_returns_mean_and_variances() -> None:
    predictor, x = _fitted_regressor()

    rep = representer(predictor)
    representation = rep.represent(x)

    assert isinstance(rep, TorchSNGPRegressionRepresenter)
    assert isinstance(representation, TorchSNGPRegressionRepresentation)
    assert representation.mean.shape == (16,)
    assert representation.aleatoric_variance.shape == (16,)
    assert representation.epistemic_variance.shape == (16,)
    assert torch.all(representation.aleatoric_variance > 0)
    assert torch.all(representation.epistemic_variance > 0)


def test_sngp_regression_representer_rejects_wrong_number_of_outputs() -> None:
    predictor = sngp_regression(nn.Sequential(nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 3)), num_random_features=16)
    predictor.eval()

    with pytest.raises(ValueError, match="2 outputs"):
        representer(predictor).represent(torch.ones(4, 1))


def test_sngp_regression_decomposition_is_additive() -> None:
    predictor, x = _fitted_regressor()
    representation = representer(predictor).represent(x)

    decomposition = decompose(representation)

    assert isinstance(decomposition, TorchSNGPRegressionDecomposition)
    assert torch.equal(decomposition.aleatoric, representation.aleatoric_variance)
    assert torch.equal(decomposition.epistemic, representation.epistemic_variance)
    assert torch.allclose(decomposition.total, decomposition.aleatoric + decomposition.epistemic)


def test_noise_weighted_layer_scales_precision_update() -> None:
    torch.manual_seed(0)
    reference = SNGPLayer(in_features=4, num_classes=2, num_random_features=8)
    layer = SNGPLayer(in_features=4, num_classes=2, num_random_features=8)
    layer.load_state_dict(reference.state_dict())
    layer.__class__ = TorchNoiseWeightedSNGPLayer
    layer.noise_variance = 0.5
    x = torch.randn(5, 4)

    layer.train()
    reference.train()
    _ = layer(x)
    _ = reference(x)

    assert torch.allclose(layer.precision_matrix, reference.precision_matrix / 0.5)


def test_set_noise_variance_rebuilds_precision_and_keeps_mode() -> None:
    predictor, x = _fitted_regressor()
    eu_before = representer(predictor).represent(x).epistemic_variance

    set_noise_variance(predictor, 0.01, x)

    eu_after = representer(predictor).represent(x).epistemic_variance
    assert _gp_layer(predictor).noise_variance == 0.01
    assert not predictor.training
    assert torch.all(eu_after < eu_before)


def test_set_noise_variance_without_inputs_keeps_precision() -> None:
    predictor, _ = _fitted_regressor()
    layer = _gp_layer(predictor)
    precision = layer.precision_matrix.clone()

    set_noise_variance(predictor, 0.5)

    assert layer.noise_variance == 0.5
    assert torch.equal(layer.precision_matrix, precision)


def test_set_noise_variance_rejects_model_without_sngp_regression_layer() -> None:
    with pytest.raises(ValueError, match="no noise-weighted SNGP layer"):
        set_noise_variance(nn.Linear(2, 2), 1.0)
