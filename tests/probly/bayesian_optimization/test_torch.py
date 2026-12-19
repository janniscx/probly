"""Torch and BoTorch tests for probly.bayesian_optimization."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
import torch

pytest.importorskip("botorch")

from torch import nn

from probly.bayesian_optimization import uncertainties
from probly.bayesian_optimization.botorch import ProblyModel
from probly.bayesian_optimization.torch import TorchDropoutSurrogate, TorchEnsembleSurrogate, TorchSNGPSurrogate
from probly.method.ensemble import ensemble
from probly.predictor import GaussianDistributionPredictor


class _GaussianNet(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, 8), nn.Tanh())
        self.mean_head = nn.Linear(8, 1)
        self.var_head = nn.Linear(8, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)
        return self.mean_head(h), nn.functional.softplus(self.var_head(h)) + 1e-6


GaussianDistributionPredictor.register(_GaussianNet)


@pytest.fixture
def predictor() -> nn.Module:
    torch.manual_seed(0)
    return ensemble(_GaussianNet(2), num_members=3, reset_params=True)


@pytest.mark.parametrize("uncertainty", ["aleatoric", "epistemic", "total"])
def test_posterior_shape(predictor: nn.Module, uncertainty: str) -> None:
    model = ProblyModel(predictor, uncertainty=uncertainty)
    posterior = model.posterior(torch.rand(5, 1, 2))
    assert posterior.mean.shape == (5, 1, 1)
    assert posterior.variance.shape == (5, 1, 1)
    assert torch.all(posterior.variance > 0)


def test_gradient_reaches_input(predictor: nn.Module) -> None:
    x = torch.rand(3, 1, 2, requires_grad=True)
    ProblyModel(predictor).posterior(x).mean.sum().backward()
    assert x.grad is not None


def test_total_is_sum_of_aleatoric_and_epistemic(predictor: nn.Module) -> None:
    x = torch.rand(4, 1, 2)
    with torch.no_grad():
        variances = {
            u: ProblyModel(predictor, uncertainty=u).posterior(x).variance for u in ("aleatoric", "epistemic", "total")
        }
        _, au, eu = uncertainties(predictor, x.reshape(-1, 2))
    assert torch.allclose(variances["total"], variances["aleatoric"] + variances["epistemic"])
    assert torch.allclose(variances["aleatoric"].flatten(), au.clamp_min(1e-9))
    assert torch.allclose(variances["epistemic"].flatten(), eu.clamp_min(1e-9))


def test_invalid_uncertainty_raises(predictor: nn.Module) -> None:
    with pytest.raises(ValueError, match="uncertainty must be one of"):
        ProblyModel(predictor, uncertainty="variance")


FACTORIES = {
    "ensemble": TorchEnsembleSurrogate(hidden=8, steps=10, warmup_steps=3, num_members=2),
    "dropout": TorchDropoutSurrogate(hidden=8, steps=10, warmup_steps=3),
    "sngp": TorchSNGPSurrogate(hidden=8, steps=10, warmup_steps=3, num_random_features=16),
    "sngp_split": TorchSNGPSurrogate(hidden=8, steps=10, warmup_steps=3, num_random_features=16, split_noise=True),
    "sngp_noise": TorchSNGPSurrogate(hidden=8, steps=10, warmup_steps=3, num_random_features=16, estimate_noise=True),
}


def _data(dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    x = torch.rand(12, 2, generator=generator, dtype=dtype)
    return x, x.sum(-1, keepdim=True).sin()


@pytest.mark.parametrize("name", FACTORIES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_factory_gives_aleatoric_and_epistemic(name: str, dtype: torch.dtype) -> None:
    x, y = _data(dtype)
    predictor = FACTORIES[name](x, y)
    with torch.no_grad():
        mean, au, eu = uncertainties(predictor, torch.rand(5, 2, dtype=dtype))
    for values in (mean, au, eu):
        assert values.shape == (5,)
        assert torch.isfinite(values).all()
    assert torch.all(au >= 0)
    assert torch.all(eu >= 0)


@pytest.mark.parametrize("name", FACTORIES)
def test_factory_works_with_botorch(name: str) -> None:
    x, y = _data()
    model = ProblyModel(FACTORIES[name](x, y), uncertainty="total", num_samples=4)
    candidates = torch.rand(3, 1, 2, requires_grad=True)
    posterior = model.posterior(candidates)
    posterior.mean.sum().backward()
    assert posterior.mean.shape == (3, 1, 1)
    assert candidates.grad is not None


def test_seed_makes_fits_reproducible_and_keeps_global_state() -> None:
    x, y = _data()
    factory = TorchSNGPSurrogate(hidden=8, steps=10, warmup_steps=3, num_random_features=16, seed=3)
    state = torch.random.get_rng_state()
    first, second = factory(x, y), factory(x, y)
    assert torch.equal(torch.random.get_rng_state(), state)
    probe = torch.rand(4, 2)
    with torch.no_grad():
        assert all(
            torch.equal(a, b) for a, b in zip(uncertainties(first, probe), uncertainties(second, probe), strict=True)
        )


def test_estimate_noise_changes_epistemic_uncertainty() -> None:
    x, y = _data()
    common = {"hidden": 8, "steps": 10, "warmup_steps": 3, "num_random_features": 16, "seed": 0}
    probe = torch.rand(4, 2)
    plain = TorchSNGPSurrogate(**common)(x, y)
    weighted = TorchSNGPSurrogate(**common, estimate_noise=True)(x, y)
    with torch.no_grad():
        _, _, eu_plain = uncertainties(plain, probe)
        _, _, eu_noise = uncertainties(weighted, probe)
    assert not torch.allclose(eu_plain, eu_noise)
