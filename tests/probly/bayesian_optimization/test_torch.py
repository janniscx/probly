"""Torch and BoTorch tests for probly.bayesian_optimization."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
import torch

pytest.importorskip("botorch")

from torch import nn

from probly.bayesian_optimization import uncertainties
from probly.bayesian_optimization.botorch import ProblyModel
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
