"""Tests for decomposed Bayesian optimization acquisition functions."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
botorch = pytest.importorskip("botorch")

from botorch.acquisition.objective import PosteriorTransform, ScalarizedPosteriorTransform  # noqa: E402
from botorch.exceptions import UnsupportedError  # noqa: E402
from botorch.models.model import Model  # noqa: E402
from botorch.optim import optimize_acqf  # noqa: E402
from botorch.posteriors import Posterior  # noqa: E402

from probly.bayesian_optimization.acquisition import (  # noqa: E402
    ACQUISITION_REGISTRY,
    RiskAwareUCB,
    build_acquisition_function,
)


class _DummySurrogate:
    """Minimal surrogate exposing ``predict_decomposed(X)``."""

    def __init__(self, shape_mode: str = "batch_q_1") -> None:
        self.shape_mode = shape_mode

    def predict_decomposed(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.shape_mode == "batch_q_1":
            shape = (*X.shape[:-1], 1)
            mean = -(X.square().sum(dim=-1, keepdim=True))
        elif self.shape_mode == "batch_q":
            shape = X.shape[:-1]
            mean = -(X.square().sum(dim=-1))
        elif self.shape_mode == "batch":
            shape = X.shape[:-2]
            mean = -(X.squeeze(-2).square().sum(dim=-1))
        elif self.shape_mode == "multi_out":
            shape = (*X.shape[:-1], 2)
            mean = torch.zeros(shape, dtype=X.dtype, device=X.device)
        else:
            msg = f"Unknown shape_mode: {self.shape_mode}"
            raise ValueError(msg)
        eu_var = torch.full(shape, 0.25, dtype=X.dtype, device=X.device)
        au_var = torch.full(shape, 0.04, dtype=X.dtype, device=X.device)
        return mean, eu_var, au_var


class _DummyBoTorchModel(Model):
    """Minimal single-outcome BoTorch model wrapping a decomposed surrogate."""

    def __init__(self, probly_model: object | None = None) -> None:
        super().__init__()
        self.probly_model = probly_model

    @property
    def num_outputs(self) -> int:
        return 1

    @property
    def batch_shape(self) -> torch.Size:
        return torch.Size()

    def posterior(
        self,
        X: torch.Tensor,
        output_indices: list[int] | None = None,
        observation_noise: bool | torch.Tensor = False,
        posterior_transform: PosteriorTransform | None = None,
    ) -> Posterior:
        raise NotImplementedError


@pytest.mark.parametrize("shape_mode", ["batch_q_1", "batch_q", "batch"])
@pytest.mark.parametrize(
    ("x_shape", "expected_shape"),
    [
        ((1, 2), (1,)),
        ((5, 1, 2), (5,)),
        ((1, 1, 2), (1,)),
        ((4, 5, 1, 2), (4, 5)),
        ((4, 1, 1, 2), (4, 1)),
    ],
)
def test_risk_aware_ucb_shapes(shape_mode: str, x_shape: tuple[int, ...], expected_shape: tuple[int, ...]) -> None:
    model = _DummyBoTorchModel(_DummySurrogate(shape_mode))
    acqf = RiskAwareUCB(model=model, beta=2.0, lam=1.5)
    x = torch.zeros(x_shape, dtype=torch.double)
    out = acqf(x)
    assert tuple(out.shape) == expected_shape
    # mean=0, eu_std=0.5, au_std=0.2 -> 0 + 2.0*0.5 - 1.5*0.2 = 0.7
    torch.testing.assert_close(out, torch.full(expected_shape, 0.7, dtype=torch.double))


def test_risk_aware_ucb_minimize() -> None:
    model = _DummyBoTorchModel(_DummySurrogate("batch_q_1"))
    acqf = RiskAwareUCB(model=model, beta=0.0, lam=0.0, maximize=False)
    x = torch.ones(3, 1, 2, dtype=torch.double)
    # mean = -(1^2 + 1^2) = -2 -> -mean = +2
    torch.testing.assert_close(acqf(x), torch.full((3,), 2.0, dtype=torch.double))


def test_build_acquisition_function_registry() -> None:
    assert "risk_aware_ucb" in ACQUISITION_REGISTRY
    model = _DummyBoTorchModel(_DummySurrogate("batch_q_1"))
    acqf = build_acquisition_function("Risk-Aware-UCB", model=model, beta=1.5, lam=0.5)
    assert isinstance(acqf, RiskAwareUCB)
    assert acqf.beta == 1.5
    assert acqf.lam == 0.5
    with pytest.raises(ValueError, match="Unknown acquisition function"):
        build_acquisition_function("does_not_exist", model=model)


def test_validation_errors() -> None:
    with pytest.raises(TypeError, match="predict_decomposed"):
        RiskAwareUCB(model=_DummyBoTorchModel(probly_model=None))

    model = _DummyBoTorchModel(_DummySurrogate("batch_q_1"))
    with pytest.raises(UnsupportedError, match="posterior_transform"):
        RiskAwareUCB(model=model, posterior_transform=ScalarizedPosteriorTransform(torch.tensor([1.0])))

    with pytest.raises(ValueError, match="eps"):
        RiskAwareUCB(model=model, eps=0.0)

    with pytest.raises(ValueError, match="beta"):
        RiskAwareUCB(model=model, beta=-1.0)

    with pytest.raises(ValueError, match="lam"):
        RiskAwareUCB(model=model, lam=-0.5)

    multi_model = _DummyBoTorchModel(_DummySurrogate("multi_out"))
    with pytest.raises(ValueError, match="single-output"):
        RiskAwareUCB(model=multi_model)(torch.zeros(2, 1, 2))


def test_autograd_and_optimize_acqf() -> None:
    model = _DummyBoTorchModel(_DummySurrogate("batch_q_1"))
    acqf = RiskAwareUCB(model=model, beta=1.0, lam=2.0)
    x = torch.randn(3, 1, 2, dtype=torch.double, requires_grad=True)
    acqf(x).sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    cand, val = optimize_acqf(
        acqf,
        bounds=torch.tensor([[-1.0, -1.0], [1.0, 1.0]], dtype=torch.double),
        q=1,
        num_restarts=2,
        raw_samples=16,
    )
    assert cand.shape == (1, 2)
    assert torch.isfinite(val).all()
