"""Tests for TorchDDURegressionSurrogate and BoTorch integration."""

from __future__ import annotations

from typing import Literal
import warnings

import pytest

torch = pytest.importorskip("torch")
botorch = pytest.importorskip("botorch")

from botorch.acquisition import UpperConfidenceBound  # noqa: E402
from botorch.acquisition.objective import ScalarizedPosteriorTransform  # noqa: E402
from botorch.optim import optimize_acqf  # noqa: E402
from torch import nn  # noqa: E402

from probly.bayesian_optimization import (  # noqa: E402
    RiskAwareUCB,
    TorchDDURegressionSurrogate,
    build_acquisition_function,
    build_surrogate,
)
from probly.bayesian_optimization.surrogate import DecomposedSurrogate  # noqa: E402
from probly.layers.torch import SNCoeffParametrization  # noqa: E402


class _CustomResNet1D(nn.Module):
    """Minimal custom residual model ending in an nn.Linear head."""

    def __init__(self, d: int = 2, hidden: int = 16) -> None:
        super().__init__()
        self.in_proj = nn.Linear(d, hidden)
        self.fc = nn.Linear(hidden, hidden)
        self.act = nn.ReLU()
        self.head = nn.Linear(hidden, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.in_proj(x))
        h = h + self.act(self.fc(h))
        return self.head(h)


def test_ddu_encoder_applies_configurable_sn_coeff() -> None:
    torch.manual_seed(0)
    surrogate = TorchDDURegressionSurrogate(input_dim=2, hidden_dim=16, num_blocks=2, sn_coeff=1.75)

    assert isinstance(surrogate, DecomposedSurrogate)
    assert surrogate.sn_coeff == 1.75
    assert surrogate.feature_dim == 18  # input_dim (2) + hidden_dim (16)
    assert surrogate.num_outputs == 1
    assert not any(isinstance(m, (nn.ReLU, nn.ReLU6)) for m in surrogate.encoder.modules())

    sn_params = [m for m in surrogate.encoder.modules() if isinstance(m, SNCoeffParametrization)]
    assert len(sn_params) >= 3
    assert all(p.coeff == pytest.approx(1.75) for p in sn_params)

    # Regression head must not be spectrally normalized.
    assert not hasattr(surrogate.regression_head.mean_layer, "parametrizations")
    assert not hasattr(surrogate.regression_head.log_var_layer, "parametrizations")


def test_custom_base_model_supported() -> None:
    torch.manual_seed(0)
    custom = _CustomResNet1D(d=3, hidden=12)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        surrogate = TorchDDURegressionSurrogate(base_model=custom, sn_coeff=2.5)
    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    assert surrogate.feature_dim == 12

    x = torch.randn(4, 1, 3)
    mean, eu_var, au_var = surrogate.predict_decomposed(x)
    assert mean.shape == (4, 1, 1)
    assert eu_var.shape == (4, 1, 1)
    assert au_var.shape == (4, 1, 1)


@pytest.mark.parametrize("density_type", ["kde", "gaussian"])
@pytest.mark.parametrize("n_points", [1, 2, 3, 5])
def test_fit_and_density_stable_with_few_points(
    density_type: Literal["kde", "gaussian"],
    n_points: int,
) -> None:
    """Fitting and covariance inversion must stay stable when N << feature_dim."""
    torch.manual_seed(42)
    surrogate = TorchDDURegressionSurrogate(
        input_dim=2,
        hidden_dim=32,
        num_blocks=1,
        density_jitter=1e-4,
        density_type=density_type,
    )
    assert not surrogate.is_density_fitted

    x_train = torch.rand(n_points, 2)
    y_train = torch.sin(3.0 * x_train[:, :1]) + 0.05 * torch.randn(n_points, 1)

    losses = surrogate.fit(x_train, y_train, epochs=15, lr=1e-2)
    assert len(losses) == 15
    assert all(torch.isfinite(torch.tensor(loss)) for loss in losses)
    assert surrogate.is_density_fitted
    assert surrogate.effective_bandwidth > 0.0
    assert torch.isfinite(surrogate.feature_mean).all()
    assert torch.isfinite(surrogate.feature_covariance).all()
    assert torch.isfinite(surrogate.feature_precision).all()

    # Precision must be symmetric positive definite (covariance * precision ~ I).
    ident = surrogate.feature_covariance.double() @ surrogate.feature_precision.double()
    torch.testing.assert_close(ident, torch.eye(surrogate.feature_dim, dtype=torch.double), atol=1e-3, rtol=1e-3)


def test_density_refit_across_bo_iterations() -> None:
    """Re-fitting feature density with new BO data updates buffers cleanly."""
    torch.manual_seed(7)
    surrogate = TorchDDURegressionSurrogate(input_dim=2, hidden_dim=16, num_blocks=1)

    x_init = torch.zeros(3, 2) + 0.05 * torch.randn(3, 2)
    surrogate.fit_density(x_init)
    mean_iter1 = surrogate.feature_mean.clone()
    prec_iter1 = surrogate.feature_precision.clone()
    assert surrogate.train_features.shape == (3, surrogate.feature_dim)

    x_expanded = torch.cat([x_init, torch.full((4, 2), 3.0)], dim=0)
    surrogate.fit_density(x_expanded)
    assert surrogate.train_features.shape == (7, surrogate.feature_dim)
    assert not torch.allclose(surrogate.feature_mean, mean_iter1)
    assert not torch.allclose(surrogate.feature_precision, prec_iter1)
    assert torch.isfinite(surrogate.feature_precision).all()


@pytest.mark.parametrize("density_type", ["kde", "gaussian"])
def test_eu_higher_for_ood_points(density_type: Literal["kde", "gaussian"]) -> None:
    """OOD inputs far from training data should yield higher EU."""
    torch.manual_seed(123)
    surrogate = TorchDDURegressionSurrogate(
        input_dim=2,
        hidden_dim=16,
        num_blocks=2,
        sn_coeff=2.0,
        density_type=density_type,
    )
    x_train = 0.1 * torch.randn(16, 2)
    y_train = (x_train.sum(dim=-1, keepdim=True) ** 2) + 0.05 * torch.randn(16, 1)
    surrogate.fit(x_train, y_train, epochs=25, lr=1e-2)

    x_id = torch.zeros(1, 2)
    x_ood = torch.full((1, 2), 10.0)
    _, eu_id, au_id = surrogate.predict_decomposed(x_id)
    _, eu_ood, au_ood = surrogate.predict_decomposed(x_ood)

    assert eu_id.item() >= 0.0
    assert eu_ood.item() > eu_id.item()
    assert (au_id >= surrogate.min_au_var).all()
    assert (au_ood >= surrogate.min_au_var).all()


def test_kde_detects_unvisited_interior_hole() -> None:
    """KDE density mode should assign higher EU inside an unvisited interior hole than on the visited ring."""
    torch.manual_seed(0)
    angles = torch.linspace(0.0, 2.0 * torch.pi, 24)[:-1]
    ring = 0.5 + 0.35 * torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)

    surrogate = TorchDDURegressionSurrogate(input_dim=2, hidden_dim=16, num_blocks=1, density_type="kde")
    surrogate.fit_density(ring)

    x_hole = torch.tensor([[0.5, 0.5]])
    _, eu_hole, _ = surrogate.predict_decomposed(x_hole)
    _, eu_ring, _ = surrogate.predict_decomposed(ring[:1])
    assert eu_hole.item() > eu_ring.item()


@pytest.mark.parametrize("density_type", ["kde", "gaussian"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    ("x_shape", "expected_shape"),
    [
        ((4, 2), (4, 1)),
        ((1, 2), (1, 1)),
        ((5, 1, 2), (5, 1, 1)),
        ((1, 1, 2), (1, 1, 1)),
        ((3, 4, 1, 2), (3, 4, 1, 1)),
    ],
)
def test_predict_decomposed_shapes_and_dtypes(
    density_type: Literal["kde", "gaussian"],
    dtype: torch.dtype,
    x_shape: tuple[int, ...],
    expected_shape: tuple[int, ...],
) -> None:
    torch.manual_seed(1)
    surrogate = TorchDDURegressionSurrogate(input_dim=2, hidden_dim=16, num_blocks=1, density_type=density_type)
    surrogate.fit_density(torch.randn(5, 2))

    x = torch.randn(x_shape, dtype=dtype)
    mean, eu_var, au_var = surrogate.predict_decomposed(x)

    assert tuple(mean.shape) == expected_shape
    assert tuple(eu_var.shape) == expected_shape
    assert tuple(au_var.shape) == expected_shape
    assert mean.dtype == dtype
    assert eu_var.dtype == dtype
    assert au_var.dtype == dtype
    assert torch.isfinite(mean).all()
    assert torch.isfinite(eu_var).all()
    assert torch.isfinite(au_var).all()
    assert (eu_var >= 0.0).all()
    assert (au_var >= surrogate.min_au_var).all()


@pytest.mark.parametrize("density_type", ["kde", "gaussian"])
@pytest.mark.parametrize("component", ["mean", "eu_var", "au_var"])
def test_predict_decomposed_gradients_flow_to_x(
    density_type: Literal["kde", "gaussian"],
    component: str,
) -> None:
    """Gradients must flow back to X for mean, eu_var, and au_var without detachment."""
    torch.manual_seed(5)
    surrogate = TorchDDURegressionSurrogate(input_dim=2, hidden_dim=16, num_blocks=2, density_type=density_type)
    x_train = torch.rand(6, 2)
    y_train = torch.sin(4.0 * x_train[:, :1])
    surrogate.fit(x_train, y_train, epochs=15, lr=1e-2)

    x_query = torch.rand(4, 1, 2, dtype=torch.double, requires_grad=True)
    mean, eu_var, au_var = surrogate.predict_decomposed(x_query)
    out = {"mean": mean, "eu_var": eu_var, "au_var": au_var}[component]
    out.sum().backward()

    assert x_query.grad is not None
    assert x_query.grad.shape == x_query.shape
    assert torch.isfinite(x_query.grad).all()
    assert x_query.grad.abs().sum().item() > 0.0


def test_risk_aware_ucb_and_optimize_acqf_integration() -> None:
    """Verify full compatibility with RiskAwareUCB, registries, and optimize_acqf."""
    torch.manual_seed(11)
    surrogate = build_surrogate("ddu", input_dim=2, hidden_dim=16, num_blocks=2, sn_coeff=2.0)
    assert isinstance(surrogate, TorchDDURegressionSurrogate)

    x_train = torch.rand(5, 2, dtype=torch.double)
    y_train = -((x_train - 0.5).square().sum(dim=-1, keepdim=True))
    surrogate.fit(x_train, y_train, epochs=20, lr=1e-2)

    acqf = build_acquisition_function("risk_aware_ucb", model=surrogate, beta=1.5, lam=1.0)
    assert isinstance(acqf, RiskAwareUCB)

    x_batch = torch.rand(5, 1, 2, dtype=torch.double, requires_grad=True)
    scores = acqf(x_batch)
    assert scores.shape == (5,)
    assert torch.isfinite(scores).all()
    scores.sum().backward()
    assert x_batch.grad is not None
    assert torch.isfinite(x_batch.grad).all()
    assert x_batch.grad.abs().sum().item() > 0.0

    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)
    candidate, acq_val = optimize_acqf(
        acq_function=acqf,
        bounds=bounds,
        q=1,
        num_restarts=3,
        raw_samples=16,
    )
    assert candidate.shape == (1, 2)
    assert torch.isfinite(candidate).all()
    assert torch.isfinite(acq_val).all()
    assert (candidate >= bounds[0] - 1e-6).all()
    assert (candidate <= bounds[1] + 1e-6).all()

    # Standard BoTorch posterior + UCB should also work cleanly.
    post = surrogate.posterior(torch.rand(3, 1, 2, dtype=torch.double))
    assert post.mean.shape == (3, 1, 1)
    post_noisy = surrogate.posterior(torch.rand(3, 1, 2, dtype=torch.double), observation_noise=True)
    assert post_noisy.mean.shape == (3, 1, 1)
    post_transformed = surrogate.posterior(
        torch.rand(3, 1, 2, dtype=torch.double),
        posterior_transform=ScalarizedPosteriorTransform(torch.tensor([1.0], dtype=torch.double)),
    )
    assert post_transformed.mean.shape == (3, 1, 1)

    ucb = UpperConfidenceBound(model=surrogate, beta=2.0)
    cand_ucb, _ = optimize_acqf(ucb, bounds=bounds, q=1, num_restarts=2, raw_samples=16)
    assert cand_ucb.shape == (1, 2)


def test_mini_bo_loop_refits_cleanly() -> None:
    """Run 3 BO iterations verifying repeated fit + density update + optimize_acqf."""
    torch.manual_seed(99)
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)
    x_obs = torch.rand(3, 2, dtype=torch.double)
    y_obs = -((x_obs - 0.7).square().sum(dim=-1, keepdim=True))

    surrogate = TorchDDURegressionSurrogate(input_dim=2, hidden_dim=16, num_blocks=1)
    for _ in range(3):
        surrogate.fit(x_obs, y_obs, epochs=10, lr=1e-2)
        acqf = RiskAwareUCB(model=surrogate, beta=1.0, lam=1.0)
        cand, _ = optimize_acqf(acqf, bounds=bounds, q=1, num_restarts=2, raw_samples=16)
        cand = cand.detach()
        new_y = -((cand - 0.7).square().sum(dim=-1, keepdim=True))
        x_obs = torch.cat([x_obs, cand], dim=0)
        y_obs = torch.cat([y_obs, new_y], dim=0)

    assert x_obs.shape == (6, 2)
    assert y_obs.shape == (6, 1)
    assert surrogate.is_density_fitted


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        TorchDDURegressionSurrogate()

    with pytest.raises(ValueError, match="exactly one"):
        TorchDDURegressionSurrogate(input_dim=2, base_model=_CustomResNet1D())

    with pytest.raises(ValueError, match="sn_coeff"):
        TorchDDURegressionSurrogate(input_dim=2, sn_coeff=0.0)

    with pytest.raises(ValueError, match="density_jitter"):
        TorchDDURegressionSurrogate(input_dim=2, density_jitter=0.0)

    with pytest.raises(ValueError, match="density_type"):
        TorchDDURegressionSurrogate(input_dim=2, density_type="invalid")

    with pytest.raises(ValueError, match="kde_bandwidth"):
        TorchDDURegressionSurrogate(input_dim=2, kde_bandwidth=0.0)

    with pytest.raises(ValueError, match="min_au_var"):
        TorchDDURegressionSurrogate(input_dim=2, min_au_var=-1e-6)

    surrogate = TorchDDURegressionSurrogate(input_dim=2, hidden_dim=8, num_blocks=1)
    with pytest.raises(ValueError, match="empty"):
        surrogate.fit_density(torch.empty(0, 2))

    with pytest.raises(ValueError, match="at least 2 dimensions"):
        surrogate.fit_density(torch.zeros(2))

    with pytest.raises(ValueError, match="at least 2 dimensions"):
        surrogate.predict_decomposed(torch.zeros(2))

    with pytest.raises(ValueError, match="Sample count mismatch"):
        surrogate.fit(torch.zeros(3, 2), torch.zeros(4, 1))

    with pytest.raises(ValueError, match="epochs"):
        surrogate.fit(torch.zeros(3, 2), torch.zeros(3), epochs=0)
