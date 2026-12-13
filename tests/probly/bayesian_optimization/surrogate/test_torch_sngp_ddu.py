"""Tests for SNGP regression foundation, TorchSNGPDDUSurrogate, and BoTorch integration."""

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
    TorchSNGPDDUSurrogate,
    TorchSNGPNet,
    TorchSNGPSplitNet,
    build_acquisition_function,
    build_surrogate,
    torch_sngp_regression,
)
from probly.bayesian_optimization.surrogate import (  # noqa: E402
    DecomposedSurrogate,
    TorchGaussianRegressionRepresentation,
    TorchNoiseWeightedSNGPLayer,
    TorchSNGPRegressor,
    torch_estimate_noise_variance,
    torch_set_noise_variance,
)
from probly.method.sngp import sngp  # noqa: E402
from probly.quantification import decompose  # noqa: E402
from probly.representer import representer  # noqa: E402


class _ExternalSNGPNet(nn.Module):
    """External 2-output SNGP regression network (matching sngp_regression.py pattern)."""

    def __init__(self, d: int = 2, hidden: int = 16) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


@pytest.mark.parametrize("variant", ["sngp", "sngp_split", "sngp_noise"])
def test_default_construction_variants_no_skipped_layer_warning(
    variant: Literal["sngp", "sngp_split", "sngp_noise"],
) -> None:
    torch.manual_seed(0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        surrogate = TorchSNGPDDUSurrogate(input_dim=2, variant=variant, hidden_dim=16, num_random_features=64)
    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    assert isinstance(surrogate, DecomposedSurrogate)
    assert isinstance(surrogate.sngp_model, TorchSNGPRegressor)
    assert surrogate.feature_dim == 16
    assert surrogate.num_outputs == 1
    assert not surrogate.is_density_fitted
    assert surrogate.noise_weighted == (variant == "sngp_noise")
    if variant == "sngp_split":
        assert surrogate.sngp_layer.sngp.out_features == 1
        assert not nn.utils.parametrize.is_parametrized(surrogate.sngp_model.noise_head, "weight")
    else:
        assert surrogate.sngp_layer.sngp.out_features == 2


def test_sngp_regression_representer_and_decompose_dispatch() -> None:
    """SNGP regression models integrate natively with probly representer and decompose."""
    torch.manual_seed(3)
    for base in (TorchSNGPNet(2, 16), TorchSNGPSplitNet(2, 16)):
        model = torch_sngp_regression(base, num_random_features=64)
        assert isinstance(model, TorchSNGPRegressor)
        x_train = torch.randn(8, 2)
        model.train()
        with torch.no_grad():
            model(x_train)
        model.eval()

        rep = representer(model)
        representation = rep.predict(x_train)
        assert isinstance(representation, TorchGaussianRegressionRepresentation)
        dec = decompose(representation)
        assert dec.aleatoric.shape == (8,)
        assert dec.epistemic.shape == (8,)
        torch.testing.assert_close(dec.total, dec.aleatoric + dec.epistemic)


def test_wraps_existing_sngp_and_sngp_split_models_backwards_compatibly() -> None:
    """Any pre-built probly SNGP regression model (joint or split) can be wrapped cleanly."""
    torch.manual_seed(0)
    for ext_sngp in (
        sngp(_ExternalSNGPNet(d=3, hidden=12), num_random_features=64, ridge_penalty=0.5),
        torch_sngp_regression(TorchSNGPSplitNet(3, 12), num_random_features=64, ridge_penalty=0.5),
    ):
        surrogate = TorchSNGPDDUSurrogate(sngp_model=ext_sngp, eu_mode="gp")
        assert surrogate.feature_dim == 12

        x_train = torch.randn(8, 3)
        y_train = x_train[:, :1] ** 2
        surrogate.fit(x_train, y_train, epochs=10, warmup_mse_epochs=4, lr=1e-2)

        x_test = torch.randn(4, 3)
        with torch.no_grad():
            raw_out, raw_var = ext_sngp(x_test)
            mean, eu_var, au_var = surrogate.predict_decomposed(x_test)

        torch.testing.assert_close(mean, raw_out[:, :1])
        torch.testing.assert_close(eu_var, raw_var[:, :1].clamp_min(0.0))
        torch.testing.assert_close(au_var, nn.functional.softplus(raw_out[:, 1:2]) + surrogate.min_au_var)
        # No lingering forward pre-hooks left on the underlying SNGPLayer.
        assert len(surrogate.sngp_layer._forward_pre_hooks) == 0  # noqa: SLF001


def test_noise_weighted_sngp_variant_and_helper() -> None:
    """Noise-weighted SNGP upgrades SNGPLayer and shrinks in-domain GP variance for small noise."""
    torch.manual_seed(13)
    x_train = torch.rand(12, 2)
    y_train = torch.sin(3.0 * x_train[:, :1])

    surrogate = TorchSNGPDDUSurrogate(input_dim=2, variant="sngp_noise", hidden_dim=16, num_random_features=64)
    surrogate.fit(x_train, y_train, epochs=15, warmup_mse_epochs=5, lr=1e-2)
    assert isinstance(surrogate.sngp_layer, TorchNoiseWeightedSNGPLayer)
    assert surrogate.sngp_layer.noise_variance > 0.0

    # Comparing large vs small observation noise variance on the same model:
    torch_set_noise_variance(surrogate.sngp_model, 1.0, x_train)
    _, gp_large_noise, _, _ = surrogate.predict_components(x_train)
    torch_set_noise_variance(surrogate.sngp_model, 0.02, x_train)
    _, gp_small_noise, _, _ = surrogate.predict_components(x_train)
    assert gp_small_noise.mean().item() < gp_large_noise.mean().item()

    est_noise = torch_estimate_noise_variance(surrogate.sngp_model, x_train)
    assert est_noise > 0.0


@pytest.mark.parametrize("density_type", ["gaussian", "kde"])
@pytest.mark.parametrize("n_points", [1, 2, 3, 5])
def test_fit_and_density_stable_with_few_points(
    density_type: Literal["gaussian", "kde"],
    n_points: int,
) -> None:
    """Fitting and Cholesky precision inversion must stay stable when N << feature_dim."""
    torch.manual_seed(42)
    surrogate = TorchSNGPDDUSurrogate(
        input_dim=2,
        hidden_dim=24,
        num_random_features=64,
        density_jitter=1e-4,
        density_type=density_type,
    )
    x_train = torch.rand(n_points, 2)
    y_train = torch.sin(3.0 * x_train[:, :1]) + 0.05 * torch.randn(n_points, 1)

    losses = surrogate.fit(x_train, y_train, epochs=12, warmup_mse_epochs=5, lr=1e-2)
    assert len(losses) == 12
    assert all(torch.isfinite(torch.tensor(loss)) for loss in losses)
    assert surrogate.is_density_fitted
    assert torch.isfinite(surrogate.feature_mean).all()
    assert torch.isfinite(surrogate.feature_covariance).all()
    assert torch.isfinite(surrogate.feature_precision).all()

    ident = surrogate.feature_covariance.double() @ surrogate.feature_precision.double()
    torch.testing.assert_close(ident, torch.eye(surrogate.feature_dim, dtype=torch.double), atol=1e-3, rtol=1e-3)


def test_density_refit_across_bo_iterations() -> None:
    """Calling fit_density with updated BO data refreshes feature mean and precision."""
    torch.manual_seed(7)
    surrogate = TorchSNGPDDUSurrogate(input_dim=2, hidden_dim=16, num_random_features=64)

    x_init = 0.05 * torch.randn(3, 2)
    surrogate.fit_density(x_init)
    mean_1 = surrogate.feature_mean.clone()
    prec_1 = surrogate.feature_precision.clone()

    x_next = torch.cat([x_init, torch.full((4, 2), 2.5)], dim=0)
    surrogate.fit_density(x_next)
    assert not torch.allclose(surrogate.feature_mean, mean_1)
    assert not torch.allclose(surrogate.feature_precision, prec_1)
    assert torch.isfinite(surrogate.feature_precision).all()


def test_predict_components_eu_modes_dimension_norm_and_ood_signal() -> None:
    """Verify combined/gp/ddu consistency, dimension normalization, and OOD growth."""
    torch.manual_seed(11)
    surrogate = TorchSNGPDDUSurrogate(
        input_dim=2,
        hidden_dim=16,
        num_random_features=64,
        eu_mode="combined",
        ddu_weight=0.5,
        density_type="gaussian",
        normalize_ddu_by_dim=True,
    )
    x_train = 0.1 * torch.randn(12, 2)
    y_train = x_train.sum(dim=-1, keepdim=True) + 0.05 * torch.randn(12, 1)
    surrogate.fit(x_train, y_train, epochs=20, warmup_mse_epochs=5, lr=1e-2)

    x_query = torch.tensor([[0.0, 0.0], [10.0, 10.0]], dtype=torch.double)
    mean_c, gp_var, ddu_var, au_var = surrogate.predict_components(x_query)

    # Far-OOD Mahalanobis distance must strictly exceed in-distribution distance.
    assert ddu_var[1].item() > ddu_var[0].item()

    # Check dimension normalization scaling against raw Mahalanobis distance.
    surrogate.feature_density.normalize_by_dim = False
    _, _, ddu_raw, _ = surrogate.predict_components(x_query)
    torch.testing.assert_close(ddu_var * surrogate.feature_dim, ddu_raw)
    surrogate.feature_density.normalize_by_dim = True

    mean_comb, eu_comb, au_comb = surrogate.predict_decomposed(x_query)
    torch.testing.assert_close(mean_comb, mean_c)
    torch.testing.assert_close(au_comb, au_var)
    torch.testing.assert_close(eu_comb, gp_var + 0.5 * ddu_var)

    # Surrogate representation integrates with probly.quantification.decompose.
    dec = decompose(surrogate.represent(x_query))
    torch.testing.assert_close(dec.epistemic, eu_comb.squeeze(-1))
    torch.testing.assert_close(dec.aleatoric, au_comb.squeeze(-1))
    torch.testing.assert_close(dec.total, (eu_comb + au_comb).squeeze(-1))

    surrogate.eu_mode = "gp"
    _, eu_gp, _ = surrogate.predict_decomposed(x_query)
    torch.testing.assert_close(eu_gp, gp_var)

    surrogate.eu_mode = "ddu"
    _, eu_ddu, _ = surrogate.predict_decomposed(x_query)
    torch.testing.assert_close(eu_ddu, 0.5 * ddu_var)


@pytest.mark.parametrize("variant", ["sngp", "sngp_split", "sngp_noise"])
@pytest.mark.parametrize("eu_mode", ["combined", "gp", "ddu"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    ("x_shape", "expected_shape"),
    [
        ((4, 2), (4, 1)),
        ((5, 1, 2), (5, 1, 1)),
        ((1, 1, 2), (1, 1, 1)),
        ((3, 4, 1, 2), (3, 4, 1, 1)),
    ],
)
def test_predict_decomposed_shapes_and_dtypes(
    variant: Literal["sngp", "sngp_split", "sngp_noise"],
    eu_mode: Literal["combined", "gp", "ddu"],
    dtype: torch.dtype,
    x_shape: tuple[int, ...],
    expected_shape: tuple[int, ...],
) -> None:
    torch.manual_seed(1)
    surrogate = TorchSNGPDDUSurrogate(
        input_dim=2,
        variant=variant,
        hidden_dim=16,
        num_random_features=64,
        eu_mode=eu_mode,
    )
    surrogate.fit(torch.randn(5, 2), torch.randn(5, 1), epochs=5, warmup_mse_epochs=2)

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


@pytest.mark.parametrize("variant", ["sngp", "sngp_split", "sngp_noise"])
@pytest.mark.parametrize("eu_mode", ["combined", "gp", "ddu"])
@pytest.mark.parametrize("component", ["mean", "eu_var", "au_var"])
def test_gradients_flow_to_x(
    variant: Literal["sngp", "sngp_split", "sngp_noise"],
    eu_mode: Literal["combined", "gp", "ddu"],
    component: str,
) -> None:
    """Gradients must flow cleanly back to X for all SNGP variants and EU modes."""
    torch.manual_seed(5)
    surrogate = TorchSNGPDDUSurrogate(
        input_dim=2,
        variant=variant,
        hidden_dim=16,
        num_random_features=64,
        eu_mode=eu_mode,
    )
    x_train = torch.rand(6, 2)
    y_train = torch.sin(4.0 * x_train[:, :1])
    surrogate.fit(x_train, y_train, epochs=15, warmup_mse_epochs=5, lr=1e-2)

    x_query = torch.rand(4, 1, 2, dtype=torch.double, requires_grad=True)
    mean, eu_var, au_var = surrogate.predict_decomposed(x_query)
    out = {"mean": mean, "eu_var": eu_var, "au_var": au_var}[component]
    out.sum().backward()

    assert x_query.grad is not None
    assert x_query.grad.shape == x_query.shape
    assert torch.isfinite(x_query.grad).all()
    assert x_query.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("registry_name", ["sngp", "sngp_ddu", "sngp_split_ddu", "sngp_noise_ddu"])
def test_risk_aware_ucb_optimize_acqf_and_mini_bo_loop(registry_name: str) -> None:
    """Verify registry aliases, RiskAwareUCB, BoTorch UCB, and 3-step BO loop."""
    torch.manual_seed(21)
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)
    x_obs = torch.rand(4, 2, dtype=torch.double)
    y_obs = -((x_obs - 0.6).square().sum(dim=-1, keepdim=True))

    surrogate = build_surrogate(
        registry_name,
        input_dim=2,
        hidden_dim=16,
        num_random_features=64,
    )
    assert isinstance(surrogate, TorchSNGPDDUSurrogate)

    for _ in range(3):
        surrogate.fit(x_obs, y_obs, epochs=12, warmup_mse_epochs=4, lr=1e-2)
        acqf = build_acquisition_function("risk_aware_ucb", model=surrogate, beta=1.0, lam=1.0)
        assert isinstance(acqf, RiskAwareUCB)

        x_check = torch.rand(3, 1, 2, dtype=torch.double, requires_grad=True)
        scores = acqf(x_check)
        assert scores.shape == (3,)
        scores.sum().backward()
        assert x_check.grad is not None
        assert torch.isfinite(x_check.grad).all()

        cand, val = optimize_acqf(acqf, bounds=bounds, q=1, num_restarts=2, raw_samples=16)
        assert cand.shape == (1, 2)
        assert torch.isfinite(cand).all()
        assert torch.isfinite(val).all()
        assert (cand >= bounds[0] - 1e-6).all()
        assert (cand <= bounds[1] + 1e-6).all()

        cand = cand.detach()
        new_y = -((cand - 0.6).square().sum(dim=-1, keepdim=True))
        x_obs = torch.cat([x_obs, cand], dim=0)
        y_obs = torch.cat([y_obs, new_y], dim=0)

    assert x_obs.shape == (7, 2)
    assert surrogate.is_density_fitted

    # Standard BoTorch posterior & UpperConfidenceBound must also work.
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


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        TorchSNGPDDUSurrogate()

    ext = sngp(_ExternalSNGPNet(), num_random_features=32)
    with pytest.raises(ValueError, match="exactly one"):
        TorchSNGPDDUSurrogate(input_dim=2, sngp_model=ext)

    with pytest.raises(ValueError, match="SNGPLayer"):
        TorchSNGPDDUSurrogate(sngp_model=nn.Linear(2, 2))

    wrong_out = sngp(nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 3)), num_random_features=16)
    with pytest.raises(ValueError, match=r"1 .* or 2"):
        TorchSNGPDDUSurrogate(sngp_model=wrong_out)

    with pytest.raises(ValueError, match="variant"):
        TorchSNGPDDUSurrogate(input_dim=2, variant="invalid")

    with pytest.raises(ValueError, match="eu_mode"):
        TorchSNGPDDUSurrogate(input_dim=2, eu_mode="invalid")

    with pytest.raises(ValueError, match="ddu_weight"):
        TorchSNGPDDUSurrogate(input_dim=2, ddu_weight=-0.1)

    with pytest.raises(ValueError, match="min_au_var"):
        TorchSNGPDDUSurrogate(input_dim=2, min_au_var=0.0)

    with pytest.raises(ValueError, match="noise_variance"):
        TorchSNGPDDUSurrogate(input_dim=2, noise_variance=0.0)

    with pytest.raises(ValueError, match="positive"):
        torch_set_noise_variance(ext, 0.0)

    with pytest.raises(ValueError, match="SNGPLayer"):
        torch_set_noise_variance(nn.Linear(2, 2), 0.1)

    with pytest.raises(ValueError, match="input_dim"):
        TorchSNGPNet(0)

    with pytest.raises(ValueError, match="hidden_dim"):
        TorchSNGPSplitNet(2, 0)

    surrogate = TorchSNGPDDUSurrogate(input_dim=2, hidden_dim=8, num_random_features=16)
    with pytest.raises(ValueError, match="empty"):
        surrogate.fit_density(torch.empty(0, 2))

    with pytest.raises(ValueError, match="at least 2 dimensions"):
        surrogate.predict_components(torch.zeros(2))

    with pytest.raises(ValueError, match="Sample count mismatch"):
        surrogate.fit(torch.zeros(3, 2), torch.zeros(4, 1))

    with pytest.raises(ValueError, match="warmup_mse_epochs"):
        surrogate.fit(torch.zeros(3, 2), torch.zeros(3), warmup_mse_epochs=-1)
