"""Hybrid SNGP-regression + DDU surrogate for Bayesian optimization."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultivariateNormal
import torch
from torch import Tensor, nn

from probly.layers.torch import SNGPLayer
from probly.method.sngp import reset_precision_matrix

from .torch_density import DensityType, TorchFeatureDensity
from .torch_sngp import (
    SNGPVariant,
    TorchGaussianRegressionRepresentation,
    TorchSNGPNet,
    TorchSNGPSplitNet,
    torch_estimate_noise_variance,
    torch_set_noise_variance,
    torch_sngp_regression,
)

if TYPE_CHECKING:
    from botorch.acquisition.objective import PosteriorTransform
    from botorch.posteriors import Posterior

EUMode = Literal["combined", "gp", "ddu"]

_SNGP_REGRESSION_OUTPUTS = 2
_ALLOWED_LAYER_OUTPUTS = (1, 2)
_MIN_POSTERIOR_VAR = 1e-9


def _find_sngp_layer(model: nn.Module) -> SNGPLayer:
    """Locate the single ``SNGPLayer`` inside an SNGP regression model.

    Accepts both standard 2-output SNGP heads (``TorchSNGPNet`` / ``SNGPNet``)
    and split-head models whose GP mean head has 1 output (``TorchSNGPSplitNet``
    / ``SNGPSplitNet``).
    """
    layers = [m for m in model.modules() if isinstance(m, SNGPLayer)]
    if len(layers) != 1:
        msg = f"Expected exactly one SNGPLayer in `sngp_model`, found {len(layers)}."
        raise ValueError(msg)
    layer = layers[0]
    out_features = layer.sngp.out_features
    if out_features not in _ALLOWED_LAYER_OUTPUTS:
        msg = (
            f"SNGP regression requires an SNGPLayer with 1 (split head) or 2 "
            f"(joint mean/noise head) outputs, got {out_features}."
        )
        raise ValueError(msg)
    return layer


class TorchSNGPDDUSurrogate(Model):
    """SNGP regression surrogate enriched with DDU feature-space density EU.

    Built directly on top of SNGP heteroscedastic regression (supporting the
    ``"sngp"``, ``"sngp_split"``, and ``"sngp_noise"`` variants, as well as any
    externally constructed ``sngp(..., task="regression")`` or ``probly`` SNGP
    regression model). In a single differentiable forward pass:

    - A temporary forward pre-hook on the :class:`SNGPLayer` captures the
      penultimate spectrally-normalized features ``h`` without mutating or
      breaking existing SNGP behavior.
    - The SNGP regression model predicts ``(mean, raw_au)`` and RFF-GP variance
      ``gp_var`` (with ``au_var = softplus(raw_au) + min_au_var`` and optional
      noise-weighted precision updates via :func:`torch_set_noise_variance`).
    - :class:`TorchFeatureDensity` fits a regularized Gaussian (or KDE) on the
      training features ``h`` to provide a non-saturating DDU epistemic / OOD
      signal ``ddu_var`` (dimension-normalized squared Mahalanobis distance by
      default, placing ``ddu_var`` on the same ``O(1)`` variance scale as
      ``gp_var``).

    The ``eu_mode`` switch controls what ``predict_decomposed(X)`` returns as
    ``eu_var``:

    - ``"combined"`` (default): ``gp_var + ddu_weight * ddu_var``
    - ``"gp"``: pure SNGP RFF-GP variance ``gp_var`` (backwards-compatible SNGP)
    - ``"ddu"``: pure DDU feature-density score ``ddu_weight * ddu_var``
    """

    def __init__(
        self,
        input_dim: int | None = None,
        *,
        sngp_model: nn.Module | None = None,
        variant: SNGPVariant = "sngp",
        hidden_dim: int = 64,
        num_random_features: int = 256,
        norm_multiplier: float = 6.0,
        ridge_penalty: float = 1.0,
        noise_weighted: bool | None = None,
        noise_variance: float | None = None,
        density_jitter: float = 1e-3,
        density_type: DensityType = "gaussian",
        kde_bandwidth: float | None = None,
        normalize_ddu_by_dim: bool = True,
        eu_mode: EUMode = "combined",
        ddu_weight: float = 0.5,
        min_au_var: float = 1e-6,
    ) -> None:
        """Initialize the hybrid SNGP-regression + DDU surrogate.

        Args:
            input_dim: Input dimensionality used to build a default SNGP
                regression model (selected by ``variant``) when ``sngp_model``
                is not provided.
            sngp_model: Optional pre-built SNGP regression model containing one
                1-output (split) or 2-output (joint) :class:`SNGPLayer`.
                Mutually exclusive with ``input_dim``.
            variant: Built-in SNGP regression architecture when constructing
                from ``input_dim``: ``"sngp"`` (:class:`TorchSNGPNet`),
                ``"sngp_split"`` (:class:`TorchSNGPSplitNet`), or
                ``"sngp_noise"`` (:class:`TorchSNGPNet` with noise-weighted GP
                precision updates).
            hidden_dim: Hidden width for the built-in SNGP regression MLP.
            num_random_features: Number of random Fourier features for the
                built-in :class:`SNGPLayer`.
            norm_multiplier: Spectral norm upper bound passed to
                :func:`torch_sngp_regression`.
            ridge_penalty: Ridge penalty passed to :func:`torch_sngp_regression`.
            noise_weighted: Whether to weight the GP precision matrix by
                ``1 / noise_variance`` during :meth:`fit`. Defaults to ``True``
                when ``variant == "sngp_noise"`` or ``noise_variance`` is set.
            noise_variance: Optional fixed positive observation noise variance
                for noise-weighted GP precision updates. When ``None`` and
                ``noise_weighted`` is ``True``, estimated automatically from
                predicted aleatoric variance during :meth:`fit`.
            density_jitter: Positive diagonal jitter added to the empirical
                feature covariance matrix before Cholesky inversion.
            density_type: Feature density estimator for DDU: ``"gaussian"``
                (single-Gaussian squared Mahalanobis distance) or ``"kde"``.
            kde_bandwidth: Optional positive bandwidth for ``density_type="kde"``.
            normalize_ddu_by_dim: If ``True`` and ``density_type == "gaussian"``,
                divide squared Mahalanobis distance by ``feature_dim`` so
                in-domain DDU scores match the ``O(1)`` scale of ``gp_var``.
            eu_mode: Epistemic uncertainty source: ``"combined"``, ``"gp"``, or
                ``"ddu"``.
            ddu_weight: Non-negative weight multiplying ``ddu_var`` in
                ``"combined"`` and ``"ddu"`` modes.
            min_au_var: Positive lower floor added to ``softplus(raw_au)``.

        Raises:
            ValueError: If neither or both of ``input_dim`` and ``sngp_model``
                are provided, if ``sngp_model`` lacks a valid ``SNGPLayer``,
                or if any configuration argument is invalid.
        """
        if (input_dim is None) == (sngp_model is None):
            msg = "Provide exactly one of `input_dim` or `sngp_model`."
            raise ValueError(msg)
        if variant not in ("sngp", "sngp_split", "sngp_noise"):
            msg = f"`variant` must be 'sngp', 'sngp_split', or 'sngp_noise', got {variant!r}."
            raise ValueError(msg)
        if eu_mode not in ("combined", "gp", "ddu"):
            msg = f"`eu_mode` must be 'combined', 'gp', or 'ddu', got {eu_mode!r}."
            raise ValueError(msg)
        if ddu_weight < 0:
            msg = f"`ddu_weight` must be non-negative, got {ddu_weight}."
            raise ValueError(msg)
        if min_au_var <= 0:
            msg = f"`min_au_var` must be strictly positive, got {min_au_var}."
            raise ValueError(msg)
        if noise_variance is not None and noise_variance <= 0:
            msg = f"`noise_variance` must be strictly positive when provided, got {noise_variance}."
            raise ValueError(msg)

        super().__init__()
        use_noise_weighting = (
            bool(noise_weighted)
            if noise_weighted is not None
            else (variant == "sngp_noise" or noise_variance is not None)
        )

        if sngp_model is not None:
            model = sngp_model
            if noise_variance is not None:
                torch_set_noise_variance(model, noise_variance)
        else:
            dim = input_dim or 1
            base: nn.Module = (
                TorchSNGPSplitNet(dim, hidden_dim) if variant == "sngp_split" else TorchSNGPNet(dim, hidden_dim)
            )
            model = torch_sngp_regression(
                base,
                noise_variance=noise_variance,
                norm_multiplier=norm_multiplier,
                num_random_features=num_random_features,
                ridge_penalty=ridge_penalty,
            )

        self.sngp_model: nn.Module = model
        self.sngp_layer: SNGPLayer = _find_sngp_layer(self.sngp_model)
        self.feature_dim: int = int(self.sngp_layer.W_L.shape[1])
        self.feature_density = TorchFeatureDensity(
            self.feature_dim,
            density_jitter=density_jitter,
            density_type=density_type,
            kde_bandwidth=kde_bandwidth,
            normalize_by_dim=normalize_ddu_by_dim,
        )

        self.variant: SNGPVariant = variant
        self.noise_weighted = use_noise_weighting
        self.noise_variance: float | None = float(noise_variance) if noise_variance is not None else None
        self.eu_mode: EUMode = eu_mode
        self.ddu_weight = float(ddu_weight)
        self.density_jitter = float(density_jitter)
        self.density_type: DensityType = density_type
        self.normalize_ddu_by_dim = bool(normalize_ddu_by_dim)
        self.min_au_var = float(min_au_var)

    @property
    def num_outputs(self) -> int:
        """Number of modeled scalar outputs (always 1)."""
        return 1

    @property
    def batch_shape(self) -> torch.Size:
        """Model batch shape (empty for single-task surrogate)."""
        return torch.Size()

    @property
    def feature_mean(self) -> Tensor:
        """Empirical feature mean buffer from :attr:`feature_density`."""
        return self.feature_density.feature_mean

    @property
    def feature_covariance(self) -> Tensor:
        """Regularized feature covariance buffer from :attr:`feature_density`."""
        return self.feature_density.feature_covariance

    @property
    def feature_precision(self) -> Tensor:
        """Feature precision matrix buffer from :attr:`feature_density`."""
        return self.feature_density.feature_precision

    @property
    def is_density_fitted(self) -> bool:
        """Whether :meth:`fit_density` has been run at least once."""
        return self.feature_density.is_fitted

    def _model_dtype_and_device(self) -> tuple[torch.dtype, torch.device]:
        param = next(self.sngp_model.parameters(), None)
        if param is not None:
            return param.dtype, param.device
        return self.feature_mean.dtype, self.feature_mean.device

    def _forward_with_features(self, x_flat: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Run ``sngp_model(x_flat)`` and capture the penultimate SNGP features."""
        captured: list[Tensor] = []

        def _capture(_module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
            captured.append(inputs[0])

        handle = self.sngp_layer.register_forward_pre_hook(_capture)
        try:
            outputs, gp_var = self.sngp_model(x_flat)
        finally:
            handle.remove()

        if not captured:
            msg = "SNGPLayer was not invoked during forward pass of `sngp_model`."
            raise RuntimeError(msg)
        if outputs.shape[-1] != _SNGP_REGRESSION_OUTPUTS:
            msg = (
                f"SNGP regression model must return {_SNGP_REGRESSION_OUTPUTS} output columns "
                f"(mean, raw noise), got {outputs.shape[-1]}."
            )
            raise ValueError(msg)
        return outputs, gp_var, captured[0]

    def fit_density(self, X: Tensor) -> None:  # noqa: N803
        """Fit the DDU feature-space density on SNGP's penultimate features.

        Safe to call on every BO iteration with updated data (``N >= 1``).

        Args:
            X: Training inputs of shape ``(N, d)`` (or any tensor whose last
                dimension is ``d``).

        Raises:
            ValueError: If ``X`` has fewer than 2 dimensions or zero samples.
        """
        if X.ndim < 2:
            msg = f"Expected `X` with at least 2 dimensions (N, d), got shape {tuple(X.shape)}."
            raise ValueError(msg)
        x_flat = X.reshape(-1, X.shape[-1])
        if x_flat.shape[0] == 0:
            msg = "Cannot fit feature density on an empty input tensor."
            raise ValueError(msg)

        model_dtype, model_device = self._model_dtype_and_device()
        was_training = self.sngp_model.training
        self.sngp_model.eval()
        try:
            with torch.no_grad():
                _, _, features = self._forward_with_features(x_flat.to(device=model_device, dtype=model_dtype))
        finally:
            self.sngp_model.train(was_training)
        self.feature_density.fit(features)

    def fit(
        self,
        X: Tensor,  # noqa: N803
        Y: Tensor,  # noqa: N803
        *,
        epochs: int = 300,
        lr: float = 5e-3,
        warmup_mse_epochs: int = 100,
        weight_decay: float = 0.0,
    ) -> list[float]:
        """Train the SNGP regression model, refresh GP precision, and fit DDU density.

        Follows the SNGP regression recipe: resets the GP precision matrix each
        epoch, fits mean via MSE during warmup and ``(mean, au_var)`` via
        ``nn.GaussianNLLLoss()``, optionally applies noise-weighted GP precision
        updates (``sngp_noise``), and finishes by calling :meth:`fit_density`.

        Args:
            X: Training inputs of shape ``(N, d)``.
            Y: Training targets of shape ``(N,)`` or ``(N, 1)``.
            epochs: Total number of Adam optimization steps.
            lr: Learning rate for Adam.
            warmup_mse_epochs: Initial epochs trained with MSE before switching
                to Gaussian NLL (set to ``0`` for NLL from epoch 0).
            weight_decay: Weight decay coefficient for Adam.

        Returns:
            List of scalar training loss values, one per epoch.

        Raises:
            ValueError: If input shapes or hyperparameters are invalid.
        """
        if X.ndim != 2 or X.shape[0] == 0:
            msg = f"Expected non-empty 2D `X` of shape (N, d), got {tuple(X.shape)}."
            raise ValueError(msg)
        if Y.ndim == 1:
            y_target = Y.unsqueeze(-1)
        elif Y.ndim == 2 and Y.shape[1] == 1:
            y_target = Y
        else:
            msg = f"Expected `Y` of shape (N,) or (N, 1), got {tuple(Y.shape)}."
            raise ValueError(msg)
        if y_target.shape[0] != X.shape[0]:
            msg = f"Sample count mismatch: X has {X.shape[0]} rows, Y has {y_target.shape[0]}."
            raise ValueError(msg)
        if epochs <= 0:
            msg = f"`epochs` must be positive, got {epochs}."
            raise ValueError(msg)
        if lr <= 0:
            msg = f"`lr` must be positive, got {lr}."
            raise ValueError(msg)
        if warmup_mse_epochs < 0:
            msg = f"`warmup_mse_epochs` must be non-negative, got {warmup_mse_epochs}."
            raise ValueError(msg)

        model_dtype, model_device = self._model_dtype_and_device()
        x_train = X.to(device=model_device, dtype=model_dtype)
        y_train = y_target.to(device=model_device, dtype=model_dtype)

        nll = nn.GaussianNLLLoss()
        optimizer = torch.optim.Adam(self.sngp_model.parameters(), lr=lr, weight_decay=weight_decay)

        losses: list[float] = []
        self.sngp_model.train()
        for step in range(epochs):
            reset_precision_matrix(self.sngp_model)
            optimizer.zero_grad()
            outputs, _ = self.sngp_model(x_train)
            mean = outputs[:, :1]
            au_var = nn.functional.softplus(outputs[:, 1:2]) + self.min_au_var
            loss = nn.functional.mse_loss(mean, y_train) if step < warmup_mse_epochs else nll(mean, y_train, au_var)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        if self.noise_weighted:
            noise_var = (
                self.noise_variance
                if self.noise_variance is not None
                else torch_estimate_noise_variance(self.sngp_model, x_train, min_au_var=self.min_au_var)
            )
            torch_set_noise_variance(self.sngp_model, noise_var, x_train)
        else:
            # One clean pass with final weights so SNGP precision reflects the converged model.
            reset_precision_matrix(self.sngp_model)
            self.sngp_layer.train()
            with torch.no_grad():
                self.sngp_model(x_train)

        self.sngp_model.eval()
        self.fit_density(x_train)
        return losses

    def predict_components(self, X: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:  # noqa: N803
        """Return differentiable ``(mean, gp_var, ddu_var, au_var)`` in a single pass.

        No ``torch.no_grad()`` or ``.detach()`` is used, so gradients flow cleanly
        back to ``X`` through all four components.

        Args:
            X: Input tensor of shape ``(*batch_shape, d)``.

        Returns:
            Tuple ``(mean, gp_var, ddu_var, au_var)``, each of shape
            ``(*batch_shape, 1)`` matching the dtype and device of ``X``.

        Raises:
            ValueError: If ``X`` has fewer than 2 dimensions.
        """
        if X.ndim < 2:
            msg = f"Expected `X` with at least 2 dimensions (*batch_shape, d), got shape {tuple(X.shape)}."
            raise ValueError(msg)

        orig_dtype = X.dtype
        orig_device = X.device
        model_dtype, model_device = self._model_dtype_and_device()

        x_in = X.to(device=model_device, dtype=model_dtype)
        leading_shape = x_in.shape[:-1]
        x_flat = x_in.reshape(-1, x_in.shape[-1])

        layer_was_training = self.sngp_layer.training
        if layer_was_training:
            self.sngp_layer.eval()
        try:
            outputs, gp_var_raw, features = self._forward_with_features(x_flat)
        finally:
            if layer_was_training:
                self.sngp_layer.train(True)

        mean_flat = outputs[:, :1]
        au_var_flat = nn.functional.softplus(outputs[:, 1:2]) + self.min_au_var
        gp_var_flat = gp_var_raw[:, :1].clamp_min(0.0)
        ddu_var_flat = self.feature_density(features)

        out_shape = (*leading_shape, 1)
        mean = mean_flat.reshape(out_shape).to(device=orig_device, dtype=orig_dtype)
        gp_var = gp_var_flat.reshape(out_shape).to(device=orig_device, dtype=orig_dtype)
        ddu_var = ddu_var_flat.reshape(out_shape).to(device=orig_device, dtype=orig_dtype)
        au_var = au_var_flat.reshape(out_shape).to(device=orig_device, dtype=orig_dtype).clamp_min(self.min_au_var)
        return mean, gp_var, ddu_var, au_var

    def predict_decomposed(self, X: Tensor) -> tuple[Tensor, Tensor, Tensor]:  # noqa: N803
        """Predict decomposed ``(mean, eu_var, au_var)`` preserving gradients to ``X``.

        Args:
            X: Input tensor of shape ``(*batch_shape, d)`` (for example ``(N, d)``
                or BoTorch's ``(batch, q, d)``).

        Returns:
            Tuple ``(mean, eu_var, au_var)``, each of shape ``(*batch_shape, 1)``
            with the same dtype and device as ``X``.
        """
        mean, gp_var, ddu_var, au_var = self.predict_components(X)
        if self.eu_mode == "gp":
            eu_var = gp_var
        elif self.eu_mode == "ddu":
            eu_var = self.ddu_weight * ddu_var
        else:
            eu_var = gp_var + self.ddu_weight * ddu_var
        return mean, eu_var, au_var

    def represent(self, X: Tensor) -> TorchGaussianRegressionRepresentation:  # noqa: N803
        """Return a ``probly`` :class:`TorchGaussianRegressionRepresentation` for ``X``.

        Compatible with :func:`probly.quantification.decompose` to obtain
        ``aleatoric``, ``epistemic``, and ``total`` (``AU + EU``) uncertainties.

        Args:
            X: Input tensor of shape ``(*batch_shape, d)``.

        Returns:
            A :class:`TorchGaussianRegressionRepresentation` with squeezed trailing
            scalar dimensions matching ``*batch_shape``.
        """
        mean, eu_var, au_var = self.predict_decomposed(X)
        return TorchGaussianRegressionRepresentation(
            mean=mean.squeeze(-1),
            aleatoric_variance=au_var.squeeze(-1),
            epistemic_variance=eu_var.squeeze(-1),
        )

    def posterior(
        self,
        X: Tensor,  # noqa: N803
        output_indices: list[int] | None = None,  # noqa: ARG002
        observation_noise: bool | Tensor = False,
        posterior_transform: PosteriorTransform | None = None,
    ) -> Posterior:
        """Compute a BoTorch Gaussian posterior over ``X``.

        Args:
            X: Candidate tensor of shape ``(*batch_shape, q, d)``.
            output_indices: Unused (single-output model).
            observation_noise: If truthy, add aleatoric variance to the posterior
                covariance diagonal.
            posterior_transform: Optional BoTorch posterior transform.

        Returns:
            A :class:`GPyTorchPosterior` (or transformed :class:`Posterior`).
        """
        mean, eu_var, au_var = self.predict_decomposed(X)
        include_noise = (
            bool(observation_noise) if isinstance(observation_noise, bool) else bool(observation_noise.any())
        )
        var = (eu_var + au_var) if include_noise else eu_var
        mean_mvn = mean.squeeze(-1)
        var_mvn = var.squeeze(-1).clamp_min(_MIN_POSTERIOR_VAR)
        posterior = GPyTorchPosterior(MultivariateNormal(mean_mvn, torch.diag_embed(var_mvn)))
        if posterior_transform is not None:
            return posterior_transform(posterior)
        return posterior
