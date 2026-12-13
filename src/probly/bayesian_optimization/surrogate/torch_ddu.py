"""Torch DDU regression surrogate for Bayesian optimization."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultivariateNormal
import torch
from torch import Tensor, nn

from probly.method.ddu import ddu
from probly.utils.torch import torch_head_dimension

from .torch_density import DensityType, TorchFeatureDensity

if TYPE_CHECKING:
    from botorch.acquisition.objective import PosteriorTransform
    from botorch.posteriors import Posterior

    from probly.method.ddu.torch import TorchDDUPredictor

_MAX_LOG_AU_VAR = 20.0
_MIN_POSTERIOR_VAR = 1e-9


class TorchResidualBlock(nn.Module):
    """Residual MLP block compatible with ``torch.fx`` tracing for DDU and SNGP."""

    def __init__(self, hidden_dim: int) -> None:
        """Initialize the residual block.

        Args:
            hidden_dim: Width of the residual hidden representation.
        """
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.act1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.act2 = nn.ReLU()

    def forward(self, x: Tensor) -> Tensor:
        """Apply the residual block transformation."""
        return x + self.act2(self.fc2(self.act1(self.fc1(x))))


class TorchResidualMLP(nn.Module):
    """Distance-preserving residual MLP ending in a linear head for DDU or SNGP."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_blocks: int = 2,
        input_scale: float = 3.0,
        res_weight: float = 0.15,
        output_dim: int = 1,
    ) -> None:
        """Initialize the distance-preserving residual MLP backbone.

        Concatenates scaled input coordinates with spectral-normalized residual
        features before the output head so feature-space distances remain
        sensitive to input geometry (bi-Lipschitz behavior).

        Args:
            input_dim: Dimensionality of the input space.
            hidden_dim: Width of each residual hidden layer.
            num_blocks: Number of residual blocks.
            input_scale: Positive scaling factor on the direct input skip path.
            res_weight: Non-negative scaling weight on the residual feature branch.
            output_dim: Output dimension of the final ``nn.Linear`` head (``1``
                for DDU placeholder, ``2`` for heteroscedastic SNGP regression).

        Raises:
            ValueError: If any dimension or scale parameter is out of range.
        """
        if input_dim <= 0:
            msg = f"`input_dim` must be positive, got {input_dim}."
            raise ValueError(msg)
        if hidden_dim <= 0:
            msg = f"`hidden_dim` must be positive, got {hidden_dim}."
            raise ValueError(msg)
        if num_blocks <= 0:
            msg = f"`num_blocks` must be positive, got {num_blocks}."
            raise ValueError(msg)
        if input_scale <= 0:
            msg = f"`input_scale` must be strictly positive, got {input_scale}."
            raise ValueError(msg)
        if res_weight < 0:
            msg = f"`res_weight` must be non-negative, got {res_weight}."
            raise ValueError(msg)
        if output_dim <= 0:
            msg = f"`output_dim` must be positive, got {output_dim}."
            raise ValueError(msg)
        super().__init__()
        self.input_scale = float(input_scale)
        self.res_weight = float(res_weight)
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.input_act = nn.ReLU()
        self.blocks = nn.Sequential(*(TorchResidualBlock(hidden_dim) for _ in range(num_blocks)))
        self.head = nn.Linear(input_dim + hidden_dim, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        """Map inputs through the distance-preserving backbone and final head."""
        h = self.input_act(self.input_proj(x))
        h = self.blocks(h)
        features = torch.cat([x * self.input_scale, self.res_weight * h], dim=-1)
        return self.head(features)


class TorchHeteroscedasticHead(nn.Module):
    """Heteroscedastic regression head predicting mean and log aleatoric variance."""

    def __init__(self, in_features: int) -> None:
        """Initialize the heteroscedastic regression head.

        Args:
            in_features: Dimensionality of the encoder feature vector.

        Raises:
            ValueError: If ``in_features`` is not positive.
        """
        if in_features <= 0:
            msg = f"`in_features` must be positive, got {in_features}."
            raise ValueError(msg)
        super().__init__()
        self.mean_layer = nn.Linear(in_features, 1)
        self.log_var_layer = nn.Linear(in_features, 1)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """Predict ``(mean, log_au_var)`` from encoder features.

        Args:
            features: Feature tensor of shape ``(*batch_shape, in_features)``.

        Returns:
            A tuple ``(mean, log_au_var)``, each of shape ``(*batch_shape, 1)``.
        """
        return self.mean_layer(features), self.log_var_layer(features)


class TorchDDURegressionSurrogate(Model):
    """DDU-based heteroscedastic regression surrogate compatible with BoTorch.

    Combines a spectrally-normalized feature encoder created via
    :func:`probly.method.ddu.ddu`, a heteroscedastic Gaussian regression head
    for aleatoric uncertainty (AU), and a :class:`TorchFeatureDensity` model for
    epistemic uncertainty (EU).

    Predictions via :meth:`predict_decomposed` stay fully differentiable with
    respect to the input tensor ``X`` so BoTorch's ``optimize_acqf`` can optimize
    decomposed acquisition functions such as :class:`RiskAwareUCB` directly.
    """

    def __init__(
        self,
        input_dim: int | None = None,
        *,
        base_model: nn.Module | None = None,
        hidden_dim: int = 64,
        num_blocks: int = 2,
        sn_coeff: float = 3.0,
        density_jitter: float = 1e-4,
        density_type: DensityType = "kde",
        kde_bandwidth: float | None = None,
        min_au_var: float = 1e-6,
    ) -> None:
        """Initialize the DDU regression surrogate.

        Args:
            input_dim: Input dimensionality used to build a default
                :class:`TorchResidualMLP` when ``base_model`` is not provided.
            base_model: Optional custom PyTorch module ending in an ``nn.Linear``
                head to be transformed with :func:`probly.method.ddu.ddu`.
                Mutually exclusive with ``input_dim``.
            hidden_dim: Hidden width for the default residual MLP.
            num_blocks: Number of residual blocks for the default residual MLP.
            sn_coeff: Lipschitz spectral-normalization coefficient passed to
                :func:`probly.method.ddu.ddu`.
            density_jitter: Positive diagonal jitter added to the empirical feature
                covariance matrix before inversion for numerical stability.
            density_type: Feature density estimator used for ``eu_var``:
                ``"kde"`` (local Gaussian kernel density in feature space) or
                ``"gaussian"`` (single global Gaussian Mahalanobis distance).
            kde_bandwidth: Optional positive kernel bandwidth for ``density_type="kde"``.
            min_au_var: Positive lower clamp applied to predicted aleatoric variance.

        Raises:
            ValueError: If neither or both of ``input_dim`` and ``base_model`` are
                provided, or if any numeric or mode argument is invalid.
        """
        if (input_dim is None) == (base_model is None):
            msg = "Provide exactly one of `input_dim` or `base_model`."
            raise ValueError(msg)
        if sn_coeff <= 0:
            msg = f"`sn_coeff` must be strictly positive, got {sn_coeff}."
            raise ValueError(msg)
        if min_au_var <= 0:
            msg = f"`min_au_var` must be strictly positive, got {min_au_var}."
            raise ValueError(msg)

        super().__init__()
        backbone = base_model if base_model is not None else TorchResidualMLP(input_dim or 1, hidden_dim, num_blocks)
        ddu_predictor = cast("TorchDDUPredictor", ddu(backbone, sn_coeff=sn_coeff))

        self.encoder: nn.Module = ddu_predictor.encoder
        self.feature_dim: int = torch_head_dimension(ddu_predictor.classification_head, "in_features")
        self.regression_head = TorchHeteroscedasticHead(self.feature_dim)
        self.feature_density = TorchFeatureDensity(
            self.feature_dim,
            density_jitter=density_jitter,
            density_type=density_type,
            kde_bandwidth=kde_bandwidth,
        )

        self.sn_coeff = float(sn_coeff)
        self.density_jitter = float(density_jitter)
        self.density_type: DensityType = density_type
        self.kde_bandwidth: float | None = float(kde_bandwidth) if kde_bandwidth is not None else None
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
    def train_features(self) -> Tensor:
        """Stored training feature vectors from :attr:`feature_density`."""
        return self.feature_density.train_features

    @property
    def is_density_fitted(self) -> bool:
        """Whether :meth:`fit_density` has been run at least once."""
        return self.feature_density.is_fitted

    @property
    def effective_bandwidth(self) -> float:
        """Bandwidth currently used when ``density_type == 'kde'``."""
        return self.feature_density.effective_bandwidth

    def _encoder_dtype_and_device(self) -> tuple[torch.dtype, torch.device]:
        param = next(self.encoder.parameters(), None)
        if param is not None:
            return param.dtype, param.device
        return self.feature_mean.dtype, self.feature_mean.device

    def _log_var_to_au_var(self, log_au_var: Tensor) -> Tensor:
        return log_au_var.clamp(max=_MAX_LOG_AU_VAR).exp().clamp_min(self.min_au_var)

    def fit_density(self, X: Tensor) -> None:  # noqa: N803
        """Fit feature-space Gaussian density parameters on training inputs.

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

        encoder_dtype, encoder_device = self._encoder_dtype_and_device()
        was_training = self.encoder.training
        self.encoder.eval()
        try:
            with torch.no_grad():
                features = self.encoder(x_flat.to(device=encoder_device, dtype=encoder_dtype))
        finally:
            self.encoder.train(was_training)
        self.feature_density.fit(features)

    def fit(
        self,
        X: Tensor,  # noqa: N803
        Y: Tensor,  # noqa: N803
        *,
        epochs: int = 200,
        lr: float = 1e-2,
        weight_decay: float = 0.0,
    ) -> list[float]:
        """Train the encoder and heteroscedastic head with Gaussian NLL, then fit feature density.

        Args:
            X: Training inputs of shape ``(N, d)``.
            Y: Training targets of shape ``(N,)`` or ``(N, 1)``.
            epochs: Number of Adam optimization steps.
            lr: Learning rate for Adam.
            weight_decay: Weight decay coefficient for Adam.

        Returns:
            List of scalar training loss values, one per epoch.

        Raises:
            ValueError: If ``X`` or ``Y`` has invalid shape, empty samples, or
                non-positive ``epochs`` / ``lr``.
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

        encoder_dtype, encoder_device = self._encoder_dtype_and_device()
        x_train = X.to(device=encoder_device, dtype=encoder_dtype)
        y_train = y_target.to(device=encoder_device, dtype=encoder_dtype)

        criterion = nn.GaussianNLLLoss()
        optimizer = torch.optim.Adam(
            [*self.encoder.parameters(), *self.regression_head.parameters()],
            lr=lr,
            weight_decay=weight_decay,
        )

        losses: list[float] = []
        self.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            features = self.encoder(x_train)
            mean, log_au_var = self.regression_head(features)
            au_var = self._log_var_to_au_var(log_au_var)
            loss = criterion(mean, y_train, au_var)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        self.eval()
        self.fit_density(x_train)
        return losses

    def predict_decomposed(self, X: Tensor) -> tuple[Tensor, Tensor, Tensor]:  # noqa: N803
        """Predict decomposed ``(mean, eu_var, au_var)`` preserving gradients to ``X``.

        Args:
            X: Input tensor of shape ``(*batch_shape, d)`` (for example ``(N, d)``
                or BoTorch's ``(batch, q, d)``).

        Returns:
            Tuple ``(mean, eu_var, au_var)``, each of shape ``(*batch_shape, 1)``
            with the same dtype and device as ``X``.

        Raises:
            ValueError: If ``X`` has fewer than 2 dimensions.
        """
        if X.ndim < 2:
            msg = f"Expected `X` with at least 2 dimensions (*batch_shape, d), got shape {tuple(X.shape)}."
            raise ValueError(msg)

        orig_dtype = X.dtype
        orig_device = X.device
        encoder_dtype, encoder_device = self._encoder_dtype_and_device()

        x_in = X.to(device=encoder_device, dtype=encoder_dtype)
        leading_shape = x_in.shape[:-1]
        x_flat = x_in.reshape(-1, x_in.shape[-1])

        features = self.encoder(x_flat)
        mean_flat, log_au_var_flat = self.regression_head(features)
        au_var_flat = self._log_var_to_au_var(log_au_var_flat)
        eu_var_flat = self.feature_density(features)

        out_shape = (*leading_shape, 1)
        mean = mean_flat.reshape(out_shape).to(device=orig_device, dtype=orig_dtype)
        eu_var = eu_var_flat.reshape(out_shape).to(device=orig_device, dtype=orig_dtype)
        au_var = au_var_flat.reshape(out_shape).to(device=orig_device, dtype=orig_dtype).clamp_min(self.min_au_var)
        return mean, eu_var, au_var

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
