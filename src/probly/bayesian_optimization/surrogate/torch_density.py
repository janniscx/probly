"""Differentiable feature-space Gaussian density module for DDU BO surrogates."""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor, nn

DensityType = Literal["kde", "gaussian"]

_AUTO_BANDWIDTH_FRACTION = 0.2
_MIN_BANDWIDTH = 1e-3


class TorchFeatureDensity(nn.Module):
    """Differentiable feature-space density estimator for DDU epistemic uncertainty.

    Fits a regularized Gaussian distribution ``N(mu, cov + jitter * I)`` via
    double-precision Cholesky inversion (stable even for ``N = 1``) and stores
    training features for optional multi-center Gaussian KDE evaluation.

    All forward computations run purely in PyTorch without ``torch.no_grad()``
    or ``.detach()``, preserving gradients with respect to the input features.
    """

    feature_mean: Tensor
    feature_covariance: Tensor
    feature_precision: Tensor
    train_features: Tensor

    def __init__(
        self,
        feature_dim: int,
        *,
        density_jitter: float = 1e-4,
        density_type: DensityType = "gaussian",
        kde_bandwidth: float | None = None,
        normalize_by_dim: bool = False,
    ) -> None:
        """Initialize the feature-space density module.

        Args:
            feature_dim: Dimensionality of the encoder feature vectors.
            density_jitter: Positive diagonal jitter added to the empirical
                covariance matrix before inversion.
            density_type: Density mode for :meth:`forward`: ``"gaussian"``
                (single-Gaussian squared Mahalanobis distance) or ``"kde"``
                (negative log Gaussian KDE over stored training features).
            kde_bandwidth: Optional positive kernel bandwidth for ``"kde"`` mode.
                When ``None``, automatically calibrated from the median pairwise
                feature distance during :meth:`fit`.
            normalize_by_dim: If ``True`` and ``density_type == "gaussian"``,
                divide the squared Mahalanobis distance by ``feature_dim`` so
                in-distribution scores stay ``O(1)`` independent of feature width.

        Raises:
            ValueError: If ``feature_dim``, ``density_jitter``, ``density_type``,
                or ``kde_bandwidth`` is invalid.
        """
        if feature_dim <= 0:
            msg = f"`feature_dim` must be positive, got {feature_dim}."
            raise ValueError(msg)
        if density_jitter <= 0:
            msg = f"`density_jitter` must be strictly positive, got {density_jitter}."
            raise ValueError(msg)
        if density_type not in ("kde", "gaussian"):
            msg = f"`density_type` must be 'kde' or 'gaussian', got {density_type!r}."
            raise ValueError(msg)
        if kde_bandwidth is not None and kde_bandwidth <= 0:
            msg = f"`kde_bandwidth` must be strictly positive when provided, got {kde_bandwidth}."
            raise ValueError(msg)

        super().__init__()
        self.feature_dim = feature_dim
        self.density_jitter = float(density_jitter)
        self.density_type: DensityType = density_type
        self.kde_bandwidth: float | None = float(kde_bandwidth) if kde_bandwidth is not None else None
        self.normalize_by_dim = bool(normalize_by_dim)
        self._effective_bandwidth: float = float(kde_bandwidth) if kde_bandwidth is not None else 1.0
        self._is_fitted = False

        self.register_buffer("feature_mean", torch.zeros(feature_dim))
        self.register_buffer("feature_covariance", torch.eye(feature_dim))
        self.register_buffer("feature_precision", torch.eye(feature_dim))
        self.register_buffer("train_features", torch.zeros(1, feature_dim))

    @property
    def is_fitted(self) -> bool:
        """Whether :meth:`fit` has been called at least once."""
        return self._is_fitted

    @property
    def effective_bandwidth(self) -> float:
        """Bandwidth currently used in ``density_type == 'kde'`` mode."""
        return self._effective_bandwidth

    def fit(self, features: Tensor) -> None:
        """Fit the feature-space Gaussian parameters from training feature vectors.

        Safe to call repeatedly on every BO iteration, including with a single
        data point (``N = 1``).

        Args:
            features: Feature matrix of shape ``(N, feature_dim)`` (or any tensor
                whose last dimension equals ``feature_dim``).

        Raises:
            ValueError: If ``features`` has invalid rank, empty samples, or wrong
                feature dimensionality.
        """
        if features.ndim < 2:
            msg = f"Expected `features` with at least 2 dimensions (N, F), got shape {tuple(features.shape)}."
            raise ValueError(msg)
        if features.shape[-1] != self.feature_dim:
            msg = f"Expected feature_dim={self.feature_dim}, got {features.shape[-1]}."
            raise ValueError(msg)

        z_flat = features.detach().reshape(-1, self.feature_dim)
        n_samples = z_flat.shape[0]
        if n_samples == 0:
            msg = "Cannot fit feature density on an empty feature tensor."
            raise ValueError(msg)

        with torch.no_grad():
            z64 = z_flat.to(dtype=torch.float64)
            mean64 = z64.mean(dim=0)
            if n_samples > 1:
                centered = z64 - mean64
                cov64 = (centered.T @ centered) / (n_samples - 1)
            else:
                cov64 = torch.zeros(
                    (self.feature_dim, self.feature_dim),
                    dtype=torch.float64,
                    device=z64.device,
                )
            cov64 = 0.5 * (cov64 + cov64.T)
            eye64 = torch.eye(self.feature_dim, dtype=torch.float64, device=z64.device)
            cov64 = cov64 + self.density_jitter * eye64
            chol = torch.linalg.cholesky(cov64)
            precision64 = torch.cholesky_inverse(chol)
            precision64 = 0.5 * (precision64 + precision64.T)

            if self.kde_bandwidth is not None:
                bw = self.kde_bandwidth
            elif n_samples > 1:
                pdist = torch.cdist(z64, z64)
                upper = pdist[torch.triu(torch.ones_like(pdist, dtype=torch.bool), diagonal=1)]
                bw = max(float(upper.median().item()) * _AUTO_BANDWIDTH_FRACTION, _MIN_BANDWIDTH)
            else:
                bw = 1.0

        self.feature_mean.copy_(mean64.to(device=self.feature_mean.device, dtype=self.feature_mean.dtype))
        self.feature_covariance.copy_(
            cov64.to(device=self.feature_covariance.device, dtype=self.feature_covariance.dtype)
        )
        self.feature_precision.copy_(
            precision64.to(device=self.feature_precision.device, dtype=self.feature_precision.dtype)
        )
        self.train_features = z_flat.to(device=self.feature_mean.device, dtype=self.feature_mean.dtype)
        self._effective_bandwidth = bw
        self._is_fitted = True

    def forward(self, features: Tensor) -> Tensor:
        """Evaluate differentiable epistemic uncertainty scores in feature space.

        Args:
            features: Feature tensor of shape ``(M, feature_dim)``.

        Returns:
            Non-negative epistemic uncertainty tensor of shape ``(M, 1)``.
        """
        if self.density_type == "kde" and self._is_fitted:
            train_z = self.train_features.to(device=features.device, dtype=features.dtype)
            diff = features.unsqueeze(1) - train_z.unsqueeze(0)  # (M, N, F)
            dist_sq = (diff * diff).sum(dim=-1)
            bw_sq = self._effective_bandwidth * self._effective_bandwidth
            log_density = torch.logsumexp(-0.5 * dist_sq / bw_sq, dim=-1) - math.log(train_z.shape[0])
            return (-log_density).clamp_min(0.0).unsqueeze(-1)

        diff = features - self.feature_mean.to(device=features.device, dtype=features.dtype)
        precision = self.feature_precision.to(device=features.device, dtype=features.dtype)
        mahalanobis_sq = ((diff @ precision) * diff).sum(dim=-1, keepdim=True).clamp_min(0.0)
        if self.normalize_by_dim:
            return mahalanobis_sq / float(self.feature_dim)
        return mahalanobis_sq
