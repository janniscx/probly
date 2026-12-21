"""Torch surrogate factories that build and train probly models for Bayesian optimization.

A surrogate factory is called with all observations ``(x, y)`` of the current optimization step
and returns a trained probly predictor, which :class:`~probly.bayesian_optimization.botorch.ProblyModel`
turns into a BoTorch model. Every factory builds a fresh network, applies a probly method and trains
the result with a Gaussian negative log-likelihood after a short mean-squared-error warm-up.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn

from probly.method.dropout import dropout
from probly.method.ensemble import ensemble
from probly.method.sngp import reset_precision_matrix
from probly.predictor import GaussianDistributionPredictor

from ._common import estimate_noise_variance
from .torch_sngp import set_noise_variance, sngp_regression

if TYPE_CHECKING:
    from collections.abc import Callable


def _torch_mlp_body(in_features: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_features, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())


class TorchGaussianMLP(nn.Module):
    """MLP with a mean head and a variance head, the base network for ensembles and dropout.

    Args:
        in_features: Number of input dimensions.
        hidden: Width of the two hidden layers.
    """

    def __init__(self, in_features: int, hidden: int = 64) -> None:
        """Build the network."""
        super().__init__()
        self.body = _torch_mlp_body(in_features, hidden)
        self.mean_head = nn.Linear(hidden, 1)
        self.var_head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the mean and the variance, each of shape ``(n, 1)``."""
        h = self.body(x)
        return self.mean_head(h), nn.functional.softplus(self.var_head(h)) + 1e-6


GaussianDistributionPredictor.register(TorchGaussianMLP)


class TorchSNGPMLP(nn.Module):
    """MLP with a single head for the mean and the raw variance, the base network for SNGP.

    :func:`~probly.bayesian_optimization.torch_sngp.sngp_regression` turns the head into the GP output layer, so both
    the mean and the noise estimate come from the GP layer.

    Args:
        in_features: Number of input dimensions.
        hidden: Width of the two hidden layers.
    """

    def __init__(self, in_features: int, hidden: int = 64) -> None:
        """Build the network."""
        super().__init__()
        self.body = _torch_mlp_body(in_features, hidden)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return mean and raw variance stacked in the last dimension (plus the GP variance after SNGP)."""
        return self.head(self.body(x))


class TorchSNGPSplitMLP(nn.Module):
    """MLP with a plain noise head and a mean head that SNGP turns into the GP output layer.

    Only the mean gets a GP layer, the noise (aleatoric uncertainty) comes from an ordinary
    linear layer. The mean head is registered last, so it is the layer SNGP replaces.

    Args:
        in_features: Number of input dimensions.
        hidden: Width of the two hidden layers.
    """

    def __init__(self, in_features: int, hidden: int = 64) -> None:
        """Build the network."""
        super().__init__()
        self.body = _torch_mlp_body(in_features, hidden)
        self.noise_head = nn.Linear(hidden, 1)
        self.mean_head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return mean and raw variance stacked in the last dimension (plus the GP variance after SNGP)."""
        h = self.body(x)
        noise = self.noise_head(h)
        gp = self.mean_head(h)
        if isinstance(gp, tuple):
            mean, var = gp
            return torch.cat([mean, noise], dim=-1), torch.cat([var, torch.full_like(var, 1e-12)], dim=-1)
        return torch.cat([gp, noise], dim=-1)


def _torch_gaussian_loss(
    step: int, warmup_steps: int, mean: torch.Tensor, variance: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    if step < warmup_steps:
        return nn.functional.mse_loss(mean, y)
    return nn.functional.gaussian_nll_loss(mean, y, variance)


def _torch_train(
    net: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    config: TorchSurrogate,
    forward: Callable[[nn.Module, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    before_step: Callable[[nn.Module], None] | None = None,
) -> None:
    opt = torch.optim.Adam(net.parameters(), lr=config.lr)
    net.train()
    for step in range(config.steps):
        if before_step is not None:
            before_step(net)
        opt.zero_grad()
        mean, variance = forward(net, x)
        _torch_gaussian_loss(step, config.warmup_steps, mean, variance, y).backward()
        opt.step()
    net.eval()


def _torch_gaussian_forward(net: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return net(x)


def _torch_sngp_forward(net: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    outputs, _ = net(x)
    return outputs[:, :1], nn.functional.softplus(outputs[:, 1:]) + 1e-6


@dataclass
class TorchSurrogate(ABC):
    """Shared settings of all torch surrogate factories.

    Args:
        hidden: Width of the two hidden layers.
        steps: Number of full-batch training steps per fit.
        warmup_steps: Number of initial steps that fit only the mean with a mean squared error.
        lr: Learning rate of the Adam optimizer.
        seed: If given, every fit uses this seed without changing the global random state.
            If ``None``, the global random state is used.
    """

    hidden: int = 64
    steps: int = 600
    warmup_steps: int = 150
    lr: float = 5e-3
    seed: int | None = None

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> nn.Module:
        """Build and train a probly predictor on the observations.

        Args:
            x: Inputs of shape ``(n, d)``.
            y: Observations of shape ``(n, 1)``.

        Returns:
            The trained probly predictor.
        """
        if self.seed is None:
            return self._fit(x, y)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            return self._fit(x, y)

    @abstractmethod
    def _fit(self, x: torch.Tensor, y: torch.Tensor) -> nn.Module:
        """Build and train the predictor, implemented by every method."""


@dataclass
class TorchEnsembleSurrogate(TorchSurrogate):
    """Deep ensemble of :class:`TorchGaussianMLP` networks.

    The aleatoric uncertainty is the mean of the members' variances, the epistemic uncertainty
    the variance of their means.

    Args:
        num_members: Number of ensemble members, each trained separately.
    """

    num_members: int = 5

    def _fit(self, x: torch.Tensor, y: torch.Tensor) -> nn.Module:
        base = TorchGaussianMLP(x.shape[-1], self.hidden)
        members = ensemble(base, num_members=self.num_members, reset_params=True).to(x.dtype)
        for net in members:
            _torch_train(net, x, y, self, _torch_gaussian_forward)
        return members


@dataclass
class TorchDropoutSurrogate(TorchSurrogate):
    """MC dropout on a :class:`TorchGaussianMLP`.

    The number of stochastic forward passes at prediction time is set on
    :class:`~probly.bayesian_optimization.botorch.ProblyModel` (``num_samples``).

    Args:
        p: Dropout probability.
    """

    p: float = 0.1

    def _fit(self, x: torch.Tensor, y: torch.Tensor) -> nn.Module:
        net = dropout(TorchGaussianMLP(x.shape[-1], self.hidden), p=self.p).to(x.dtype)
        _torch_train(net, x, y, self, _torch_gaussian_forward)
        return net


@dataclass
class TorchSNGPSurrogate(TorchSurrogate):
    """SNGP regression: spectral normalization plus a random Fourier feature GP output layer.

    The epistemic uncertainty is the GP posterior variance, the aleatoric uncertainty the
    predicted noise. The precision matrix is reset before every training step, because every
    step sees all observations.

    Args:
        num_random_features: Number of random Fourier features of the GP layer.
        split_noise: If ``True``, the noise comes from a plain linear head
            (:class:`TorchSNGPSplitMLP`) instead of the GP layer.
        estimate_noise: If ``True``, the GP layer is weighted with the estimated noise variance
            after training (see :func:`~probly.bayesian_optimization.torch_sngp.set_noise_variance`).
    """

    num_random_features: int = 256
    split_noise: bool = False
    estimate_noise: bool = False

    def _fit(self, x: torch.Tensor, y: torch.Tensor) -> nn.Module:
        base_cls = TorchSNGPSplitMLP if self.split_noise else TorchSNGPMLP
        net = sngp_regression(base_cls(x.shape[-1], self.hidden), num_random_features=self.num_random_features)
        if self.split_noise:
            nn.utils.parametrize.remove_parametrizations(net.noise_head, "weight")
        net = net.to(x.dtype)
        _torch_train(net, x, y, self, _torch_sngp_forward, before_step=reset_precision_matrix)
        if self.estimate_noise:
            with torch.no_grad():
                noise = estimate_noise_variance(net, x)
            set_noise_variance(net, noise, x)
        return net
