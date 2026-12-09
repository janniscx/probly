"""Risk-aware Upper Confidence Bound acquisition function using EU and AU."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base import DecomposedAcquisitionFunction

if TYPE_CHECKING:
    from botorch.acquisition.objective import PosteriorTransform
    from botorch.models.model import Model
    from torch import Tensor


class RiskAwareUCB(DecomposedAcquisitionFunction):
    """UCB that rewards epistemic uncertainty (EU) and penalizes aleatoric noise (AU)."""

    def __init__(
        self,
        model: Model,
        beta: float = 1.0,
        lam: float = 2.0,
        maximize: bool = True,
        posterior_transform: PosteriorTransform | None = None,
        eps: float = 1e-9,
    ) -> None:
        """Initialize the Risk-Aware UCB acquisition function.

        Args:
            model: A fitted single-outcome BoTorch model exposing
                ``predict_decomposed(X)`` directly or via ``model.probly_model``.
            beta: Exploration weight multiplying the epistemic standard deviation.
            lam: Risk-aversion weight penalizing the aleatoric standard deviation.
            maximize: If ``True``, maximize the objective; otherwise minimize.
            posterior_transform: Not supported; must be ``None``.
            eps: Strictly positive lower clamp applied to predicted variances.

        Raises:
            ValueError: If ``beta < 0`` or ``lam < 0`` or ``eps <= 0``.
        """
        if beta < 0:
            msg = f"`beta` must be non-negative, got {beta}."
            raise ValueError(msg)
        if lam < 0:
            msg = f"`lam` must be non-negative, got {lam}."
            raise ValueError(msg)
        super().__init__(model=model, posterior_transform=posterior_transform, eps=eps)
        self.beta = float(beta)
        self.lam = float(lam)
        self.maximize = maximize

    def _evaluate(self, X: Tensor) -> Tensor:  # noqa: N803
        """Compute ``mu + beta * eu_std - lam * au_std``."""
        mean, eu_std, au_std = self._get_decomposed(X)
        mu = mean if self.maximize else -mean
        return mu + self.beta * eu_std - self.lam * au_std
