"""Bridge from probly models to BoTorch, so any probly model can serve as a BoTorch surrogate."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultivariateNormal

from ._common import UNCERTAINTIES, uncertainties

if TYPE_CHECKING:
    from botorch.acquisition.objective import PosteriorTransform
    from botorch.posteriors import Posterior
    from torch import Tensor


class ProblyModel(Model):
    """A BoTorch model that wraps an already trained probly predictor.

    The predictor is built and trained outside this class, so the same bridge works with every
    probly method that predicts a Gaussian (ensemble, dropout, SNGP regression, ...).
    ``uncertainty`` selects which variance the posterior carries and thus which uncertainty the
    acquisition function explores with.

    Args:
        predictor: A trained probly predictor with a Gaussian output.
        uncertainty: One of ``"aleatoric"``, ``"epistemic"`` or ``"total"``.
        num_samples: Number of stochastic forward passes for dropout predictors.

    Raises:
        ValueError: If ``uncertainty`` is not one of the names above.
    """

    num_outputs = 1

    def __init__(self, predictor: Any, uncertainty: str = "epistemic", num_samples: int = 30) -> None:  # noqa: ANN401
        """Initialize the model with a trained predictor and an uncertainty setting."""
        super().__init__()
        if uncertainty not in UNCERTAINTIES:
            msg = f"uncertainty must be one of {UNCERTAINTIES}, got {uncertainty!r}"
            raise ValueError(msg)
        self.predictor = predictor
        self.uncertainty = uncertainty
        self.num_samples = num_samples

    def posterior(
        self,
        X: Tensor,  # noqa: N803
        output_indices: list[int] | None = None,
        observation_noise: bool | Tensor = False,  # noqa: ARG002
        posterior_transform: PosteriorTransform | None = None,
    ) -> Posterior:
        """Return an independent Gaussian posterior at the points ``X``.

        Args:
            X: Input points of shape ``(..., q, d)``.
            output_indices: Must be ``None`` or ``[0]``, the model has a single output.
            observation_noise: Ignored, the selected uncertainty decides the variance.
            posterior_transform: Optional transform applied to the posterior.

        Returns:
            A posterior with mean and variance of shape ``(..., q, 1)``.

        Raises:
            ValueError: If ``output_indices`` selects anything but the single output.
        """
        if output_indices is not None and list(output_indices) != [0]:
            msg = f"ProblyModel has a single output, got output_indices={output_indices}"
            raise ValueError(msg)
        mean, eu, au = self.predict_decomposed(X)
        if self.uncertainty == "aleatoric":
            var = au
        elif self.uncertainty == "epistemic":
            var = eu
        else:
            var = au + eu
        posterior = GPyTorchPosterior(MultivariateNormal(mean, var.clamp_min(1e-9).diag_embed()))
        if posterior_transform is not None:
            return posterior_transform(posterior)
        return posterior

    def predict_decomposed(self, X: Tensor) -> tuple[Tensor, Tensor, Tensor]:  # noqa: N803
        """Return the mean and both uncertainties at ``X``, independent of the ``uncertainty`` switch.

        This is the interface of the decomposed acquisition functions in
        :mod:`probly.bayesian_optimization.acquisition`, which weigh the epistemic and the aleatoric
        uncertainty separately.

        Args:
            X: Input points of shape ``(..., q, d)``.

        Returns:
            A tuple ``(mean, epistemic variance, aleatoric variance)``, each of shape ``(..., q)``.
        """
        shape = X.shape[:-1]
        mean, au, eu = uncertainties(self.predictor, X.reshape(-1, X.shape[-1]), num_samples=self.num_samples)
        return mean.reshape(shape), eu.reshape(shape), au.reshape(shape)
