"""Base class for acquisition functions using decomposed epistemic and aleatoric uncertainty."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Protocol, cast

from botorch.acquisition import AnalyticAcquisitionFunction
from botorch.exceptions import UnsupportedError
from botorch.utils.transforms import t_batch_mode_transform

if TYPE_CHECKING:
    from botorch.acquisition.objective import PosteriorTransform
    from botorch.models.model import Model
    from torch import Tensor


class _DecomposedPredictor(Protocol):
    """Protocol for models exposing ``predict_decomposed(X)``."""

    def predict_decomposed(self, X: Tensor) -> tuple[Tensor, Tensor, Tensor]:  # noqa: N803
        """Return ``(mean, eu_var, au_var)`` for input ``X``."""
        ...


def _squeeze_to_batch_shape(tensor: Tensor, x_ndim: int) -> Tensor:
    """Squeeze trailing single-output and q=1 dimensions without collapsing batch dims."""
    if tensor.ndim == x_ndim:
        if tensor.shape[-1] != 1:
            msg = f"Expected single-output predictions with trailing dim 1, got shape {tuple(tensor.shape)}."
            raise ValueError(msg)
        tensor = tensor.squeeze(-1)
    if tensor.ndim == x_ndim - 1:
        if tensor.shape[-1] != 1:
            msg = f"Expected q=1 dimension of size 1, got shape {tuple(tensor.shape)}."
            raise ValueError(msg)
        tensor = tensor.squeeze(-1)
    return tensor


class DecomposedAcquisitionFunction(AnalyticAcquisitionFunction):
    """Base class for analytic acquisition functions using decomposed (EU / AU) uncertainty."""

    def __init__(
        self,
        model: Model,
        posterior_transform: PosteriorTransform | None = None,
        eps: float = 1e-9,
    ) -> None:
        """Initialize the decomposed acquisition function.

        Args:
            model: A fitted single-outcome BoTorch model exposing
                ``predict_decomposed(X)`` directly or via ``model.probly_model``.
            posterior_transform: Not supported because predictions bypass
                ``model.posterior``. Must be ``None``.
            eps: Strictly positive lower clamp applied to predicted variances before
                taking square roots to prevent ``NaN`` gradients.

        Raises:
            UnsupportedError: If ``posterior_transform`` is provided or ``model`` has
                multiple outputs.
            ValueError: If ``eps`` is not strictly positive.
            TypeError: If neither ``model.probly_model`` nor ``model`` provides a
                callable ``predict_decomposed`` method.
        """
        if posterior_transform is not None:
            msg = f"{type(self).__name__} does not support `posterior_transform`."
            raise UnsupportedError(msg)
        if eps <= 0:
            msg = f"`eps` must be strictly positive, got {eps}."
            raise ValueError(msg)
        super().__init__(model=model, posterior_transform=posterior_transform)
        self._get_probly_model()
        self.eps = eps

    def _get_probly_model(self) -> _DecomposedPredictor:
        probly_model = getattr(self.model, "probly_model", None)
        if probly_model is None:
            probly_model = self.model
        if not callable(getattr(probly_model, "predict_decomposed", None)):
            msg = (
                "Model must expose a callable `predict_decomposed(X)` method directly "
                "or via `model.probly_model.predict_decomposed(X)`."
            )
            raise TypeError(msg)
        return cast("_DecomposedPredictor", probly_model)

    def _get_decomposed(self, X: Tensor) -> tuple[Tensor, Tensor, Tensor]:  # noqa: N803
        """Return ``(mean, eu_std, au_std)`` with shape matching the t-batch shape of ``X``."""
        probly_model = self._get_probly_model()
        mean, eu_var, au_var = probly_model.predict_decomposed(X)
        mean = _squeeze_to_batch_shape(mean, X.ndim)
        eu_std = _squeeze_to_batch_shape(eu_var, X.ndim).clamp_min(self.eps).sqrt()
        au_std = _squeeze_to_batch_shape(au_var, X.ndim).clamp_min(self.eps).sqrt()
        return mean, eu_std, au_std

    @t_batch_mode_transform(expected_q=1)  # ty: ignore[invalid-argument-type]
    def forward(self, X: Tensor) -> Tensor:  # noqa: N803
        """Evaluate the acquisition function at ``X`` of shape ``(*batch_shape, 1, d)``."""
        return self._evaluate(X)

    @abstractmethod
    def _evaluate(self, X: Tensor) -> Tensor:  # noqa: N803
        """Compute acquisition values of shape ``(*batch_shape,)`` for t-batched ``X``."""
