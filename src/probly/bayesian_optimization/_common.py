"""Backend-agnostic helpers for Bayesian optimization with probly surrogates."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, cast

from probly.method.dropout import DropoutPredictor
from probly.quantification import decompose
from probly.quantification.decomposition.decomposition import AleatoricDecomposition, EpistemicDecomposition
from probly.quantification.decomposition.variance import SecondOrderVarianceDecomposition
from probly.representation.sample import Sample
from probly.representer import representer

if TYPE_CHECKING:
    from collections.abc import Sequence

UNCERTAINTIES = ("aleatoric", "epistemic", "total")
"""Names of the uncertainties a surrogate can hand to an acquisition function."""


class SurrogateFactory(Protocol):
    """Builds and trains a probly predictor from all observations of an optimization step.

    Bayesian optimization refits the surrogate after every new observation. A factory hides how a
    probly method builds its network, trains it and runs post-training steps, so the optimization
    loop only calls it with the data and wraps the result in a BoTorch model.
    """

    def __call__(self, x: Any, y: Any) -> Any:  # noqa: ANN401
        """Return a trained probly predictor.

        Args:
            x: Inputs of shape ``(n, d)``.
            y: Observations of shape ``(n, 1)``.
        """
        ...


def uncertainties(predictor: Any, x: Any, num_samples: int = 30) -> tuple[Any, Any, Any]:  # noqa: ANN401
    """Predict the mean, the aleatoric and the epistemic uncertainty at the points ``x``.

    The same path is used for every probly method: representer, then decomposition.
    Sample-based methods (ensemble, dropout) produce several Gaussians per point; their variance is
    split with :class:`~probly.quantification.decomposition.variance.SecondOrderVarianceDecomposition`.
    Methods that produce one Gaussian per point (e.g. SNGP regression) use the default decomposition.

    Args:
        predictor: A trained probly predictor with a Gaussian output.
        x: Input points of shape ``(n, d)``.
        num_samples: Number of forward passes for dropout predictors.

    Returns:
        A tuple ``(mean, aleatoric, epistemic)``, each of shape ``(n,)``.

    Raises:
        TypeError: If the predictor's representation cannot be split into aleatoric and epistemic parts.
    """
    kwargs = {"num_samples": num_samples} if isinstance(predictor, DropoutPredictor) else {}
    representation = representer(predictor, **kwargs).predict(x)
    if isinstance(representation, Sample):
        mean = representation.tensor.mean.mean(dim=-1).squeeze(-1)
        dec = SecondOrderVarianceDecomposition(representation)
    else:
        mean = representation.mean
        dec = decompose(representation)
    if not (isinstance(dec, AleatoricDecomposition) and isinstance(dec, EpistemicDecomposition)):
        msg = f"{type(predictor).__name__} does not give an aleatoric/epistemic decomposition"
        raise TypeError(msg)
    aleatoric, epistemic = cast("Any", dec.aleatoric), cast("Any", dec.epistemic)
    return mean, aleatoric.squeeze(-1), epistemic.squeeze(-1)


def estimate_noise_variance(predictor: Any, x: Any) -> float:  # noqa: ANN401
    """Estimate the noise level of the data as the mean aleatoric uncertainty at the points ``x``.

    Args:
        predictor: A trained probly predictor with a Gaussian output.
        x: Input points of shape ``(n, d)``.

    Returns:
        The mean aleatoric variance over ``x``.
    """
    _, au, _ = uncertainties(predictor, x)
    return au.detach().mean().item()


def schedule_for(uncertainty: str | Sequence[str], steps: int) -> list[str]:
    """Turn an uncertainty setting into one uncertainty name per optimization step.

    Args:
        uncertainty: One name from :data:`UNCERTAINTIES` for all steps, or one name per step.
        steps: Number of optimization steps.

    Returns:
        A list with one uncertainty name per step.

    Raises:
        ValueError: If a name is unknown or the number of names does not match ``steps``.
    """
    schedule = [uncertainty] * steps if isinstance(uncertainty, str) else list(uncertainty)
    if len(schedule) != steps:
        msg = f"need one uncertainty per step ({steps}), got {len(schedule)}"
        raise ValueError(msg)
    for name in schedule:
        if name not in UNCERTAINTIES:
            msg = f"uncertainty must be one of {UNCERTAINTIES}, got {name!r}"
            raise ValueError(msg)
    return schedule
