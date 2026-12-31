"""A small Bayesian optimization loop with a built-in trial log.

:class:`BayesianOptimizer` proposes parameters, collects the results and writes every finished trial
to a JSON Lines file, from which an interrupted run can continue. Any probly model can be the
surrogate, through the factories in :mod:`probly.bayesian_optimization.torch`, and any BoTorch
acquisition function can choose the next trial.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import logging
import math
from pathlib import Path
import re
import time
from typing import TYPE_CHECKING, Any

from botorch.acquisition import LogExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.model import Model
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood
import torch
from torch.quasirandom import SobolEngine

from ._common import UNCERTAINTIES, SurrogateFactory
from ._trials import Range, Trial, append_line, append_trial, drop_unfinished_line, read_log
from .botorch import ProblyModel

if TYPE_CHECKING:
    from botorch.acquisition import AcquisitionFunction

logger = logging.getLogger(__name__)

MIN_OBSERVATIONS = 2
"""Number of successful trials needed to fit a surrogate."""


@dataclass(frozen=True)
class Observations:
    """The successful trials as the surrogate sees them.

    Args:
        x: Parameters scaled to ``[0, 1]`` (log parameters on their log scale), shape ``(n, d)``.
        y: Standardized objective values, shape ``(n, 1)``. Larger is always better: the sign is
            flipped when the objective is minimized.
        trials: The trial behind every row, e.g. to model a logged metric as well.
    """

    x: torch.Tensor
    y: torch.Tensor
    trials: list[Trial]


type AcquisitionFactory = Callable[[Model, Observations], AcquisitionFunction]
type Objective = Callable[[Trial], float | tuple[float, Mapping[str, float | None]]]


def gp_surrogate(x: torch.Tensor, y: torch.Tensor) -> SingleTaskGP:
    """Fit BoTorch's standard Gaussian process, the usual baseline for probly surrogates.

    Args:
        x: Inputs of shape ``(n, d)``.
        y: Observations of shape ``(n, 1)``.

    Returns:
        The fitted Gaussian process.
    """
    model = SingleTaskGP(x, y)
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model


def log_expected_improvement(model: Model, observations: Observations) -> LogExpectedImprovement:
    """Build log expected improvement over the best observation, the default acquisition function."""
    return LogExpectedImprovement(model, best_f=observations.y.max())


class BayesianOptimizer:
    """Bayesian optimization over a box of numeric parameters, one trial at a time.

    The first trials follow a Sobol sequence. After that, every proposal fits the surrogate to all
    successful trials and maximizes the acquisition function. Use :meth:`run` to optimize a Python
    function, or :meth:`ask` and :meth:`tell` to keep control of the evaluation.

    Proposals depend only on the settings, the seed and the previous results. They do not touch
    the global random state, and a resumed run proposes what the uninterrupted one would have.

    Every finished trial is also reported with :mod:`logging` at level ``INFO``. Call
    ``logging.basicConfig(level=logging.INFO)`` to see it.

    Args:
        parameters: The search space.
        surrogate: Called with ``(x, y)`` from :class:`Observations`. Returns a trained probly
            predictor or a BoTorch model such as :func:`gp_surrogate`.
        acquisition: Called with the BoTorch model and the :class:`Observations`. Returns the
            acquisition function to maximize.
        uncertainty: The uncertainty that a probly predictor passes on as its posterior variance
            (see :class:`~probly.bayesian_optimization.botorch.ProblyModel`). Has no effect on
            surrogates that already return a BoTorch model.
        minimize: Whether smaller objective values are better.
        num_initial: Number of Sobol trials before the surrogate takes over.
        seed: Seed of all proposals.
        log_path: JSON Lines file for the trials, readable with
            :func:`~probly.bayesian_optimization.read_log`. ``None`` keeps them in memory only.
        resume: Continue the run in ``log_path`` if the file exists.
        num_restarts: Number of starting points when maximizing the acquisition function.
        raw_samples: Number of random points from which the starting points are selected.

    Raises:
        ValueError: If a setting is invalid or differs from the settings in the resumed log.
        FileExistsError: If ``log_path`` exists and ``resume`` is ``False``.
    """

    def __init__(
        self,
        parameters: Sequence[Range],
        surrogate: SurrogateFactory | Callable[[torch.Tensor, torch.Tensor], Any],
        acquisition: AcquisitionFactory = log_expected_improvement,
        *,
        uncertainty: str = "epistemic",
        minimize: bool = True,
        num_initial: int = 8,
        seed: int = 0,
        log_path: str | Path | None = None,
        resume: bool = False,
        num_restarts: int = 10,
        raw_samples: int = 256,
    ) -> None:
        """Set up a new run or load the one to resume."""
        self.parameters = list(parameters)
        names = {parameter.name for parameter in self.parameters}
        if not names or len(names) != len(self.parameters):
            msg = "parameters must be non-empty and have unique names"
            raise ValueError(msg)
        if uncertainty not in UNCERTAINTIES:
            msg = f"uncertainty must be one of {UNCERTAINTIES}, got {uncertainty!r}"
            raise ValueError(msg)
        if num_initial < MIN_OBSERVATIONS:
            msg = f"num_initial must be at least {MIN_OBSERVATIONS}, got {num_initial}"
            raise ValueError(msg)
        self.surrogate = surrogate
        self.acquisition = acquisition
        self.uncertainty = uncertainty
        self.minimize = minimize
        self.num_initial = num_initial
        self.seed = seed
        self.num_restarts = num_restarts
        self.raw_samples = raw_samples
        self.log_path = None if log_path is None else Path(log_path)
        self.trials: list[Trial] = []
        self._open_trial: Trial | None = None
        self._asked_at = 0.0
        if self.log_path is not None:
            self._open_log(self.log_path, resume=resume)

    @property
    def settings(self) -> dict[str, Any]:
        """The settings of the run, as written to the first line of the log."""
        return {
            "parameters": [asdict(parameter) for parameter in self.parameters],
            "surrogate": _describe(self.surrogate),
            "acquisition": _describe(self.acquisition),
            "uncertainty": self.uncertainty,
            "minimize": self.minimize,
            "num_initial": self.num_initial,
            "seed": self.seed,
            "num_restarts": self.num_restarts,
            "raw_samples": self.raw_samples,
        }

    @property
    def best_trial(self) -> Trial | None:
        """The trial with the best observed value, ``None`` if no trial succeeded yet."""
        successful = [trial for trial in self.trials if trial.value is not None]
        return max(successful, key=self._score, default=None)

    def ask(self) -> Trial:
        """Propose the next trial.

        Until its result is reported with :meth:`tell`, the same trial is returned again.
        """
        if self._open_trial is None:
            successful = [trial for trial in self.trials if trial.value is not None]
            index = len(self.trials)
            if index < self.num_initial or len(successful) < MIN_OBSERVATIONS:
                position, source = self._sobol_position(index), "sobol"
            else:
                position, source = self._best_position(index, successful), "bo"
            values = {p.name: p.from_unit(u) for p, u in zip(self.parameters, position, strict=True)}
            self._open_trial = Trial(index, values, source)
        self._asked_at = time.perf_counter()
        return self._open_trial

    def tell(self, trial: Trial, value: float, metrics: Mapping[str, float | None] | None = None) -> Trial:
        """Report and log the result of a trial.

        Args:
            trial: The trial returned by :meth:`ask`.
            value: The objective value. ``nan`` or an infinite value marks the trial as failed: it
                is logged, but the surrogate does not see it. To steer the search away from
                failures, report a bad finite value instead.
            metrics: Further numbers to log with the trial. Non-finite numbers are logged as ``None``.

        Returns:
            The finished trial.

        Raises:
            ValueError: If ``trial`` is not the open trial.
        """
        if self._open_trial is None or trial != self._open_trial:
            msg = f"trial {trial.index} is not the open trial"
            raise ValueError(msg)
        finished = replace(
            trial,
            value=_finite_or_none(value),
            metrics={name: _finite_or_none(metric) for name, metric in (metrics or {}).items()},
            seconds=time.perf_counter() - self._asked_at,
        )
        if self.log_path is not None:
            append_trial(self.log_path, finished)
        self.trials.append(finished)
        self._open_trial = None
        self._report(finished)
        return finished

    def run(self, objective: Objective, total_trials: int) -> list[Trial]:
        """Optimize a function until the run has ``total_trials`` trials, resumed ones included.

        An exception in the objective stops the run without logging the trial. Calling
        :meth:`run` again, or resuming from the log, repeats that trial.

        Args:
            objective: Called with a :class:`~probly.bayesian_optimization.Trial`. Returns the
                objective value, or a tuple of the value and a dictionary of metrics to log.
            total_trials: Number of trials after which to stop.

        Returns:
            All trials of the run.
        """
        while len(self.trials) < total_trials:
            trial = self.ask()
            result = objective(trial)
            value, metrics = result if isinstance(result, tuple) else (result, None)
            self.tell(trial, value, metrics)
        return self.trials

    def _open_log(self, path: Path, *, resume: bool) -> None:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            append_line(path, self.settings)
            return
        if not resume:
            msg = f"{path} already exists, pass resume=True to continue that run"
            raise FileExistsError(msg)
        logged, trials = read_log(path)
        settings = self.settings
        changed = sorted(key for key in settings.keys() | logged.keys() if settings.get(key) != logged.get(key))
        if changed:
            msg = f"cannot resume {path}, these settings differ from the log: {', '.join(changed)}"
            raise ValueError(msg)
        drop_unfinished_line(path)
        self.trials = trials
        logger.info("resumed %s with %d trials", path, len(trials))

    def _score(self, trial: Trial) -> float:
        """Return the value of a successful trial, oriented such that larger is better."""
        value = math.nan if trial.value is None else trial.value
        return -value if self.minimize else value

    def _sobol_position(self, index: int) -> list[float]:
        engine = SobolEngine(len(self.parameters), scramble=True, seed=self.seed)
        return engine.fast_forward(index).draw(1, dtype=torch.double)[0].tolist()

    def _observations(self, trials: list[Trial]) -> Observations:
        x = [[p.to_unit(trial.parameters[p.name]) for p in self.parameters] for trial in trials]
        y = torch.tensor([[self._score(trial)] for trial in trials], dtype=torch.double)
        std = y.std()
        y = (y - y.mean()) / (std if std > 0 else 1.0)
        return Observations(torch.tensor(x, dtype=torch.double), y, trials)

    def _best_position(self, index: int, trials: list[Trial]) -> list[float]:
        """Fit the surrogate and maximize the acquisition function over the unit cube."""
        observations = self._observations(trials)
        with torch.random.fork_rng(devices=[]):
            # Unlike torch.manual_seed, this leaves the generators of other devices alone.
            torch.default_generator.manual_seed(self.seed + index)
            model = self.surrogate(observations.x, observations.y)
            if not isinstance(model, Model):
                model = ProblyModel(model, uncertainty=self.uncertainty)
            unit_cube = torch.tensor([[0.0], [1.0]], dtype=torch.double).expand(2, len(self.parameters))
            candidate, _ = optimize_acqf(
                self.acquisition(model, observations),
                bounds=unit_cube,
                q=1,
                num_restarts=self.num_restarts,
                raw_samples=self.raw_samples,
            )
        return candidate[0].tolist()

    def _report(self, trial: Trial) -> None:
        parameters = " ".join(f"{name}={value:.4g}" for name, value in trial.parameters.items())
        if trial.value is None:
            logger.warning("trial %d (%s) %s failed", trial.index, trial.source, parameters)
            return
        best = self.best_trial
        logger.info(
            "trial %d (%s) %s -> %.4g, best %.4g (%.1fs)",
            trial.index,
            trial.source,
            parameters,
            trial.value,
            trial.value if best is None else best.value,
            trial.seconds,
        )


def _finite_or_none(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return value if isinstance(value, int | float) else float(value)  # e.g. a scalar tensor


def _describe(factory: object) -> str:
    """Describe a factory without memory addresses, so the text is the same in every process."""
    return re.sub(r" at 0x[0-9a-fA-F]+", "", repr(factory))
