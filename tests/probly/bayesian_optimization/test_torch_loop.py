"""Tests for the Bayesian optimization loop."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")
import torch

pytest.importorskip("botorch")

from botorch.models.model import Model

from probly.bayesian_optimization import Range, SurrogateFactory, Trial, read_log
from probly.bayesian_optimization.acquisition import RiskAwareUCB
from probly.bayesian_optimization.botorch import ProblyModel
from probly.bayesian_optimization.torch import TorchDropoutSurrogate, TorchEnsembleSurrogate, TorchSNGPSurrogate
from probly.bayesian_optimization.torch_loop import BayesianOptimizer, Observations, gp_surrogate

SPACE = [Range("lr", 1e-4, 1.0, log=True), Range("width", 1, 9, integer=True)]


def bowl(trial: Trial) -> float:
    """Return a bowl with its minimum 0 at lr = 1e-2, width = 5."""
    return (math.log10(trial.parameters["lr"]) + 2) ** 2 + ((trial.parameters["width"] - 5) / 4) ** 2


def make(**kwargs: Any) -> BayesianOptimizer:  # noqa: ANN401
    settings = {"surrogate": gp_surrogate, "num_initial": 4, "num_restarts": 2, "raw_samples": 32} | kwargs
    return BayesianOptimizer(SPACE, **settings)


def results(trials: list[Trial]) -> list[tuple]:
    return [(trial.index, trial.parameters, trial.source, trial.value) for trial in trials]


def test_run_finds_the_minimum() -> None:
    optimizer = make()
    trials = optimizer.run(bowl, 14)
    assert [trial.source for trial in trials] == ["sobol"] * 4 + ["bo"] * 10
    assert optimizer.best_trial is not None
    assert optimizer.best_trial.value == min(trial.value for trial in trials if trial.value is not None)
    assert optimizer.best_trial.value < 0.05


def test_maximize_mirrors_minimize() -> None:
    minimized = make().run(bowl, 7)
    maximized = make(minimize=False).run(lambda trial: -bowl(trial), 7)
    assert [t.parameters for t in minimized] == [t.parameters for t in maximized]


@pytest.mark.parametrize(
    "surrogate",
    [
        TorchEnsembleSurrogate(num_members=2, hidden=8, steps=10, warmup_steps=5),
        TorchDropoutSurrogate(hidden=8, steps=10, warmup_steps=5),
        TorchSNGPSurrogate(hidden=8, steps=10, warmup_steps=5, num_random_features=16),
    ],
)
def test_probly_surrogates_with_decomposed_acquisition(surrogate: SurrogateFactory) -> None:
    trials = make(surrogate=surrogate, acquisition=lambda model, _: RiskAwareUCB(model)).run(bowl, 6)
    assert trials[-1].source == "bo"


def test_acquisition_gets_model_and_observations() -> None:
    seen = []

    def acquisition(model: Model, observations: Observations) -> RiskAwareUCB:
        seen.append((model, observations))
        return RiskAwareUCB(model)

    surrogate = TorchEnsembleSurrogate(num_members=2, hidden=8, steps=10, warmup_steps=5)
    optimizer = make(surrogate=surrogate, acquisition=acquisition, uncertainty="total")
    optimizer.run(lambda trial: (math.nan if trial.index == 1 else bowl(trial), {"twice": 2 * bowl(trial)}), 5)
    model, observations = seen[0]
    assert isinstance(model, ProblyModel)
    assert model.uncertainty == "total"
    assert [trial.index for trial in observations.trials] == [0, 2, 3]
    assert observations.trials[0].metrics == {"twice": 2 * bowl(observations.trials[0])}
    assert observations.x.min() >= 0
    assert observations.x.max() <= 1
    assert observations.y.std() == pytest.approx(1)
    best = min(observations.trials, key=bowl)
    assert observations.trials[int(observations.y.argmax())] is best


def test_resumed_run_equals_uninterrupted_run(tmp_path: Path) -> None:
    uninterrupted = make().run(bowl, 8)
    path = tmp_path / "logs" / "run.jsonl"
    make(log_path=path, resume=True).run(bowl, 6)
    with path.open("a") as file:
        file.write('{"index": 6, "par')
    torch.manual_seed(123)
    resumed = make(log_path=path, resume=True)
    assert len(resumed.trials) == 6
    resumed.run(bowl, 8)
    assert results(resumed.trials) == results(uninterrupted)
    settings, logged = read_log(path)
    assert settings == resumed.settings
    assert logged == resumed.trials


def test_existing_log_is_not_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    make(log_path=path).run(bowl, 2)
    before = path.read_text()
    with pytest.raises(FileExistsError, match="resume=True"):
        make(log_path=path)
    with pytest.raises(ValueError, match="differ from the log: minimize, seed"):
        make(log_path=path, resume=True, seed=1, minimize=False)
    assert path.read_text() == before


def test_failed_trials_are_logged_but_not_modeled(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    optimizer = make(log_path=tmp_path / "run.jsonl")
    with caplog.at_level(logging.INFO):
        optimizer.run(lambda _: (math.nan, {"loss": math.inf}), 5)
    assert optimizer.best_trial is None
    assert [trial.source for trial in optimizer.trials] == ["sobol"] * 5
    assert optimizer.trials[0].metrics == {"loss": None}
    assert read_log(tmp_path / "run.jsonl")[1] == optimizer.trials
    assert "trial 4 (sobol)" in caplog.text


def test_tensor_results_are_logged_as_numbers(tmp_path: Path) -> None:
    optimizer = make(log_path=tmp_path / "run.jsonl")
    trial = optimizer.tell(optimizer.ask(), torch.tensor(0.5), {"seed": 3, "loss": torch.tensor(0.25)})
    assert trial.value == 0.5
    assert trial.metrics == {"seed": 3, "loss": 0.25}
    assert isinstance(trial.metrics["seed"], int)
    assert read_log(tmp_path / "run.jsonl")[1] == [trial]


def test_exception_leaves_the_trial_open() -> None:
    optimizer = make()
    asked = []

    def broken(trial: Trial) -> float:
        asked.append(trial)
        msg = "out of memory"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="out of memory"):
        optimizer.run(broken, 3)
    assert optimizer.trials == []
    assert optimizer.ask() == asked[0]


def test_tell_rejects_other_trials() -> None:
    optimizer = make()
    trial = optimizer.ask()
    optimizer.tell(trial, 1.0)
    with pytest.raises(ValueError, match="not the open trial"):
        optimizer.tell(trial, 1.0)


def test_proposals_keep_the_global_random_state() -> None:
    optimizer = make()
    state = torch.get_rng_state()
    optimizer.run(bowl, 5)
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({"num_initial": 1}, "num_initial"), ({"uncertainty": "variance"}, "uncertainty must be one of")],
)
def test_invalid_settings_raise(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make(**kwargs)


def test_parameter_names_must_be_unique() -> None:
    with pytest.raises(ValueError, match="unique names"):
        BayesianOptimizer([SPACE[0], SPACE[0]], gp_surrogate)
