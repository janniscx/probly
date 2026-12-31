"""Backend-agnostic tests for the search space and the trial log."""

from __future__ import annotations

from pathlib import Path

import pytest

from probly.bayesian_optimization import Range, Trial, read_log
from probly.bayesian_optimization._trials import append_line, append_trial, drop_unfinished_line


def test_linear_range_maps_both_ways() -> None:
    parameter = Range("x", -1, 3)
    assert [parameter.from_unit(u) for u in (0, 0.5, 1)] == [-1, 1, 3]
    assert parameter.to_unit(2) == 0.75


def test_log_range_maps_both_ways() -> None:
    parameter = Range("lr", 1e-4, 1e-2, log=True)
    assert parameter.from_unit(0.5) == pytest.approx(1e-3)
    assert parameter.to_unit(1e-3) == pytest.approx(0.5)
    assert parameter.from_unit(1) <= 1e-2


def test_integer_range_rounds() -> None:
    value = Range("layers", 1, 4, integer=True).from_unit(0.5)
    assert isinstance(value, int)
    assert value == 2


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"low": 1, "high": 1}, "low < high"),
        ({"low": 0, "high": float("inf")}, "finite"),
        ({"low": 0, "high": 1, "log": True}, "positive"),
        ({"low": 0.5, "high": 2, "integer": True}, "whole"),
    ],
)
def test_invalid_range_raises(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Range("x", **kwargs)


def test_log_round_trip_and_unfinished_line(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    trials = [Trial(0, {"x": 0.1}, "sobol", 1.5, {"accuracy": 0.9, "auroc": None}, 2.0), Trial(1, {"x": 0.2}, "bo")]
    append_line(path, {"seed": 0})
    append_trial(path, trials[0])
    with path.open("a") as file:
        file.write('{"index": 1, "par')
    assert read_log(path) == ({"seed": 0}, trials[:1])
    drop_unfinished_line(path)
    append_trial(path, trials[1])
    assert read_log(path) == ({"seed": 0}, trials)


def test_read_log_without_settings_raises(tmp_path: Path) -> None:
    path = tmp_path / "empty.jsonl"
    path.touch()
    with pytest.raises(ValueError, match="not an optimization log"):
        read_log(path)
