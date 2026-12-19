"""Backend-agnostic tests for probly.bayesian_optimization."""

from __future__ import annotations

import pytest

from probly.bayesian_optimization import UNCERTAINTIES, schedule_for


def test_schedule_for_single_name_repeats() -> None:
    assert schedule_for("total", 3) == ["total", "total", "total"]


def test_schedule_for_list_is_kept() -> None:
    schedule = ["epistemic", "epistemic", "total"]
    assert schedule_for(schedule, 3) == schedule


def test_schedule_for_wrong_length_raises() -> None:
    with pytest.raises(ValueError, match="one uncertainty per step"):
        schedule_for(["epistemic"], 2)


def test_schedule_for_unknown_name_raises() -> None:
    with pytest.raises(ValueError, match="uncertainty must be one of"):
        schedule_for("variance", 1)


def test_uncertainties_names() -> None:
    assert UNCERTAINTIES == ("aleatoric", "epistemic", "total")
