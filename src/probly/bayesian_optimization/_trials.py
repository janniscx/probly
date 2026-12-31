"""Search space, trials and the trial log of the Bayesian optimization loop."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Range:
    """A numeric search parameter between two inclusive bounds.

    Args:
        name: Name of the parameter, the key in :attr:`Trial.parameters`.
        low: Smallest allowed value.
        high: Largest allowed value.
        log: If ``True``, search on a logarithmic scale, e.g. for learning rates.
        integer: If ``True``, round to whole numbers.

    Raises:
        ValueError: If the bounds do not fit the settings.
    """

    name: str
    low: float
    high: float
    log: bool = False
    integer: bool = False

    def __post_init__(self) -> None:
        """Check the bounds."""
        if not (math.isfinite(self.low) and math.isfinite(self.high) and self.low < self.high):
            msg = f"{self.name}: need finite bounds with low < high, got [{self.low}, {self.high}]"
            raise ValueError(msg)
        if self.log and self.low <= 0:
            msg = f"{self.name}: a log scale needs positive bounds, got low = {self.low}"
            raise ValueError(msg)
        if self.integer and (self.low != int(self.low) or self.high != int(self.high)):
            msg = f"{self.name}: an integer parameter needs whole bounds, got [{self.low}, {self.high}]"
            raise ValueError(msg)

    def from_unit(self, u: float) -> float:
        """Map a position in ``[0, 1]`` to a parameter value."""
        if self.log:
            value = math.exp(math.log(self.low) + u * (math.log(self.high) - math.log(self.low)))
        else:
            value = self.low + u * (self.high - self.low)
        value = min(max(value, self.low), self.high)
        return round(value) if self.integer else value

    def to_unit(self, value: float) -> float:
        """Map a parameter value to its position in ``[0, 1]``."""
        if self.log:
            return (math.log(value) - math.log(self.low)) / (math.log(self.high) - math.log(self.low))
        return (value - self.low) / (self.high - self.low)


@dataclass(frozen=True)
class Trial:
    """One evaluation of the objective.

    Args:
        index: Position in the run, starting at 0.
        parameters: The parameter values to evaluate.
        source: ``"sobol"`` for the initial design, ``"bo"`` for a proposal of the acquisition function.
        value: The observed objective, ``None`` while the trial is open or if it failed.
        metrics: Further results that are logged with the trial.
        seconds: Time between the proposal and its result.
    """

    index: int
    parameters: dict[str, float]
    source: str
    value: float | None = None
    metrics: dict[str, float | None] = field(default_factory=dict)
    seconds: float | None = None


def append_line(path: Path, entry: dict[str, Any]) -> None:
    """Append one JSON line to a log."""
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, allow_nan=False) + "\n")


def append_trial(path: Path, trial: Trial) -> None:
    """Append a finished trial to a log."""
    append_line(path, asdict(trial))


def read_log(path: str | Path) -> tuple[dict[str, Any], list[Trial]]:
    """Read the log of an optimization run.

    A log is a JSON Lines file: the settings of the run in the first line, then one line per
    finished trial. An unfinished last line, left behind by an interrupted write, is ignored.

    Args:
        path: The log file.

    Returns:
        A tuple ``(settings, trials)``.

    Raises:
        ValueError: If the file has no complete first line.
    """
    lines = Path(path).read_text(encoding="utf-8").split("\n")[:-1]
    if not lines:
        msg = f"{path} is not an optimization log, it has no settings line"
        raise ValueError(msg)
    settings, *trials = map(json.loads, lines)
    return settings, [Trial(**trial) for trial in trials]


def drop_unfinished_line(path: Path) -> None:
    """Cut off an unfinished last line, so that the next entry starts on a new line."""
    content = path.read_bytes()
    complete = content.rfind(b"\n") + 1
    if complete < len(content):
        with path.open("r+b") as file:
            file.truncate(complete)
