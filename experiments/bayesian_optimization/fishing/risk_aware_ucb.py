"""==============================
Risk-Aware UCB on a Fishing Lake
================================

:class:`~probly.bayesian_optimization.acquisition.RiskAwareUCB` scores a spot with
``mean + beta * EU std - lam * AU std``: the epistemic uncertainty (EU, "we don't know yet") earns an
exploration bonus, the aleatoric uncertainty (AU, the luck of a single haul) costs ``lam``.

This experiment isolates the effect of that penalty. Every surrogate runs Bayesian optimization with
different values of ``lam`` and everything else fixed. ``lam = 0`` is plain epistemic UCB and serves as
the baseline. The lake makes the penalty matter: its best spot is calm, a worse spot is very noisy.

``probly_botorch.py`` next to this script compares the uncertainties a BoTorch acquisition function
can see; this script looks only at the risk-aware acquisition function.

The default run takes about 3 minutes on 4 cores. Run it from the repository root with
``uv run python experiments/bayesian_optimization/fishing/risk_aware_ucb.py``.
Use ``--days`` and ``--seeds`` for a shorter or longer run and ``--output`` to save the figures.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import multiprocessing
from pathlib import Path
from typing import NamedTuple

from botorch.optim import optimize_acqf
from matplotlib.patches import Circle
import matplotlib.pyplot as plt
import torch

from probly.bayesian_optimization import SurrogateFactory
from probly.bayesian_optimization.acquisition import RiskAwareUCB
from probly.bayesian_optimization.botorch import ProblyModel
from probly.bayesian_optimization.torch import TorchDropoutSurrogate, TorchEnsembleSurrogate, TorchSNGPSurrogate

import fishing_lake as lake  # lives next to this script

METHODS: dict[str, SurrogateFactory] = {
    "ensemble": TorchEnsembleSurrogate(num_members=5),
    "dropout": TorchDropoutSurrogate(p=0.1),
    "sngp": TorchSNGPSurrogate(num_random_features=256),
}

BETA = 2.0  # same EU bonus as BoTorch's UpperConfidenceBound(beta=4), which takes the square root of its beta
LAMS = (0.0, 1.0, 2.0)  # 0 ignores AU, larger values avoid noisy spots more strongly
NUM_START_HAULS = 40
VISIT_RADIUS = 0.15


class Run(NamedTuple):
    """Result of one optimization run."""

    spots: torch.Tensor
    """All spots, start hauls first, shape ``(NUM_START_HAULS + days, 2)``."""
    hauls: torch.Tensor
    """The observed catch at every spot, shape ``(NUM_START_HAULS + days, 1)``."""
    regrets: list[float]
    """Distance of the best visited spot's true density to the best of the lake, one value per day."""

    def visits(self, center: torch.Tensor) -> int:
        """Count the days spent within ``VISIT_RADIUS`` of ``center``."""
        chosen = self.spots[NUM_START_HAULS:]
        return int(((chosen - center.to(chosen)).norm(dim=-1) < VISIT_RADIUS).sum())


def start_hauls(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw start spots far from the best spot (the basin) and one haul at each of them."""
    generator = torch.Generator().manual_seed(seed)
    spots = torch.rand(400, 2, generator=generator)
    spots = spots[(spots - lake.BASIN).norm(dim=-1) > 0.25][:NUM_START_HAULS]
    return spots, lake.catch(spots, generator)


def run_bo(method: str, lam: float, seed: int, days: int) -> Run:
    """Run Bayesian optimization with ``RiskAwareUCB`` and refit the surrogate every day.

    The start hauls depend only on ``seed``, so all methods and all ``lam`` start from the same data.
    """
    torch.set_num_threads(1)  # the runs are parallel, the networks are tiny
    spots, hauls = start_hauls(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 1)
    regrets = []
    for _ in range(days):
        model = ProblyModel(METHODS[method](spots, hauls))
        acquisition = RiskAwareUCB(model, beta=BETA, lam=lam)
        spot, _ = optimize_acqf(acquisition, bounds=lake.BOUNDS.to(spots), q=1, num_restarts=5, raw_samples=128)
        spot = spot.detach()
        spots = torch.cat([spots, spot])
        hauls = torch.cat([hauls, lake.catch(spot, generator)])
        regrets.append(lake.BEST - lake.density(spots).max().item())
    return Run(spots, hauls, regrets)


def print_summary(runs: dict[tuple[str, float, int], Run], seeds: int, days: int) -> None:
    """Print final regret and visits per method and ``lam``, averaged over the seeds."""
    print(f"RiskAwareUCB, beta = {BETA}, {days} days, mean over {seeds} seed(s)")
    print(f"{'method':10} {'lam':>4} {'final regret':>13} {'days at basin':>14} {'days at mouth':>14}")
    for method, lam in product(METHODS, LAMS):
        group = [runs[method, lam, seed] for seed in range(seeds)]
        regret = sum(run.regrets[-1] for run in group) / seeds
        basin = sum(run.visits(lake.BASIN) for run in group) / seeds
        mouth = sum(run.visits(lake.MOUTH) for run in group) / seeds
        print(f"{method:10} {lam:4.1f} {regret:13.3f} {basin:14.1f} {mouth:14.1f}")


def plot_regret(runs: dict[tuple[str, float, int], Run], seeds: int, days: int) -> plt.Figure:
    """Plot the regret per day, one panel per method: thin lines are seeds, thick lines their mean."""
    fig, axes = plt.subplots(1, len(METHODS), figsize=(5 * len(METHODS), 4), sharey=True)
    day = range(1, days + 1)
    for ax, method in zip(axes, METHODS, strict=True):
        for color, lam in zip(["tab:gray", "tab:blue", "tab:orange"], LAMS, strict=True):
            regrets = torch.tensor([runs[method, lam, seed].regrets for seed in range(seeds)])
            ax.plot(day, regrets.T, color=color, lw=0.8, alpha=0.35)
            ax.plot(day, regrets.mean(dim=0), color=color, lw=2.2, label=f"lam = {lam:g}")
        ax.set(title=method, xlabel="day")
    axes[0].set_ylabel("regret (0 = best spot found)")
    axes[0].legend()
    fig.tight_layout()
    return fig


def plot_maps(runs: dict[tuple[str, float, int], Run], lam: float) -> plt.Figure:
    """Map what each surrogate believes after the last day of seed 0 and how ``RiskAwareUCB`` scores it."""
    n = 60
    axis = torch.linspace(0, 1, n)
    points = torch.cartesian_prod(axis, axis)
    fig, axes = plt.subplots(len(METHODS), 4, figsize=(20, 4.6 * len(METHODS)))
    for row, (method, make) in zip(axes, METHODS.items(), strict=True):
        run = runs[method, lam, 0]
        torch.manual_seed(0)
        model = ProblyModel(make(run.spots, run.hauls))
        with torch.no_grad():
            mean, eu, au = model.predict_decomposed(points)
            score = RiskAwareUCB(model, beta=BETA, lam=lam)(points.unsqueeze(1))
        panels = [
            ("expected catch", mean, "Blues"),
            ("AU std", au.sqrt(), "Oranges"),
            ("EU std", eu.sqrt(), "Purples"),
            (f"RiskAwareUCB (lam = {lam:g})", score, "viridis"),
        ]
        for ax, (title, values, colors) in zip(row, panels, strict=True):
            img = ax.imshow(values.reshape(n, n).T, origin="lower", extent=(0, 1, 0, 1), cmap=colors)
            fig.colorbar(img, ax=ax)
            for center, color in [(lake.MOUTH, "red"), (lake.BASIN, "green")]:
                ax.add_patch(Circle(center.tolist(), VISIT_RADIUS, fill=False, ls="--", lw=1.5, color=color))
            ax.scatter(*run.spots[:NUM_START_HAULS].T, s=12, color="white", edgecolor="black", label="start hauls")
            ax.scatter(*run.spots[NUM_START_HAULS:].T, s=30, color="black", marker="x", label="chosen by BO")
            ax.set(title=f"{method}: {title}", xlabel="east", ylabel="north")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Red: noisy river mouth. Green: calm basin with the best spot.")
    fig.tight_layout()
    return fig


def main() -> None:
    """Run all settings in parallel, print the summary and show or save the figures."""
    parser = argparse.ArgumentParser(description="Compare AU penalties of RiskAwareUCB on the fishing lake.")
    parser.add_argument("--days", type=int, default=15, help="optimization steps per run")
    parser.add_argument("--seeds", type=int, default=3, help="number of seeds per setting")
    parser.add_argument("--output", type=Path, help="directory for the figures; they are shown if omitted")
    args = parser.parse_args()
    if args.days < 1 or args.seeds < 1:
        parser.error("--days and --seeds must be at least 1")

    settings = list(product(METHODS, LAMS, range(args.seeds)))
    with ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {setting: pool.submit(run_bo, *setting, args.days) for setting in settings}
        runs = {setting: future.result() for setting, future in futures.items()}

    print_summary(runs, args.seeds, args.days)
    figures = {
        "risk_aware_ucb_regret.png": plot_regret(runs, args.seeds, args.days),
        "risk_aware_ucb_maps.png": plot_maps(runs, lam=1.0),
    }
    if args.output is None:
        plt.show()
        return
    args.output.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        figure.savefig(args.output / name, dpi=150)


if __name__ == "__main__":
    main()
