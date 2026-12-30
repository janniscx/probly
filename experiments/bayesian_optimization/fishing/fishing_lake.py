"""A lake on [0, 1] x [0, 1] full of fish, the black box of the fishing experiment.

The true fish density is known, so every BO run can be scored by its regret.
A calm deep basin holds the most fish, a shallow river mouth holds fewer but catches there scatter strongly.
Run ``uv run python experiments/bayesian_optimization/fishing/fishing_lake.py`` to see the lake.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import torch

BASIN, MOUTH = torch.tensor([0.72, 0.68]), torch.tensor([0.2, 0.25])
BOUNDS = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.float64)


def bump(x: torch.Tensor, center: torch.Tensor, width: float) -> torch.Tensor:
    """A Gaussian bump of height 1 around ``center``, ``x`` has shape ``(..., 2)``."""
    return torch.exp(-((x - center.to(x)) ** 2).sum(-1, keepdim=True) / (2 * width**2))


def density(x: torch.Tensor) -> torch.Tensor:
    """True mean catch per haul, highest with 1.0 at the basin."""
    return 0.1 + 0.9 * bump(x, BASIN, 0.15) + 0.6 * bump(x, MOUTH, 0.15)


def noise_std(x: torch.Tensor) -> torch.Tensor:
    """Standard deviation of one haul, small in the calm basin, large at the river mouth."""
    return 0.03 + 0.4 * bump(x, MOUTH, 0.18)


def catch(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """One haul at each point of ``x``, in real life the expensive step."""
    noise = torch.randn((*x.shape[:-1], 1), generator=generator, dtype=x.dtype)
    return density(x) + noise_std(x) * noise


def grid(n: int = 101) -> torch.Tensor:
    """All points of an ``n x n`` grid over the lake, shape ``(n * n, 2)``."""
    axis = torch.linspace(0, 1, n, dtype=torch.float64)
    return torch.cartesian_prod(axis, axis)


BEST = density(grid()).max().item()


def plot() -> None:
    """Show the true mean catch and the noise of one haul as two maps."""
    points = grid()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    panels = [(density, "Blues", "Mean catch per haul"), (noise_std, "Oranges", "Noise std of one haul")]
    for ax, (values, colors, title) in zip(axes, panels, strict=True):
        shown = ax.imshow(values(points).reshape(101, 101).T, origin="lower", extent=(0, 1, 0, 1), cmap=colors, vmin=0)
        fig.colorbar(shown, ax=ax)
        ax.set(title=title, xlabel="east", ylabel="north")
        for point, label in [(BASIN, "basin\ncatch 1.0, calm"), (MOUTH, "river mouth\ncatch 0.7, noisy")]:
            ax.plot(*point, "o", color="black")
            bbox = {"boxstyle": "round", "fc": "white", "ec": "none", "alpha": 0.8}
            ax.annotate(label, point.tolist(), xytext=(8, 8), textcoords="offset points", fontsize=9, bbox=bbox)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    generator = torch.Generator().manual_seed(0)
    for name, point in [("basin", BASIN), ("mouth", MOUTH)]:
        hauls = catch(point.double().expand(1000, 2), generator)
        print(f"{name}: mean {hauls.mean().item():.2f}, std {hauls.std().item():.2f}, best haul {hauls.max().item():.2f}")
    print(f"best true density {BEST:.3f}")
    plot()
