"""A lake on [0, 1]² full of fish, the black box of the fishing use case. Run: uv run python fishing_lake.py

The true fish density is known, so every BO run can be scored by its regret.
A calm deep basin holds the most fish, a shallow river mouth holds fewer but catches there scatter strongly.
"""

from __future__ import annotations

import torch

BASIN, MOUTH = torch.tensor([0.72, 0.68]), torch.tensor([0.2, 0.25])
BOUNDS = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.float64)


def bump(X: torch.Tensor, center: torch.Tensor, width: float) -> torch.Tensor:
    """A Gaussian bump of height 1 around center, X has shape ... x 2."""
    return torch.exp(-((X - center.to(X)) ** 2).sum(-1, keepdim=True) / (2 * width**2))


def density(X: torch.Tensor) -> torch.Tensor:
    """True mean catch per haul at each point of X, highest with 1.0 at the basin."""
    return 0.1 + 0.9 * bump(X, BASIN, 0.15) + 0.6 * bump(X, MOUTH, 0.15)


def noise_std(X: torch.Tensor) -> torch.Tensor:
    """Standard deviation of one haul, small in the calm basin, large where the river mixes the water."""
    return 0.03 + 0.4 * bump(X, MOUTH, 0.18)


def catch(X: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """One haul at each point of X, in real life the expensive step."""
    return density(X) + noise_std(X) * torch.randn(X.shape[:-1] + (1,), generator=generator, dtype=X.dtype)


def grid(n: int = 101) -> torch.Tensor:
    """All points of an n x n grid over the lake, shape n² x 2."""
    axis = torch.linspace(0, 1, n, dtype=torch.float64)
    return torch.cartesian_prod(axis, axis)


BEST = density(grid()).max().item()

if __name__ == "__main__":
    generator = torch.Generator().manual_seed(0)
    for name, point in [("basin", BASIN), ("mouth", MOUTH)]:
        X = point.double().expand(1000, 2)
        hauls = catch(X, generator)
        print(
            f"{name}: mean {hauls.mean().item():.2f}, std {hauls.std().item():.2f}, best haul {hauls.max().item():.2f}"
        )
    print(f"best true density {BEST:.3f}")

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    points = grid()
    panels = [(density, "Blues", "Mean catch per haul"), (noise_std, "Oranges", "Noise σ of one haul")]
    for axis, (values, colors, title) in zip(axes, panels):
        shown = axis.imshow(
            values(points).reshape(101, 101).T, origin="lower", extent=(0, 1, 0, 1), cmap=colors, vmin=0
        )
        figure.colorbar(shown, ax=axis)
        axis.set(title=title, xlabel="east", ylabel="north")
        for point, label in [(BASIN, "basin\ncatch 1.0, calm"), (MOUTH, "river mouth\ncatch 0.7, noisy")]:
            axis.plot(*point, "o", color="black")
            bbox = dict(boxstyle="round", fc="white", ec="none", alpha=0.8)
            axis.annotate(label, point.tolist(), xytext=(8, 8), textcoords="offset points", fontsize=9, bbox=bbox)
    figure.tight_layout()
    figure.savefig("fishing_lake.png", dpi=150)
