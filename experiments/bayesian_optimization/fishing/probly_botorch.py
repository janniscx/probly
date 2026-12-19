"""=====================================================
probly Models as BoTorch Surrogates on a Fishing Lake
=====================================================

Bayesian optimization needs a surrogate that predicts the black box with uncertainty.
:class:`~probly.bayesian_optimization.botorch.ProblyModel` turns any trained probly model
with a Gaussian output into a BoTorch model, so ensembles, dropout and SNGP can all drive the
same acquisition function.

The bridge does not build or train a model itself. A probly model is built and trained outside
and handed in. A switch selects whether the acquisition function sees the aleatoric (AU),
the epistemic (EU) or the total uncertainty (TU). This experiment compares all switch positions
on a lake whose best spot is calm, while a worse spot is very noisy.

The full comparison retrains every surrogate on every day and takes about 20 minutes.
Run it from the repository root with
``uv run python experiments/bayesian_optimization/fishing/probly_botorch.py``.
"""

from __future__ import annotations

from collections.abc import Callable

from botorch.acquisition import UpperConfidenceBound
from botorch.optim import optimize_acqf
from matplotlib.patches import Circle
import matplotlib.pyplot as plt
import torch
from torch import nn

from probly.bayesian_optimization import UNCERTAINTIES, estimate_noise_variance, schedule_for, uncertainties
from probly.bayesian_optimization.botorch import ProblyModel
from probly.method.dropout import dropout
from probly.method.ensemble import ensemble
from probly.method.sngp import reset_precision_matrix, set_noise_variance, sngp_regression
from probly.predictor import GaussianDistributionPredictor

import fishing_lake as lake  # lives next to this script

# %%
# The lake
# --------
#
# A spot is ``(x1, x2)`` in ``[0, 1] x [0, 1]``. The lake from ``fishing_lake.py`` is the black box:
# a calm deep basin holds the most fish, a shallow river mouth holds fewer, but catches there
# scatter strongly. The true fish density is known, so every BO run can be scored by its regret.

lake.plot()

# %%
# Networks
# --------
#
# ``GaussianNet`` predicts a mean and a variance with two heads (used by ensemble and dropout).
# SNGP replaces the last ``nn.Linear`` of a network with a GP layer, so it needs a network with a
# single last layer. ``SNGPNet`` has one head with two outputs: the mean and the raw variance.
# ``SNGPSplitNet`` has two heads: a plain noise head (AU) and a GP head for the mean (EU).


class GaussianNet(nn.Module):
    """Network with a mean head and a variance head."""

    def __init__(self, d: int) -> None:
        """Build the network for ``d`` input dimensions."""
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.mean_head = nn.Linear(64, 1)
        self.var_head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return mean and variance."""
        h = self.body(x)
        mean = self.mean_head(h)
        variance = nn.functional.softplus(self.var_head(h)) + 1e-6
        return mean, variance


GaussianDistributionPredictor.register(GaussianNet)


class SNGPNet(nn.Module):
    """Network with one head that outputs the mean and the raw variance."""

    def __init__(self, d: int) -> None:
        """Build the network for ``d`` input dimensions."""
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.head = nn.Linear(64, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return mean and raw variance stacked in the last dimension."""
        return self.head(self.body(x))


class SNGPSplitNet(nn.Module):
    """Network with a plain noise head and a mean head that SNGP turns into the GP layer."""

    def __init__(self, d: int) -> None:
        """Build the network for ``d`` input dimensions."""
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.noise_head = nn.Linear(64, 1)  # AU: plain linear layer
        self.mean_head = nn.Linear(64, 1)  # registered last, so sngp turns it into the GP layer

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return mean and raw noise, plus the GP variance after the SNGP transformation."""
        h = self.body(x)
        noise = self.noise_head(h)
        gp = self.mean_head(h)
        if isinstance(gp, tuple):  # after sngp: (mean, GP variance)
            mean, var = gp
            return torch.cat([mean, noise], dim=-1), torch.cat([var, torch.full_like(var, 1e-12)], dim=-1)
        return torch.cat([gp, noise], dim=-1)


# %%
# Training
# --------
#
# First only the mean is fitted (MSE), then mean and variance together (Gaussian negative
# log-likelihood). For SNGP the precision matrix is reset every step, because every step sees all data.


def gaussian_loss(step: int, mean: torch.Tensor, variance: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """MSE warm-up for 150 steps, then the Gaussian negative log-likelihood."""
    if step < 150:
        return nn.functional.mse_loss(mean, Y)
    return nn.functional.gaussian_nll_loss(mean, Y, variance)


def train_fisherman(net: nn.Module, X: torch.Tensor, Y: torch.Tensor, steps: int = 600) -> None:
    """Train a network that returns ``(mean, variance)``."""
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    net.train()
    for step in range(steps):
        opt.zero_grad()
        mean, variance = net(X)
        gaussian_loss(step, mean, variance, Y).backward()
        opt.step()


def train_sngp(net: nn.Module, X: torch.Tensor, Y: torch.Tensor, steps: int = 600) -> None:
    """Train an SNGP regression network."""
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    net.train()
    for step in range(steps):
        reset_precision_matrix(net)
        opt.zero_grad()
        outputs, _ = net(X)
        mean = outputs[:, :1]
        variance = nn.functional.softplus(outputs[:, 1:]) + 1e-6
        gaussian_loss(step, mean, variance, Y).backward()
        opt.step()
    net.eval()


# %%
# Methods
# -------
#
# Each function builds a probly model and trains it. ``sngp_split`` uses a plain noise head,
# ``sngp_noise`` weights the GP layer with the estimated noise.


def make_ensemble(X: torch.Tensor, Y: torch.Tensor) -> nn.Module:
    """Deep ensemble of five Gaussian networks."""
    members = ensemble(GaussianNet(X.shape[-1]), num_members=5, reset_params=True)
    for net in members:
        train_fisherman(net, X, Y)
    return members


def make_dropout(X: torch.Tensor, Y: torch.Tensor) -> nn.Module:
    """MC dropout Gaussian network."""
    net = dropout(GaussianNet(X.shape[-1]), p=0.1)
    train_fisherman(net, X, Y)
    return net


def make_sngp(X: torch.Tensor, Y: torch.Tensor) -> nn.Module:
    """SNGP regression with one head."""
    net = sngp_regression(SNGPNet(X.shape[-1]), num_random_features=256)
    train_sngp(net, X, Y)
    return net


def make_sngp_split(X: torch.Tensor, Y: torch.Tensor) -> nn.Module:
    """SNGP regression with a plain noise head."""
    net = sngp_regression(SNGPSplitNet(X.shape[-1]), num_random_features=256)
    nn.utils.parametrize.remove_parametrizations(net.noise_head, "weight")
    train_sngp(net, X, Y)
    return net


def make_sngp_noise(X: torch.Tensor, Y: torch.Tensor) -> nn.Module:
    """SNGP regression whose GP layer is weighted with the estimated noise."""
    net = sngp_regression(SNGPNet(X.shape[-1]), num_random_features=256)
    train_sngp(net, X, Y)
    with torch.no_grad():
        noise = estimate_noise_variance(net, X)
    set_noise_variance(net, noise, X)
    return net


METHODS = {
    "ensemble": make_ensemble,
    "dropout": make_dropout,
    "sngp": make_sngp,
    "sngp_split": make_sngp_split,
    "sngp_noise": make_sngp_noise,
}

# %%
# Start hauls and a first check
# -----------------------------
#
# The 40 start hauls are far from the best spot (the basin). For every method we check AU and EU
# at the noisy river mouth, in calm water, and at the never visited best spot.

torch.manual_seed(0)
generator = torch.Generator().manual_seed(0)
spots = torch.rand(400, 2)
far_from_basin = (spots - lake.BASIN).norm(dim=-1) > 0.25
trips = spots[far_from_basin][:40]
hauls = lake.catch(trips, generator)
check = torch.tensor([[0.20, 0.25], [0.60, 0.25], [0.72, 0.68]])

models = {}
for name, make in METHODS.items():
    torch.manual_seed(1)
    model = ProblyModel(make(trips, hauls))
    models[name] = model
    with torch.no_grad():
        _, au, eu = uncertainties(model.predictor, check)
    print(f"== {name} ==")
    for spot, a, e in zip(["mouth", "calm", "best spot"], au, eu, strict=True):
        print(f"   {spot:10} AU = {a:7.4f}   EU = {e:7.4f}")
    print("   EU higher at the best spot than at the mouth:", bool(eu[2] > eu[0]))

# %%
# BO loop
# -------
#
# Same lake, same start hauls, same UCB for every method, 15 days. Every method runs with every
# position of the switch, plus one schedule that switches from EU to TU after 10 days.
# Regret is how far the best visited spot is from the best spot of the lake (0 means found).


def run_bo(
    make: Callable[[torch.Tensor, torch.Tensor], nn.Module],
    X: torch.Tensor,
    Y: torch.Tensor,
    uncertainty: str | list[str] = "epistemic",
    days: int = 15,
) -> tuple[torch.Tensor, list[float]]:
    """Run UCB-based Bayesian optimization and return all visited spots and the regret per day."""
    generator = torch.Generator().manual_seed(1)
    regrets = []
    for mode in schedule_for(uncertainty, days):
        m = ProblyModel(make(X, Y), uncertainty=mode)
        acq = UpperConfidenceBound(m, beta=4.0)
        next_spot, _ = optimize_acqf(acq, bounds=lake.BOUNDS.to(X), q=1, num_restarts=5, raw_samples=128)
        next_spot = next_spot.detach()
        X = torch.cat([X, next_spot])
        Y = torch.cat([Y, lake.catch(next_spot, generator)])
        regrets.append(lake.BEST - lake.density(X).max().item())
    return X, regrets


switch_positions: dict[str, str | list[str]] = {mode: mode for mode in UNCERTAINTIES}
switch_positions["epistemic->total"] = ["epistemic"] * 10 + ["total"] * 5
print("BO loop (15 days, UCB):")
for name, make in METHODS.items():
    for label, uncertainty in switch_positions.items():
        torch.manual_seed(1)
        X_run, regrets = run_bo(make, trips, hauls, uncertainty=uncertainty)
        new = X_run[40:]
        at_best = int(((new - lake.BASIN.to(new)).norm(dim=-1) < 0.15).sum())
        at_mouth = int(((new - lake.MOUTH.to(new)).norm(dim=-1) < 0.15).sum())
        print(f"   {name:10} {label:17} final regret {regrets[-1]:.3f}   visits: best spot {at_best}, mouth {at_mouth}")

# %%
# Uncertainty maps
# ----------------
#
# One row per method. Red: noisy river mouth. Green: best spot, never visited. Orange: start hauls.

n = 60
x1, x2 = torch.meshgrid(torch.linspace(0, 1, n), torch.linspace(0, 1, n), indexing="xy")
map_points = torch.stack([x1.flatten(), x2.flatten()], dim=-1)
fig, axes = plt.subplots(len(models), 4, figsize=(20, 4.6 * len(models)))
for row, (name, model) in enumerate(models.items()):
    with torch.no_grad():
        mean, au, eu = uncertainties(model.predictor, map_points)
    panels = [
        ("Truth (hidden)", lake.density(map_points).squeeze(-1)),
        ("Expected fish", mean),
        ("Luck (AU)", au),
        ("Don't know (EU)", eu),
    ]
    for col, (title, values) in enumerate(panels):
        ax = axes[row, col]
        img = ax.imshow(values.reshape(n, n), origin="lower", extent=(0, 1, 0, 1), cmap="Blues")
        fig.colorbar(img, ax=ax)
        ax.add_patch(Circle(lake.MOUTH.tolist(), 0.18, fill=False, ls="--", lw=1.5, color="red"))
        ax.add_patch(Circle(lake.BASIN.tolist(), 0.15, fill=False, ls="--", lw=1.5, color="green"))
        ax.scatter(trips[:, 0], trips[:, 1], s=15, color="orange", edgecolor="black")
        ax.set(title=f"{name}: {title}", xlabel="x1", ylabel="x2")
fig.suptitle("One row per probly method.  Red: noisy river mouth.  Green: best spot, never visited.  Orange: start hauls.")
plt.tight_layout()
plt.show()
