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
on a lake whose best spot is calm, while a worse spot is very noisy. It also compares a UCB that
sees both uncertainties at once and penalizes, ignores or rewards the aleatoric part.

The full comparison retrains every surrogate on every day and takes about 20 minutes.
Run it from the repository root with
``uv run python experiments/bayesian_optimization/fishing/probly_botorch.py``.
"""

from __future__ import annotations

from botorch.acquisition import AcquisitionFunction, UpperConfidenceBound
from botorch.optim import optimize_acqf
from matplotlib.patches import Circle
import matplotlib.pyplot as plt
import torch

from probly.bayesian_optimization import UNCERTAINTIES, SurrogateFactory, schedule_for, uncertainties
from probly.bayesian_optimization.acquisition import DecomposedAcquisitionFunction, RiskAwareUCB
from probly.bayesian_optimization.botorch import ProblyModel
from probly.bayesian_optimization.torch import TorchDropoutSurrogate, TorchEnsembleSurrogate, TorchSNGPSurrogate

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
# Surrogates
# ----------
#
# Every method is a surrogate factory from :mod:`probly.bayesian_optimization.torch`: called with
# all hauls so far, it builds a fresh network, applies the probly method and trains it (first the
# mean with MSE, then mean and variance with the Gaussian negative log-likelihood).
# ``sngp_split`` takes the noise from a plain linear head, ``sngp_noise`` weights the GP layer
# with the estimated noise.

METHODS: dict[str, SurrogateFactory] = {
    "ensemble": TorchEnsembleSurrogate(num_members=5),
    "dropout": TorchDropoutSurrogate(p=0.1),
    "sngp": TorchSNGPSurrogate(num_random_features=256),
    "sngp_split": TorchSNGPSurrogate(num_random_features=256, split_noise=True),
    "sngp_noise": TorchSNGPSurrogate(num_random_features=256, estimate_noise=True),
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
# Decomposed UCB
# --------------
#
# Plain UCB only sees the variance that the switch selects. The decomposed UCB sees both parts:
# ``mean + beta * EU std - lam * AU std``. EU earns an exploration bonus, the weight ``lam`` decides
# what AU (the luck of a single haul) does: ``lam = 1`` penalizes it, ``lam = 0`` ignores it and
# ``lam = -1`` rewards it. ``beta = 2`` gives the same EU bonus as ``UpperConfidenceBound(beta=4)``,
# which takes the square root of its beta. For ``lam >= 0`` this is
# :class:`~probly.bayesian_optimization.acquisition.RiskAwareUCB`; it rejects a negative ``lam``, so
# the comparison uses a small subclass of the same base class that allows both signs.

AU_WEIGHTS = {"penalize": 1.0, "ignore": 0.0, "reward": -1.0}


class DecomposedUCB(DecomposedAcquisitionFunction):
    """UCB with an EU bonus and a signed AU weight: ``mean + beta * EU std - lam * AU std``."""

    def __init__(self, model: ProblyModel, beta: float = 2.0, lam: float = 1.0) -> None:
        """Initialize the acquisition function with the EU weight ``beta`` and the AU weight ``lam``."""
        super().__init__(model=model)
        self.beta = beta
        self.lam = lam

    def _evaluate(self, X: torch.Tensor) -> torch.Tensor:  # noqa: N803
        mean, eu_std, au_std = self._get_decomposed(X)
        return mean + self.beta * eu_std - self.lam * au_std


# The penalizing setting is exactly RiskAwareUCB.
with torch.no_grad():
    probe = torch.rand(5, 1, 2)
    torch.testing.assert_close(
        DecomposedUCB(models["sngp"], lam=AU_WEIGHTS["penalize"])(probe),
        RiskAwareUCB(models["sngp"], beta=2.0, lam=AU_WEIGHTS["penalize"])(probe),
    )

# %%
# BO loop
# -------
#
# Same lake, same start hauls, 15 days. Every method runs with every position of the switch under
# plain UCB, plus one schedule that switches from EU to TU after 10 days, and with the decomposed
# UCB in its three AU settings. Regret is how far the best visited spot is from the best spot of
# the lake (0 means found).


def run_bo(
    make: SurrogateFactory,
    X: torch.Tensor,
    Y: torch.Tensor,
    uncertainty: str | list[str] = "epistemic",
    days: int = 15,
    au: str | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """Run Bayesian optimization and return all visited spots and the regret per day.

    With ``au=None`` every day uses plain UCB on the uncertainty the switch selects, otherwise
    the decomposed UCB with the AU weight ``AU_WEIGHTS[au]``.
    """
    generator = torch.Generator().manual_seed(1)
    regrets = []
    for mode in schedule_for(uncertainty, days):
        m = ProblyModel(make(X, Y), uncertainty=mode)
        acq: AcquisitionFunction = (
            UpperConfidenceBound(m, beta=4.0) if au is None else DecomposedUCB(m, lam=AU_WEIGHTS[au])
        )
        next_spot, _ = optimize_acqf(acq, bounds=lake.BOUNDS.to(X), q=1, num_restarts=5, raw_samples=128)
        next_spot = next_spot.detach()
        X = torch.cat([X, next_spot])
        Y = torch.cat([Y, lake.catch(next_spot, generator)])
        regrets.append(lake.BEST - lake.density(X).max().item())
    return X, regrets


switch_positions: dict[str, str | list[str]] = {mode: mode for mode in UNCERTAINTIES}
switch_positions["epistemic->total"] = ["epistemic"] * 10 + ["total"] * 5
settings: dict[str, tuple[str | list[str], str | None]] = {
    label: (uncertainty, None) for label, uncertainty in switch_positions.items()
}
settings |= {f"AU {au}": ("epistemic", au) for au in AU_WEIGHTS}
print("BO loop (15 days, UCB and decomposed UCB):")
for name, make in METHODS.items():
    for label, (uncertainty, au) in settings.items():
        torch.manual_seed(1)
        X_run, regrets = run_bo(make, trips, hauls, uncertainty=uncertainty, au=au)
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
