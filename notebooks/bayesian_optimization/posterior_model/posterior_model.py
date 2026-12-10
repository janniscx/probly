"""PosteriorModel: a probly ensemble as a BoTorch model. Run: uv run python posterior_model.py

BoTorch only needs one thing from a surrogate model: a `posterior(X)` method that returns a distribution over the
objective. This file wraps a probly ensemble in a BoTorch `Model`, so BoTorch acquisition functions (here UCB) can
use it.

The `uncertainty` switch chooses which variance BoTorch sees:
- "epistemic": only the model's "I don't know" (disagreement between the members)
- "total": epistemic + aleatoric (the noise in the data)
"""

from __future__ import annotations

from pathlib import Path
import sys

from botorch.acquisition import UpperConfidenceBound
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultivariateNormal
import torch
from torch import nn

from probly.method.ensemble import ensemble
from probly.predictor import GaussianDistributionPredictor
from probly.quantification.decomposition.variance import SecondOrderVarianceDecomposition
from probly.representer import representer

sys.path.append(str(Path(__file__).resolve().parent.parent))  # fishing_lake.py lives one folder up
import fishing_lake as lake

# 1. One member: a network that predicts a Gaussian
# GaussianNet takes a d-dimensional input and returns a mean and a variance.
# The variance is the member's own estimate of the noise (aleatoric uncertainty).
# Registering it tells probly that its output is a Gaussian distribution.


class GaussianNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.mean_head = nn.Linear(64, 1)  # features -> mean
        self.var_head = nn.Linear(64, 1)  # features -> raw variance

    def forward(self, x):
        h = self.body(x)
        mean = self.mean_head(h)
        variance = nn.functional.softplus(self.var_head(h)) + 1e-6  # softplus keeps it positive
        return mean, variance


GaussianDistributionPredictor.register(GaussianNet)


# 2. Training one member
# First only the mean is fitted (MSE), then mean and variance together (Gaussian negative log-likelihood).


def train_member(net, X, Y, steps=600):
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    for step in range(steps):
        opt.zero_grad()
        mean, variance = net(X)
        if step < 150:
            loss = nn.functional.mse_loss(mean, Y)
        else:
            loss = nn.functional.gaussian_nll_loss(mean, Y, variance)
        loss.backward()
        opt.step()


# 3. The bridge: ProblyModel
# __init__ builds an ensemble of 5 GaussianNets with probly and trains each member.
# posterior(X) is what BoTorch calls. BoTorch sends X with shape (batch, q, d);
# The members need (n, d), so X is flattened, predicted, and reshaped back.
# probly's SecondOrderVarianceDecomposition splits the ensemble's variance into aleatoric and epistemic parts.


class ProblyModel(Model):
    num_outputs = 1

    def __init__(self, X, Y, uncertainty="epistemic"):
        super().__init__()
        self.uncertainty = uncertainty
        self.members = ensemble(GaussianNet(X.shape[-1]), num_members=5, reset_params=True)
        for net in self.members:
            train_member(net, X, Y)

    def posterior(self, X, observation_noise=False, **kwargs):
        shape = X.shape[:-1]  # (batch, q): the shape BoTorch sent
        X_flat = X.reshape(-1, X.shape[-1])  # (batch * q, d): the shape the members understand
        rep = representer(self.members).predict(X_flat)
        mean = rep.tensor.mean.mean(dim=-1)
        dec = SecondOrderVarianceDecomposition(rep)
        if self.uncertainty == "total":
            var = dec.total
        else:
            var = dec.epistemic
        mean = mean.reshape(shape)
        var = var.reshape(shape).clamp_min(1e-9)
        return GPyTorchPosterior(MultivariateNormal(mean, torch.diag_embed(var)))


if __name__ == "__main__":
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from matplotlib.patches import Circle
    import matplotlib.pyplot as plt

    # 4. The lake
    # The use case: a fishing lake. A spot is (x1, x2), so d = 2. The lake comes from fishing_lake.py.
    # The 40 start hauls are all far from the best spot (the basin), so the model has never seen it.
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    spots = torch.rand(400, 2)
    far_from_basin = (spots - lake.BASIN).norm(dim=-1) > 0.25
    trips = spots[far_from_basin][:40]
    catch = lake.catch(trips, generator)

    model = ProblyModel(trips, catch)
    acq = UpperConfidenceBound(model, beta=4.0)

    # For comparison, a standard BoTorch GP on the same hauls.
    gp = SingleTaskGP(trips.double(), catch.double())
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))

    # 5. Tests
    # The posterior has the shape BoTorch expects,
    # The model gives gradients for X, which optimize_acqf needs to find the best spot,
    # TU is never smaller than EU,
    # AU is higher at the noisy river mouth, EU is higher at the unvisited basin.
    X_test = torch.rand(5, 1, 2)  # 5 candidates (batch), 1 point each (q), 2 inputs (d)
    post = model.posterior(X_test)
    print(post.mean.shape, post.variance.shape)

    X_grad = torch.rand(3, 1, 2, requires_grad=True)
    model.posterior(X_grad).mean.sum().backward()
    print("gradient reaches X:", X_grad.grad is not None)

    torch.manual_seed(1)
    model_eu = ProblyModel(trips, catch, uncertainty="epistemic")
    torch.manual_seed(1)
    model_tu = ProblyModel(trips, catch, uncertainty="total")
    var_eu = model_eu.posterior(X_test).variance.squeeze()
    var_tu = model_tu.posterior(X_test).variance.squeeze()
    print("TU >= EU everywhere:", bool((var_tu >= var_eu).all()))

    check = torch.tensor([[0.20, 0.25], [0.60, 0.25], [0.72, 0.68]])  # mouth, calm water, basin
    with torch.no_grad():
        dec = SecondOrderVarianceDecomposition(representer(model.members).predict(check))
    au, eu = dec.aleatoric.squeeze(-1), dec.epistemic.squeeze(-1)
    for name, a, e in zip(["mouth (visited)", "calm (visited)", "basin (never visited)"], au, eu):
        print(f"{name:22} AU = {a:7.4f}   EU = {e:7.4f}")
    print("AU higher at the mouth than in the calm area:", bool(au[0] > au[1]))
    print("EU higher in the unvisited basin than at the visited mouth:", bool(eu[2] > eu[0]))

    print("GP noise (one number for the whole lake):", round(gp.likelihood.noise.item() * catch.var().item(), 4))
    with torch.no_grad():
        gp_post = gp.posterior(check.double())
        our_post = model.posterior(check.unsqueeze(1))
    for i, name in enumerate(["mouth (visited)", "calm (visited)", "basin (never visited)"]):
        print(
            f"{name:22} GP: mean {gp_post.mean[i].item():5.2f}  var {gp_post.variance[i].item():7.4f}   "
            f"ours: mean {our_post.mean[i].item():5.2f}  var {our_post.variance[i].item():7.4f}"
        )

    print("UCB score of 5 spots:", acq(X_test))

    # 6. BO loop: ProblyModel vs GP
    # Same lake, same 40 start hauls, same acquisition (UCB), same number of days for both.
    # Each day: learn from all hauls, score every spot, go to the best one, save the new haul.
    # Regret = how far the best visited spot is from the best spot of the lake (0 = found it).

    def fit_gp(X, Y):
        gp = SingleTaskGP(X, Y)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
        return gp

    def run_bo(make_model, X, Y, days=15):
        generator = torch.Generator().manual_seed(1)
        regrets = []
        for _day in range(days):
            m = make_model(X, Y)  # 1. learn from all hauls so far
            acq_day = UpperConfidenceBound(m, beta=4.0)  # 2. score every spot
            next_spot, _ = optimize_acqf(
                acq_day, bounds=lake.BOUNDS.to(X), q=1, num_restarts=5, raw_samples=128
            )  # 3. find the best spot
            next_spot = next_spot.detach()
            X = torch.cat([X, next_spot])  # 4. go there and 5. save the new haul
            Y = torch.cat([Y, lake.catch(next_spot, generator)])
            regrets.append(lake.BEST - lake.density(X).max().item())
        return X, regrets

    X_probly, regret_probly = run_bo(ProblyModel, trips, catch)
    X_gp, regret_gp = run_bo(fit_gp, trips.double(), catch.double())

    print("day | regret ProblyModel | regret GP   (0 = found the best spot)")
    for day, (r_p, r_g) in enumerate(zip(regret_probly, regret_gp), start=1):
        print(f"{day:3} | {r_p:18.3f} | {r_g:9.3f}")
    for name, X_run in [("ProblyModel", X_probly), ("GP", X_gp)]:
        new = X_run[40:]
        at_basin = int(((new - lake.BASIN.to(new)).norm(dim=-1) < 0.15).sum())
        at_mouth = int(((new - lake.MOUTH.to(new)).norm(dim=-1) < 0.15).sum())
        print(f"{name:12} new hauls: {len(new)},  at basin: {at_basin},  at mouth: {at_mouth}")

    # 7. Maps
    # The hidden truth next to what the ensemble learned: expected fish, luck (AU) and disagreement (EU).
    n = 60
    x1, x2 = torch.meshgrid(torch.linspace(0, 1, n), torch.linspace(0, 1, n), indexing="xy")
    grid = torch.stack([x1.flatten(), x2.flatten()], dim=-1)
    with torch.no_grad():
        rep = representer(model.members).predict(grid)
        dec = SecondOrderVarianceDecomposition(rep)
        maps = {
            "Truth: average fish (hidden)": lake.density(grid).squeeze(-1),
            "Ensemble: expected fish": rep.tensor.mean.mean(dim=-1).squeeze(-1),
            "Ensemble: luck (AU)": dec.aleatoric.squeeze(-1),
            "Ensemble: disagreement (EU)": dec.epistemic.squeeze(-1),
        }

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))
    for ax, (title, values) in zip(axes, maps.items()):
        img = ax.imshow(values.reshape(n, n), origin="lower", extent=(0, 1, 0, 1), cmap="Blues")
        fig.colorbar(img, ax=ax)
        ax.add_patch(Circle(lake.MOUTH.tolist(), 0.18, fill=False, ls="--", lw=1.5, color="red"))
        ax.add_patch(Circle(lake.BASIN.tolist(), 0.15, fill=False, ls="--", lw=1.5, color="green"))
        ax.scatter(trips[:, 0], trips[:, 1], s=15, color="orange", edgecolor="black")
        ax.set(title=title, xlabel="x1", ylabel="x2")
    fig.suptitle("Red circle: noisy river mouth (luck).  Green circle: calm basin, never visited.  Orange: past trips.")
    plt.tight_layout()
    plt.show()
