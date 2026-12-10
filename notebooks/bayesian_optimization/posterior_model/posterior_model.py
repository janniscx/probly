"""PosteriorModel with several probly methods (ensemble, dropout, SNGP). Run: uv run python posterior_model.py

In this version the bridge does not build or train a model itself.
A probly model is built and trained outside the class and handed in, so the same bridge works with any probly method.
"""

from __future__ import annotations

from pathlib import Path
import sys

from botorch.acquisition import AcquisitionFunction, UpperConfidenceBound
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from botorch.utils.transforms import t_batch_mode_transform
from gpytorch.distributions import MultivariateNormal
import torch
from torch import nn

from probly.method.dropout import DropoutPredictor, dropout
from probly.method.ensemble import ensemble
from probly.method.sngp import reset_precision_matrix, set_noise_variance, sngp_regression
from probly.predictor import GaussianDistributionPredictor
from probly.quantification import decompose
from probly.quantification.decomposition.variance import SecondOrderVarianceDecomposition
from probly.representation.sample import Sample
from probly.representer import representer

sys.path.append(str(Path(__file__).resolve().parent.parent))  # fishing_lake.py lives one folder up
import fishing_lake as lake

# 1. Networks
# GaussianNet predicts a mean and a variance with two heads (used by ensemble and dropout).
# SNGP replaces the last nn.Linear of a network with a GP layer, so it needs a network with a single last layer.
# SNGPNet has one head with two outputs: the mean and the raw variance.
# SNGPSplitNet has two heads: a plain noise head (AU) and a GP head for the mean (EU).


class GaussianNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.mean_head = nn.Linear(64, 1)
        self.var_head = nn.Linear(64, 1)

    def forward(self, x):
        h = self.body(x)
        mean = self.mean_head(h)
        variance = nn.functional.softplus(self.var_head(h)) + 1e-6
        return mean, variance


GaussianDistributionPredictor.register(GaussianNet)


class SNGPNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.head = nn.Linear(64, 2)

    def forward(self, x):
        return self.head(self.body(x))


class SNGPSplitNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.noise_head = nn.Linear(64, 1)  # AU: plain linear layer
        self.mean_head = nn.Linear(64, 1)  # registered last, so sngp turns it into the GP layer

    def forward(self, x):
        h = self.body(x)
        noise = self.noise_head(h)
        gp = self.mean_head(h)
        if isinstance(gp, tuple):  # after sngp: (mean, GP variance)
            mean, var = gp
            return torch.cat([mean, noise], dim=-1), torch.cat([var, torch.full_like(var, 1e-12)], dim=-1)
        return torch.cat([gp, noise], dim=-1)


# 2. Training
# First only the mean is fitted (MSE), then mean and variance together (Gaussian negative log-likelihood).
# For SNGP the precision matrix is reset every step, because every step sees all data.


def gaussian_loss(step, mean, variance, Y):
    if step < 150:
        return nn.functional.mse_loss(mean, Y)
    return nn.functional.gaussian_nll_loss(mean, Y, variance)


def train_fisherman(net, X, Y, steps=600):
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    net.train()
    for step in range(steps):
        opt.zero_grad()
        mean, variance = net(X)
        gaussian_loss(step, mean, variance, Y).backward()
        opt.step()


def train_sngp(net, X, Y, steps=600):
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


# 3. Methods
# Each function builds a probly model and trains it.
# SNGP uses probly's sngp_regression.
# sngp_split: plain noise head. sngp_noise: GP layer weighted with the estimated noise.


def make_ensemble(X, Y):
    members = ensemble(GaussianNet(X.shape[-1]), num_members=5, reset_params=True)
    for net in members:
        train_fisherman(net, X, Y)
    return members


def make_dropout(X, Y):
    net = dropout(GaussianNet(X.shape[-1]), p=0.1)
    train_fisherman(net, X, Y)
    return net


def make_sngp(X, Y):
    net = sngp_regression(SNGPNet(X.shape[-1]), num_random_features=256)
    train_sngp(net, X, Y)
    return net


def make_sngp_split(X, Y):
    net = sngp_regression(SNGPSplitNet(X.shape[-1]), num_random_features=256)
    nn.utils.parametrize.remove_parametrizations(net.noise_head, "weight")
    train_sngp(net, X, Y)
    return net


def make_sngp_noise(X, Y):
    net = sngp_regression(SNGPNet(X.shape[-1]), num_random_features=256)
    train_sngp(net, X, Y)
    set_noise_variance(net, estimate_noise_variance(net, X), X)
    return net


METHODS = {
    "ensemble": make_ensemble,
    "dropout": make_dropout,
    "sngp": make_sngp,
    "sngp_split": make_sngp_split,
    "sngp_noise": make_sngp_noise,
}


# 4. From a probly model to mean, AU and EU
# The same path for every method: representer -> decomposition -> mean, AU, EU.
# SNGP: AU = predicted noise, EU = GP variance. Ensemble and dropout: probly splits the variance of their samples.


def uncertainties(predictor, X):
    """Get mean, AU and EU for the points X. Works for SNGP, ensemble and dropout."""
    kwargs = {"num_samples": 30} if isinstance(predictor, DropoutPredictor) else {}
    representation = representer(predictor, **kwargs).predict(X)
    if isinstance(representation, Sample):  # ensemble, dropout: several Gaussians per point
        mean = representation.tensor.mean.mean(dim=-1).squeeze(-1)
        dec = SecondOrderVarianceDecomposition(representation)  # variance, not probly's default entropy
    else:  # SNGP regression: one Gaussian per point
        mean = representation.mean
        dec = decompose(representation)
    return mean, dec.aleatoric.squeeze(-1), dec.epistemic.squeeze(-1)


def estimate_noise_variance(predictor, X):
    """Guess how noisy the data is: the average AU over the points X."""
    with torch.no_grad():
        _, au, _ = uncertainties(predictor, X)
    return au.mean().item()


# 5. The bridge: ProblyModel
# It gets a ready probly model. posterior(X) flattens BoTorch's (batch, q, d) input, asks for mean, AU and EU,
# and returns a Gaussian with aleatoric ("aleatoric"), epistemic ("epistemic") or total ("total") variance.
# uncertainty picks which variance UCB uses.

UNCERTAINTIES = ("aleatoric", "epistemic", "total")


class ProblyModel(Model):
    num_outputs = 1

    def __init__(self, predictor, uncertainty="epistemic"):
        super().__init__()
        if uncertainty not in UNCERTAINTIES:
            msg = f"uncertainty must be one of {UNCERTAINTIES}, got {uncertainty!r}"
            raise ValueError(msg)
        self.predictor = predictor
        self.uncertainty = uncertainty

    def parts(self, X):
        shape = X.shape[:-1]
        mean, au, eu = uncertainties(self.predictor, X.reshape(-1, X.shape[-1]))
        return mean.reshape(shape), au.reshape(shape), eu.reshape(shape)

    def posterior(self, X, observation_noise=False, **kwargs):
        mean, au, eu = self.parts(X)
        var = {"aleatoric": au, "epistemic": eu, "total": au + eu}[self.uncertainty]
        return GPyTorchPosterior(MultivariateNormal(mean, torch.diag_embed(var.clamp_min(1e-9))))


# 6. Decomposed UCB
# UCB with its uncertainty split: EU earns a bonus, AU gets the weight lam.
# lam = 1 penalizes AU, lam = 0 leaves AU out, lam = -1 rewards AU.

AU_WEIGHTS = {"penalize": 1.0, "ignore": 0.0, "reward": -1.0}


class DecomposedUCB(AcquisitionFunction):

    def __init__(self, model, beta=2.0, lam=1.0):
        super().__init__(model=model)
        self.beta, self.lam = beta, lam

    @t_batch_mode_transform(expected_q=1)
    def forward(self, X):
        mean, au, eu = self.model.parts(X)
        return (mean + self.beta * eu.clamp_min(1e-9).sqrt() - self.lam * au.clamp_min(1e-9).sqrt()).squeeze(-1)


# 7. The switch over several days
# One setting for all days, or a list with one setting per day.

def schedule_for(uncertainty, days):
    """Turn the uncertainty argument into one name per day."""
    if isinstance(uncertainty, str):
        return [uncertainty] * days
    if len(uncertainty) != days:
        msg = f"need one uncertainty per day ({days}), got {len(uncertainty)}"
        raise ValueError(msg)
    return list(uncertainty)


if __name__ == "__main__":
    from botorch.optim import optimize_acqf
    from matplotlib.patches import Circle
    import matplotlib.pyplot as plt

    # 8. The lake
    # A spot is (x1, x2), so d = 2. The lake comes from fishing_lake.py in the parent folder.
    # The 40 start hauls are far from the best spot (the basin).
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    spots = torch.rand(400, 2)
    far_from_basin = (spots - lake.BASIN).norm(dim=-1) > 0.25
    trips = spots[far_from_basin][:40]
    catch = lake.catch(trips, generator)
    check = torch.tensor([[0.20, 0.25], [0.60, 0.25], [0.72, 0.68]])

    # 9. Tests: the same bridge with every method
    # Checked spots: the noisy river mouth, calm water, and the never visited best spot.
    models = {}
    for name, make in METHODS.items():
        torch.manual_seed(1)
        model = ProblyModel(make(trips, catch))
        models[name] = model
        post = model.posterior(torch.rand(5, 1, 2))
        Xg = torch.rand(3, 1, 2, requires_grad=True)
        model.posterior(Xg).mean.sum().backward()
        with torch.no_grad():
            mean, au, eu = uncertainties(model.predictor, check)
        print(f"\n== {name} ==  shapes {tuple(post.mean.shape)}  gradient reaches X: {Xg.grad is not None}")
        for spot, a, e in zip(["mouth", "calm", "best spot"], au, eu):
            print(f"   {spot:10} AU = {a:7.4f}   EU = {e:7.4f}")
        print("   EU higher at the best spot than at the mouth:", bool(eu[2] > eu[0]))

    # 10. BO loop
    # Same lake, same start hauls, same UCB for every method, 15 days.
    # Regret = how far the best visited spot is from the best spot of the lake (0 = found it).

    def run_bo(make, X, Y, uncertainty="epistemic", days=15, au=None):
        generator = torch.Generator().manual_seed(1)
        regrets = []
        for mode in schedule_for(uncertainty, days):
            m = ProblyModel(make(X, Y), uncertainty=mode)  # the switch for this day
            acq_day = UpperConfidenceBound(m, beta=4.0) if au is None else DecomposedUCB(m, lam=AU_WEIGHTS[au])
            next_spot, _ = optimize_acqf(acq_day, bounds=lake.BOUNDS.to(X), q=1, num_restarts=5, raw_samples=128)
            next_spot = next_spot.detach()
            X = torch.cat([X, next_spot])
            Y = torch.cat([Y, lake.catch(next_spot, generator)])
            regrets.append(lake.BEST - lake.density(X).max().item())
        return X, regrets

    # Every method with every position of the switch, plus one schedule that changes the switch after 10 days.
    switch_positions = {mode: mode for mode in UNCERTAINTIES}
    switch_positions["epistemic->total"] = ["epistemic"] * 10 + ["total"] * 5
    settings = {label: (uncertainty, None) for label, uncertainty in switch_positions.items()}
    settings |= {f"AU {au}": ("epistemic", au) for au in AU_WEIGHTS}
    print("BO loop (15 days, UCB and DecomposedUCB):")
    for name, make in METHODS.items():
        for label, (uncertainty, au) in settings.items():
            torch.manual_seed(1)
            X_run, regrets = run_bo(make, trips, catch, uncertainty=uncertainty, au=au)
            new = X_run[40:]
            at_best = int(((new - lake.BASIN.to(new)).norm(dim=-1) < 0.15).sum())
            at_mouth = int(((new - lake.MOUTH.to(new)).norm(dim=-1) < 0.15).sum())
            print(
                f"   {name:9} {label:17} final regret {regrets[-1]:.3f}   visits: best spot {at_best}, mouth {at_mouth}"
            )

    # 11. Maps: one row per method
    # Red: noisy river mouth. Green: best spot, never visited. Orange: start hauls.
    n = 60
    x1, x2 = torch.meshgrid(torch.linspace(0, 1, n), torch.linspace(0, 1, n), indexing="xy")
    grid = torch.stack([x1.flatten(), x2.flatten()], dim=-1)
    fig, axes = plt.subplots(len(models), 4, figsize=(20, 4.6 * len(models)))
    for row, (name, model) in enumerate(models.items()):
        with torch.no_grad():
            mean, au, eu = uncertainties(model.predictor, grid)
        panels = [
            ("Truth (hidden)", lake.density(grid).squeeze(-1)),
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
    fig.suptitle(
        "One row per probly method.  Red: noisy river mouth.  Green: best spot, never visited.  Orange: start hauls."
    )
    plt.tight_layout()
    plt.show()
