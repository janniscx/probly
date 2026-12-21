"""=================================
SNGP Regression on a 1D Example
=================================

Spectral-normalized Neural Gaussian Process (SNGP, :cite:`liuSimplePrincipled2020`)
replaces the last dense layer of a network with a random Fourier feature
Gaussian process and spectrally normalizes the layers before it. The GP
posterior variance then grows with the distance to the training data.

The SNGP paper only covers classification. ``sngp_regression`` is an
extension used for Bayesian optimization in ``probly``: it applies the same transformation to a regression
network whose last layer has two outputs, the mean and a raw noise level, as
in the heteroscedastic regression setup of :cite:`kendallWhatUncertainties2017`.
This gives a decomposition into

* the aleatoric uncertainty ``softplus(raw noise) + 1e-6``, the predicted noise
  of the data, and
* the epistemic uncertainty, the GP posterior variance of the mean.

The example uses data whose noise grows with ``x`` and a gap without training
data, so that the two kinds of uncertainty show up in different places.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import torch
from torch import nn

from probly.bayesian_optimization.torch_sngp import set_noise_variance, sngp_regression
from probly.method.sngp import reset_precision_matrix
from probly.quantification import decompose
from probly.representer import representer

# %%
# Setup
# -----
#
# The targets are ``y = sin(3x) + eps`` with ``eps ~ N(0, (0.05 + 0.15 |x|)^2)``.
# The training inputs cover ``[-2, -0.5]`` and ``[0.5, 2]``; the evaluation grid
# spans ``[-3, 3]``.

x_left = torch.empty(150, 1).uniform_(-2.0, -0.5)
x_right = torch.empty(150, 1).uniform_(0.5, 2.0)
X_train = torch.cat([x_left, x_right])
noise_std = 0.05 + 0.15 * X_train.abs()
y_train = torch.sin(3 * X_train) + noise_std * torch.randn_like(X_train)
X_grid = torch.linspace(-3, 3, 400).reshape(-1, 1)

# %%
# Model
# -----
#
# The base model is an MLP whose last ``nn.Linear`` has two outputs: the mean
# and the raw noise level. ``sngp_regression`` turns it into a GP layer and
# spectrally normalizes the hidden layers.


class MLPRegressor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


model = sngp_regression(MLPRegressor(), num_random_features=256)

# %%
# Training
# --------
#
# In training mode the GP layer returns ``(outputs, placeholder variance)``.
# The loss is the Gaussian negative log-likelihood of the first output column
# under the predicted noise. Each step sees the whole training set, so the
# precision matrix is reset before every step.

optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
model.train()
for _ in range(1000):
    reset_precision_matrix(model)
    optimizer.zero_grad()
    outputs, _ = model(X_train)
    mean = outputs[:, :1]
    variance = nn.functional.softplus(outputs[:, 1:]) + 1e-6
    loss = nn.functional.gaussian_nll_loss(mean, y_train, variance)
    loss.backward()
    optimizer.step()
model.eval()

# %%
# Noise-weighted GP layer
# -----------------------
#
# By default every training point counts with weight one in the GP posterior.
# ``set_noise_variance`` weights the points with the inverse noise variance,
# here the mean aleatoric variance on the training data, and rebuilds the
# precision matrix from the training inputs.

with torch.no_grad():
    train_noise = representer(model).represent(X_train).aleatoric_variance.mean().item()
set_noise_variance(model, train_noise, X_train)

# %%
# Uncertainty decomposition
# -------------------------
#
# The representer returns the mean, the aleatoric and the epistemic variance;
# ``decompose`` turns them into an additive decomposition with
# ``total = aleatoric + epistemic``.

with torch.no_grad():
    representation = representer(model).represent(X_grid)
decomposition = decompose(representation)

x = X_grid.squeeze(-1).numpy()
mean = representation.mean.numpy()
aleatoric = decomposition.aleatoric.numpy()
epistemic = decomposition.epistemic.numpy()
total = decomposition.total.numpy()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ax = axes[0]
ax.scatter(X_train.squeeze(-1), y_train.squeeze(-1), s=6, color="0.6", label="training data")
ax.plot(x, mean, color="C0", label="predicted mean")
ax.fill_between(x, mean - 2 * total**0.5, mean + 2 * total**0.5, color="C0", alpha=0.2, label="mean +- 2 std (total)")
ax.set(title="SNGP regression", xlabel="x", ylabel="y", ylim=(-3, 3))
ax.legend(loc="upper left")

ax = axes[1]
ax.plot(x, aleatoric, color="C1", label="aleatoric (predicted noise)")
ax.plot(x, epistemic, color="C2", label="epistemic (GP variance)")
for start, end in [(-3, -2), (-0.5, 0.5), (2, 3)]:
    ax.axvspan(start, end, color="0.9")
ax.set(title="Variance decomposition (grey: no training data)", xlabel="x", ylabel="variance", yscale="log")
ax.legend(loc="upper left")
plt.tight_layout()
plt.show()

# %%
# The aleatoric variance follows the noise level of the data and grows with
# ``|x|``, while the epistemic variance is small on the training data and grows
# in the gap and outside the training range.
