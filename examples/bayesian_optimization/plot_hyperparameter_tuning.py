"""Visualize a Bayesian hyperparameter search written by ``hyperparameter_tuning.py --output``.

Usage::

    python hyperparameter_tuning.py --output results/bo_history.json
    python plot_hyperparameter_tuning.py results/bo_history.json [--save bo.png]

The figure has three rows:

1. **Convergence** - validation loss of every trial (Sobol initial design vs. BO
   proposals) with the running best. Diverged runs are pinned at the chance-level
   ceiling ``ln(10)``.
2. **GP slices** - the surrogate's posterior over validation loss along each
   hyperparameter, holding the other two at the best configuration (mean +- 2 sd),
   with all evaluated trials projected onto the axis.
3. **GP maps** - posterior mean over two 2-D planes through the best configuration,
   with the evaluated trials on top, labelled by trial number, so you can see where
   BO spent its budget.

The surrogate is refit on all trials with the same model as the search
(``SingleTaskGP`` on normalized inputs, standardized outputs), i.e. it is the GP the
search would use for its next proposal.
"""

from __future__ import annotations

import argparse
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize, Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import FixedLocator, NullLocator
from matplotlib.lines import Line2D

# Must match hyperparameter_tuning.py: [log10 lr, log10 weight_decay, dropout]
# Search-space bounds; overridden by the "bounds" entry of the history JSON when present.
BOUNDS = np.array([[-5.0, -8.0, 0.0], [-1.0, -2.0, 0.5]])
PARAM_LABELS = ['learning rate', 'weight decay', 'dropout']
LOG_PARAM = [True, True, False]
DIVERGED_LOSS = math.log(10)  # chance-level cross-entropy for 10 classes

# Palette (validated reference instance; see dataviz skill palette.md)
SURFACE = '#ffffff'
TEXT = '#191919'
TEXT_2 = '#666666'
GRID = '#e6e6e6'
SOBOL = '#257de0'   # categorical slot 1
BO = '#f47230'      # categorical slot 2
BEST = TEXT
SEQ = ['#0e3d7e', '#1757ac', '#2370cd', '#338ced', '#6aabf1', '#9dc8f7', '#cce3fd']
SEQ_CMAP = LinearSegmentedColormap.from_list('seq_blue_dark_is_low', SEQ)  # dark = low loss = good


def load(path: str) -> tuple[dict, np.ndarray, np.ndarray, int]:
    with open(path) as f:
        result = json.load(f)
    if "bounds" in result:
        global BOUNDS
        BOUNDS = np.array(result["bounds"])
    hist = result['history']
    X = np.array([[math.log10(h['lr']), math.log10(h['weight_decay']), h['dropout']] for h in hist])
    loss = np.array([h['val_loss'] for h in hist])
    n_init = result['args']['initial_trials']
    return result, X, loss, n_init


def fit_surrogate(X: np.ndarray, loss: np.ndarray) -> SingleTaskGP:
    """Same surrogate as the search: GP on -val_loss with normalized inputs."""
    train_X = torch.tensor(X, dtype=torch.double)
    train_Y = -torch.tensor(loss, dtype=torch.double).unsqueeze(-1)
    bounds = torch.tensor(BOUNDS, dtype=torch.double)
    model = SingleTaskGP(train_X, train_Y,
                         input_transform=Normalize(d=3, bounds=bounds),
                         outcome_transform=Standardize(m=1))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model.eval()


@torch.no_grad()
def predict_loss(model: SingleTaskGP, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mean and sd of the *validation loss* (sign flipped back)."""
    post = model.posterior(torch.tensor(X, dtype=torch.double))
    return -post.mean.squeeze(-1).numpy(), post.variance.clamp_min(0).sqrt().squeeze(-1).numpy()


def pad(lim: np.ndarray, frac: float = 0.015) -> tuple[float, float]:
    """Small margin so trials sitting exactly on a search bound stay visible."""
    d = (lim[1] - lim[0]) * frac
    return lim[0] - d, lim[1] + d


def fmt_param(i: int, v: float) -> str:
    return f'{10 ** v:.1e}' if LOG_PARAM[i] else f'{v:.2f}'


def style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def log_ticks(ax: plt.Axes, axis: str, lo: float, hi: float) -> None:
    ticks = np.arange(math.ceil(lo), math.floor(hi) + 1)
    labels = [f'1e{int(t)}' for t in ticks]
    if axis == 'x':
        ax.set_xticks(ticks, labels)
    else:
        ax.set_yticks(ticks, labels)


def loss_axis(ax: plt.Axes, lo: float) -> None:
    """Log loss axis: keeps the good region readable next to the chance-level ceiling."""
    ax.set_yscale('log')
    ax.set_ylim(lo * 0.92, DIVERGED_LOSS * 1.25)
    ticks = [t for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.5) if lo * 0.92 <= t] + [DIVERGED_LOSS]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f'{t:.2f}' if t == DIVERGED_LOSS else f'{t:g}' for t in ticks])


def plot_convergence(ax: plt.Axes, loss: np.ndarray, n_init: int, best_idx: int) -> None:
    trials = np.arange(1, len(loss) + 1)
    diverged = loss >= DIVERGED_LOSS - 1e-9
    is_init = trials <= n_init

    ax.axvspan(0.5, n_init + 0.5, color='#f5f5f5', zorder=0, linewidth=0)
    ax.text(n_init / 2 + 0.5, 0.98, 'Sobol initial design', transform=ax.get_xaxis_transform(),
            ha='center', va='top', fontsize=8, color=TEXT_2)
    ax.text(n_init + 1, 0.98, 'BO proposals (LogEI)', transform=ax.get_xaxis_transform(),
            ha='left', va='top', fontsize=8, color=TEXT_2)
    ax.axhline(DIVERGED_LOSS, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(len(loss) + 0.5, DIVERGED_LOSS, ' chance / diverged', va='center', ha='left',
            fontsize=8, color=TEXT_2, clip_on=False)

    for mask, color in ((is_init, SOBOL), (~is_init, BO)):
        ok = mask & ~diverged
        ax.scatter(trials[ok], loss[ok], s=40, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        bad = mask & diverged
        ax.scatter(trials[bad], loss[bad], s=40, marker='X', color=color, edgecolor=SURFACE,
                   linewidth=1, zorder=3)

    running_best = np.minimum.accumulate(loss)
    ax.step(trials, running_best, where='post', color=BEST, linewidth=2, zorder=2)
    ax.scatter([best_idx + 1], [loss[best_idx]], s=160, marker='*', color=BEST, edgecolor=SURFACE,
               linewidth=1.5, zorder=4)
    ax.annotate(f'best {loss[best_idx]:.4f} (trial {best_idx + 1})',
                (best_idx + 1, loss[best_idx]), xytext=(-10, -2), textcoords='offset points',
                ha='right', va='top', fontsize=8, color=TEXT)

    ax.set_xlim(0.5, len(loss) + 0.5)
    loss_axis(ax, loss.min())
    ax.set_xlabel('trial', fontsize=9, color=TEXT_2)
    ax.set_ylabel('validation loss', fontsize=9, color=TEXT_2)
    ax.set_title('Convergence: every trial and the running best', loc='left', fontsize=10, color=TEXT)
    ax.legend(handles=[
        Line2D([], [], marker='o', linestyle='', color=SOBOL, label='Sobol trial'),
        Line2D([], [], marker='o', linestyle='', color=BO, label='BO trial'),
        Line2D([], [], marker='X', linestyle='', color=TEXT_2, label='diverged'),
        Line2D([], [], color=BEST, linewidth=2, label='running best'),
    ], loc='center right', fontsize=8, frameon=False, labelcolor=TEXT)


def plot_slice(ax: plt.Axes, model, X: np.ndarray, loss: np.ndarray, n_init: int,
               best: np.ndarray, i: int) -> None:
    grid = np.linspace(BOUNDS[0, i], BOUNDS[1, i], 200)
    Xq = np.repeat(best[None], len(grid), axis=0)
    Xq[:, i] = grid
    mean, sd = predict_loss(model, Xq)

    ax.fill_between(grid, mean - 2 * sd, mean + 2 * sd, color=SEQ[5], alpha=0.5, linewidth=0,
                    label='GP ±2 sd')
    ax.axhline(DIVERGED_LOSS, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.plot(grid, mean, color=SEQ[1], linewidth=2, label='GP mean')
    init = np.arange(len(loss)) < n_init
    for mask, color in ((init, SOBOL), (~init, BO)):
        ax.scatter(X[mask, i], loss[mask], s=24, color=color, edgecolor=SURFACE, linewidth=1,
                   alpha=0.85, zorder=3, clip_on=False)
    ax.axvline(best[i], color=BEST, linewidth=1, linestyle=(0, (2, 2)))
    ax.scatter([best[i]], [loss.min()], s=120, marker='*', color=BEST, edgecolor=SURFACE, zorder=4,
               clip_on=False)

    ax.set_xlim(*pad(BOUNDS[:, i]))
    if LOG_PARAM[i]:
        log_ticks(ax, 'x', BOUNDS[0, i], BOUNDS[1, i])
    ax.set_xlabel(f'{PARAM_LABELS[i]} (best {fmt_param(i, best[i])})', fontsize=9, color=TEXT_2)
    ax.set_title(f'GP slice along {PARAM_LABELS[i]}', loc='left', fontsize=10, color=TEXT)


def plot_map(fig: plt.Figure, ax: plt.Axes, model, X: np.ndarray, n_init: int, best: np.ndarray,
             i: int, j: int, vmin: float, vmax: float):
    gi = np.linspace(BOUNDS[0, i], BOUNDS[1, i], 80)
    gj = np.linspace(BOUNDS[0, j], BOUNDS[1, j], 80)
    A, B = np.meshgrid(gi, gj)
    Xq = np.repeat(best[None], A.size, axis=0)
    Xq[:, i], Xq[:, j] = A.ravel(), B.ravel()
    mean, _ = predict_loss(model, Xq)
    levels = np.geomspace(vmin, vmax, 15)
    cs = ax.contourf(A, B, np.clip(mean.reshape(A.shape), vmin, vmax), levels=levels, cmap=SEQ_CMAP,
                     norm=LogNorm(vmin, vmax))

    init = np.arange(len(X)) < n_init
    for mask, color in ((init, SOBOL), (~init, BO)):
        ax.scatter(X[mask, i], X[mask, j], s=40, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=3,
                   clip_on=False)
    # Label only the BO trials that are not stacked on an earlier one (boundary corners repeat a lot).
    seen: list[np.ndarray] = []
    span = BOUNDS[1, [i, j]] - BOUNDS[0, [i, j]]
    for k in range(len(X)):
        p = X[k, [i, j]] / span
        if any(np.linalg.norm(p - q) < 0.04 for q in seen):
            continue
        seen.append(p)
        ax.annotate(str(k + 1), X[k, [i, j]], xytext=(4, 3), textcoords='offset points',
                    fontsize=6.5, color=TEXT, zorder=4, annotation_clip=False,
                    bbox=dict(boxstyle='round,pad=0.1', fc=SURFACE, ec='none', alpha=0.7))
    ax.scatter([best[i]], [best[j]], s=180, marker='*', color=BEST, edgecolor=SURFACE, linewidth=1.5,
               zorder=5, clip_on=False)

    ax.set_xlim(BOUNDS[0, i], BOUNDS[1, i])
    ax.set_ylim(BOUNDS[0, j], BOUNDS[1, j])
    for axis, idx, lo, hi in (('x', i, *BOUNDS[:, i]), ('y', j, *BOUNDS[:, j])):
        if LOG_PARAM[idx]:
            log_ticks(ax, axis, lo, hi)
    ax.set_xlabel(PARAM_LABELS[i], fontsize=9, color=TEXT_2)
    ax.set_ylabel(PARAM_LABELS[j], fontsize=9, color=TEXT_2)
    k = 3 - i - j
    ax.set_title(f'GP mean loss, {PARAM_LABELS[k]} = {fmt_param(k, best[k])}',
                 loc='left', fontsize=10, color=TEXT, pad=14)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return cs


def make_figure(path: str) -> plt.Figure:
    result, X, loss, n_init = load(path)
    best_idx = int(loss.argmin())
    best = X[best_idx]
    model = fit_surrogate(X, loss)

    fig = plt.figure(figsize=(13, 12), facecolor=SURFACE, layout='constrained')
    gs = fig.add_gridspec(3, 6, height_ratios=[1, 0.9, 1.15])

    ax = fig.add_subplot(gs[0, :])
    style_axes(ax)
    plot_convergence(ax, loss, n_init, best_idx)

    slice_axes = [fig.add_subplot(gs[1, 2 * i:2 * i + 2]) for i in range(3)]
    for i, a in enumerate(slice_axes):
        style_axes(a)
        plot_slice(a, model, X, loss, n_init, best, i)
        loss_axis(a, loss.min())
    slice_axes[0].set_ylabel('validation loss', fontsize=9, color=TEXT_2)
    slice_axes[-1].legend(fontsize=8, frameon=False, labelcolor=TEXT, loc='center right')

    vmin, vmax = loss.min(), DIVERGED_LOSS
    ax_a = fig.add_subplot(gs[2, :3])
    ax_b = fig.add_subplot(gs[2, 3:])
    plot_map(fig, ax_a, model, X, n_init, best, 0, 1, vmin, vmax)
    cs = plot_map(fig, ax_b, model, X, n_init, best, 0, 2, vmin, vmax)
    cb = fig.colorbar(cs, ax=[ax_a, ax_b], shrink=0.9, pad=0.01)
    cb.set_label('GP mean validation loss (darker = better)', fontsize=9, color=TEXT_2)
    cb.ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    cticks = [t for t in (0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0) if vmin <= t <= vmax]
    cb.set_ticks(cticks + [vmax], labels=[f'{t:g}' for t in cticks] + [f'{vmax:.2f}'])
    cb.minorticks_off()
    cb.outline.set_visible(False)

    args = result['args']
    h = result['history'][best_idx]
    subtitle = (f"{len(loss)} trials ({n_init} Sobol + {len(loss) - n_init} BO), "
                f"{args['trial_epochs']} epochs/trial, train subset {args['train_subset'] or 'all'}, "
                f"{result['device']}, {result['search_seconds']:.0f}s  |  "
                f"best: lr={h['lr']:.2e}, wd={h['weight_decay']:.2e}, dropout={h['dropout']:.2f}")
    if 'test_accuracy' in result:
        subtitle += f"  ->  test loss {result['test_loss']:.4f}, accuracy {result['test_accuracy']:.2%}"
    fig.suptitle('Bayesian hyperparameter search for GarmentClassifier (FashionMNIST)\n'
                 + subtitle, x=0.01, ha='left', fontsize=11, color=TEXT)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('history', help='JSON written by hyperparameter_tuning.py --output')
    parser.add_argument('--save', help='write the figure to this file instead of showing it')
    args = parser.parse_args()

    fig = make_figure(args.history)
    if args.save:
        fig.savefig(args.save, dpi=150)
        print(f'Wrote {args.save}')
    else:
        plt.show()


if __name__ == '__main__':
    main()
