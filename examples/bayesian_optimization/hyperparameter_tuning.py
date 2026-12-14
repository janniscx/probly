import argparse
import json
import math
import time

import torch
import torch.nn.functional as F
import torchvision
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize, Standardize
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition import LogExpectedImprovement
from botorch.optim import optimize_acqf
from botorch.utils.sampling import draw_sobol_samples
from gpytorch.mlls import ExactMarginalLogLikelihood

from probly.method import dropout
from probly.representer import representer
from probly.quantification import quantify
from probly.evaluation.ood import evaluate_ood

if __package__:
    from . import pytorch_training as training
else:
    import pytorch_training as training

dtype = torch.double
# Search space: [log10 lr, log10 weight_decay, dropout]
# SET BOUNDS HERE
bounds = torch.tensor([[-3.5, -6., 0.0],
                       [-0.5, -2., 0.5]], dtype=dtype)


def build_model(p, seed, device):
    """
    Build the model using the dropout function of probly to turn it uncertainty-aware
    """
    torch.manual_seed(seed)
    net = training.GarmentClassifier(dropout=0.0)
    model = dropout(net, p=p, predictor_type="logit_classifier")
    return model.to(device)


# ---------------------------------------------------------------------------
# Uncertainty quantification (probly representer)
# ---------------------------------------------------------------------------

def auroc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    """P(score of a random `pos` item > score of a random `neg` item); 0.5 = uninformative."""
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    ranks = torch.cat([pos, neg]).argsort().argsort().float() + 1
    return ((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))).item()


@torch.no_grad()
def epistemic(model, images, num_samples: int, chunk: int = 1000) -> torch.Tensor:
    """Per-image epistemic uncertainty from probly's representer (`num_samples` stochastic passes)."""
    rep = representer(model, num_samples=num_samples)
    return torch.cat([
        quantify(rep.represent(images[i:i + chunk])).epistemic.detach().float().flatten()
        for i in range(0, len(images), chunk)
    ])

def aleatoric(model, images, num_samples: int, chunk: int = 1000) -> torch.Tensor:
    rep = representer(model, num_samples=num_samples)
    return torch.cat([
        quantify(rep.represent(images[i:i + chunk])).aleatoric.detach().float().flatten()
        for i in range(0, len(images), chunk)
    ])


@torch.no_grad()
def mc_probs(model, images, num_samples: int, chunk: int = 1000) -> torch.Tensor:
    """MC-averaged class probabilities. train() keeps dropout on (this CNN has no batch-norm)."""
    model.train()
    return torch.cat([
        torch.stack([F.softmax(model(images[i:i + chunk]), dim=-1)
                     for _ in range(num_samples)]).mean(dim=0)
        for i in range(0, len(images), chunk)
    ])


def uncertainty_metrics(model, images, labels, *, num_samples: int):
    """Return (metrics dict, per-image epistemic uncertainty) for a trained MC-dropout model.

    error_auroc: how well epistemic uncertainty separates misclassified from correctly
    classified images (0.5 = useless, 1.0 = perfect). It needs only labelled data, so it
    can be computed on the validation split during tuning.
    """
    probs = mc_probs(model, images, num_samples)
    epi = epistemic(model, images, num_samples)
    ale = aleatoric(model, images, num_samples)
    correct = probs.argmax(dim=1) == labels
    nll = -probs.gather(1, labels.unsqueeze(1)).clamp_min(1e-12).log().mean().item()
    metrics = dict(
        mc_val_nll=nll,
        mc_val_accuracy=correct.float().mean().item(),
        val_epistemic=epi.mean().item(),
        val_aleatoric=ale.mean().item(),
        error_auroc=auroc(epi[~correct], epi[correct]),
    )
    return metrics, epi


def load_mnist_ood(device):
    """Fashion MNIST as an out-of-distribution set, preprocessed"""
    ds = torchvision.datasets.FashionMNIST(training.data_dir, train=False, download=True)
    return ds.data.float().div(255).sub(0.5).div(0.5).unsqueeze(1).to(device)


def final_uncertainty_report(model, data, device, *, num_samples: int = 50, size: int = 2000) -> dict:
    """Uncertainty on the untouched test set, plus OOD detection against MNIST."""
    x, y = data.test[0][:size], data.test[1][:size]
    metrics, epi_id, ale_id = uncertainty_metrics(model, x, y, num_samples=num_samples)
    epi_ood = epistemic(model, load_mnist_ood(device)[:size], num_samples)
    metrics['epistemic_ood_mean'] = epi_ood.mean().item()
    metrics['ood_auroc'] = auroc(epi_ood, epi_id)  # OOD images should be MORE uncertain
    print('Uncertainty on test set:')
    for k, v in metrics.items():
        print(f'  {k}: {v:.4f}')
    return metrics


# ---------------------------------------------------------------------------
# BO objective
# ---------------------------------------------------------------------------

def objective(x: torch.Tensor, data: training.FashionMNISTSplits, *, epochs: int,
              batch_size: int, seed: int, device: torch.device,
              uq_weight: float = 1.0, uq_samples: int = 20, uq_size: int = 2000
              ) -> tuple[float, dict]:
    """Train a fresh MC-dropout model; return (objective value, per-trial info).

    objective = -( validation_loss + uq_weight * (1 - error_auroc) )

    The second term rewards models whose epistemic uncertainty is higher on the images
    they get wrong. uq_weight=0 reproduces the original validation-loss-only objective.

    `seed` fixes weight init, dropout masks and batch order, so the same (x, seed)
    reproduces the same value; different seeds expose the objective's noise.
    Diverged runs (and runs worse than guessing) are scored as DIVERGED_LOSS.
    """
    lr, wd, p = 10 ** x[0].item(), 10 ** x[1].item(), x[2].item()
    model = build_model(p, seed, device)
    optimizer = training.setOptimizer(model, lr, momentum=0.9, weight_decay=wd)
    validation_loss = training.fit_model(
        model, data.train_loader(batch_size, seed), data.val_loader(), optimizer, epochs=epochs,
    )
    diverged = not math.isfinite(validation_loss)
    validation_loss = training.DIVERGED_LOSS if diverged else min(validation_loss, training.DIVERGED_LOSS)

    metrics = dict(mc_val_nll=None, mc_val_accuracy=None, val_epistemic=None, error_auroc=None)
    if not diverged:
        metrics, _ = uncertainty_metrics(model, data.val[0][:uq_size], data.val[1][:uq_size],
                                         num_samples=uq_samples)
    auc = metrics['error_auroc']
    if auc is None or not math.isfinite(auc):
        auc = 0.5

    y = -(validation_loss + uq_weight * (1.0 - auc))
    return y, dict(val_loss=validation_loss, **metrics)


def search(data: training.FashionMNISTSplits, *, initial_trials: int = 8, iterations: int = 25,
           trial_epochs: int = 2, batch_size: int = 128, seed: int = 0,
           uq_weight: float = 1.0, uq_samples: int = 20, uq_size: int = 2000,
           device: torch.device = torch.device('cpu')) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    """Run BO; return (all evaluated hyperparameters, their objective values, per-trial log)."""
    # Note: the GP/acquisition step is tiny and stays on CPU in double precision;
    # only the CNN training trials run on `device`.
    history: list[dict] = []

    def evaluate(x):
        trial = len(history) + 1
        trial_seed = seed * 10_000 + trial
        t0 = time.perf_counter()
        y, info = objective(x, data, epochs=trial_epochs, batch_size=batch_size,
                            seed=trial_seed, device=device, uq_weight=uq_weight,
                            uq_samples=uq_samples, uq_size=uq_size)
        dt = time.perf_counter() - t0
        record = dict(trial=trial, seed=trial_seed, lr=10 ** x[0].item(),
                      weight_decay=10 ** x[1].item(), dropout=x[2].item(),
                      objective=y, seconds=dt, **info)
        history.append(record)
        auc = record['error_auroc']
        auc_txt = 'n/a' if auc is None else f'{auc:.3f}'
        print(f"  trial {trial:3d}: lr={record['lr']:.2e} wd={record['weight_decay']:.2e} "
              f"dropout={record['dropout']:.2f} -> val_loss={record['val_loss']:.4f} "
              f"err_auroc={auc_txt} objective={y:.4f} ({dt:.1f}s)", flush=True)
        return y

    # 1. Initial design
    sobol_seed = seed
    hyperparameters = draw_sobol_samples(bounds, n=initial_trials, q=1, seed=sobol_seed).squeeze(1)
    train_Y = torch.tensor([[evaluate(x)] for x in hyperparameters], dtype=dtype)

    # 2. BO loop
    for _ in range(iterations):
        model = SingleTaskGP(
            hyperparameters, train_Y,
            input_transform=Normalize(d=bounds.shape[1], bounds=bounds),
            outcome_transform=Standardize(m=1),
        )
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))

        # TODO: Custom acquisition functions can be added here
        acq = LogExpectedImprovement(model, best_f=train_Y.max())
        candidate, _ = optimize_acqf(
            acq, bounds=bounds, q=1, num_restarts=10, raw_samples=256,
        )

        y_new = torch.tensor([[evaluate(candidate.squeeze(0))]], dtype=dtype)
        hyperparameters = torch.cat([hyperparameters, candidate])
        train_Y = torch.cat([train_Y, y_new])

    return hyperparameters, train_Y, history


def main():
    parser = argparse.ArgumentParser(description='Bayesian hyperparameter search for GarmentClassifier')
    parser.add_argument('--device', default='auto', help="'auto', 'cpu' or 'cuda' (ROCm GPU)")
    parser.add_argument('--initial-trials', type=int, default=8)
    parser.add_argument('--iterations', type=int, default=25)
    parser.add_argument('--trial-epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--train-subset', type=int, default=None,
                        help='use only this many training images per trial (default: all 50k)')
    parser.add_argument('--seed', type=int, default=0, help='base seed for Sobol design and trials')
    parser.add_argument('--uq-weight', type=float, default=1.0,
                        help='weight of the uncertainty-quality term in the objective (0 = validation loss only)')
    parser.add_argument('--uq-samples', type=int, default=20,
                        help='stochastic forward passes per trial for uncertainty estimation')
    parser.add_argument('--uq-size', type=int, default=2000,
                        help='number of validation images used for the per-trial uncertainty metrics')
    parser.add_argument('--final-uq-samples', type=int, default=50,
                        help='stochastic forward passes for the final test-set uncertainty report')
    parser.add_argument('--no-final-test', action='store_true',
                        help='skip retraining the best configuration and evaluating it on the test set')
    parser.add_argument('--output', help='write the per-trial history as JSON to this file')
    args = parser.parse_args()

    device = training.get_device(args.device)
    print(f'Using device: {device}' + (f' ({torch.cuda.get_device_name(device)})' if device.type == 'cuda' else ''))

    data = training.load_fashion_mnist(device, train_subset=args.train_subset)
    print(f'Train/validation/test sizes: {len(data.train[1])}/{len(data.val[1])}/{len(data.test[1])}')

    t0 = time.perf_counter()
    X, Y, history = search(data, initial_trials=args.initial_trials, iterations=args.iterations,
                           trial_epochs=args.trial_epochs, batch_size=args.batch_size,
                           seed=args.seed, uq_weight=args.uq_weight, uq_samples=args.uq_samples,
                           uq_size=args.uq_size, device=device)
    elapsed = time.perf_counter() - t0
    best_idx = Y.argmax().item()
    best = X[best_idx]
    print(f"Best (trial {best_idx + 1}): lr={10 ** best[0].item():.3e} wd={10 ** best[1].item():.3e} "
          f"dropout={best[2].item():.3f} val_loss={history[best_idx]['val_loss']:.4f} "
          f"objective={-Y[best_idx].item():.4f} (lower is better)")
    print(f'Total search time on {device}: {elapsed:.1f}s '
          f'({elapsed / len(history):.1f}s per trial incl. BO overhead)')

    result = dict(args=vars(args), device=str(device), search_seconds=elapsed,
                  bounds=bounds.tolist(), history=history)

    if not args.no_final_test:
        # Retrain the winner (same construction and seed as its BO trial) and report on the untouched test set.
        best_seed = history[best_idx]['seed']
        model = build_model(best[2].item(), best_seed, device)
        optimizer = training.setOptimizer(model, 10 ** best[0].item(), momentum=0.9,
                                          weight_decay=10 ** best[1].item())
        training.fit_model(model, data.train_loader(args.batch_size, best_seed),
                           data.val_loader(), optimizer, epochs=args.trial_epochs)
        test_loss, test_acc = training.evaluate(model, data.test_loader())
        print(f'Best configuration on test set: loss={test_loss:.4f} accuracy={test_acc:.2%}')
        result.update(test_loss=test_loss, test_accuracy=test_acc)
        result.update(uncertainty=final_uncertainty_report(
            model, data, device, num_samples=args.final_uq_samples))

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
