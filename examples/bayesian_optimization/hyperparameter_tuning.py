import argparse
import json
import math
import time

import torch
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize, Standardize
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition import LogExpectedImprovement
from botorch.optim import optimize_acqf
from botorch.utils.sampling import draw_sobol_samples
from gpytorch.mlls import ExactMarginalLogLikelihood

from probly.method import dropout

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
    torch.manual_seed(seed)
    net = training.GarmentClassifier(dropout=0.0)
    model = dropout(net, p=p, predictor_type="logit_classifier")
    return model.to(device)

def objective(x: torch.Tensor, data: training.FashionMNISTSplits, *, epochs: int,
              batch_size: int, seed: int, device: torch.device) -> float:
    """Train a fresh model and return its negated best validation loss.

    `seed` fixes weight init, dropout masks and batch order, so the same (x, seed)
    reproduces the same value; different seeds expose the objective's noise.
    Diverged runs (and runs worse than guessing) are scored as DIVERGED_LOSS.
    """
    lr, wd, p = 10 ** x[0].item(), 10 ** x[1].item(), x[2].item()
    torch.manual_seed(seed)
    model = build_model(p,seed, device)
    optimizer = training.setOptimizer(model, lr, momentum=0.9, weight_decay=wd)
    validation_loss = training.fit_model(
        model, data.train_loader(batch_size, seed), data.val_loader(), optimizer, epochs=epochs,
    )
    if not math.isfinite(validation_loss):
        validation_loss = training.DIVERGED_LOSS
    return -min(validation_loss, training.DIVERGED_LOSS)


def search(data: training.FashionMNISTSplits, *, initial_trials: int = 8, iterations: int = 25,
           trial_epochs: int = 2, batch_size: int = 128, seed: int = 0,
           device: torch.device = torch.device('cpu')) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    """Run BO; return (all evaluated hyperparameters, their objective values, per-trial log)."""
    # Note: the GP/acquisition step is tiny and stays on CPU in double precision;
    # only the CNN training trials run on `device`.
    history: list[dict] = []

    def evaluate(x):
        trial = len(history) + 1
        trial_seed = seed * 10_000 + trial
        t0 = time.perf_counter()
        y = objective(x, data, epochs=trial_epochs, batch_size=batch_size,
                      seed=trial_seed, device=device)
        dt = time.perf_counter() - t0
        record = dict(trial=trial, seed=trial_seed, lr=10 ** x[0].item(),
                      weight_decay=10 ** x[1].item(), dropout=x[2].item(),
                      val_loss=-y, seconds=dt)
        history.append(record)
        print(f"  trial {trial:3d}: lr={record['lr']:.2e} wd={record['weight_decay']:.2e} "
              f"dropout={record['dropout']:.2f} -> val_loss={-y:.4f} ({dt:.1f}s)", flush=True)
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
                           seed=args.seed, device=device)
    elapsed = time.perf_counter() - t0
    best_idx = Y.argmax().item()
    best = X[best_idx]
    print(f"Best (trial {best_idx + 1}): lr={10 ** best[0].item():.3e} wd={10 ** best[1].item():.3e} "
          f"dropout={best[2].item():.3f} val_loss={-Y[best_idx].item():.4f}")
    print(f'Total search time on {device}: {elapsed:.1f}s '
          f'({elapsed / len(history):.1f}s per trial incl. BO overhead)')

    result = dict(args=vars(args), device=str(device), search_seconds=elapsed,
                  bounds=bounds.tolist(), history=history)

    if not args.no_final_test:
        # Retrain the winner with its original seed and report on the untouched test set.
        torch.manual_seed(history[best_idx]['seed'])
        model = training.GarmentClassifier(dropout=best[2].item()).to(device)
        optimizer = training.setOptimizer(model, 10 ** best[0].item(), momentum=0.9,
                                          weight_decay=10 ** best[1].item())
        training.fit_model(model, data.train_loader(args.batch_size, history[best_idx]['seed']),
                           data.val_loader(), optimizer, epochs=args.trial_epochs)
        test_loss, test_acc = training.evaluate(model, data.test_loader())
        print(f'Best configuration on test set: loss={test_loss:.4f} accuracy={test_acc:.2%}')
        result.update(test_loss=test_loss, test_accuracy=test_acc)

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
