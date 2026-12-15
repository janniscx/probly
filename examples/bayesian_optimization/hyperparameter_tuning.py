"""
Bayesian hyperparameter search for GarmentClassifier with MC dropout (probly).

How uncertainty is used in the loop
-----------------------------------
1. After every trial the trained model is analysed with probly's representer:
   epistemic AND aleatoric uncertainty per validation image.
2. Objective of a trial (a single number for the GP):
       -( validation_loss + uq_weight * (1 - error_auroc_epistemic) )
   error_auroc_epistemic = how well epistemic uncertainty separates wrong from
   correct predictions (computed with probly's evaluate_ood).
3. Choosing the next trial: for every uncertainty type with a non-zero weight, an extra
   GP learns "hyperparameters -> mean uncertainty". The next starting point maximises
       EI(x)^1  *  epistemic(x)^EPISTEMIC_WEIGHT  *  aleatoric(x)^ALEATORIC_WEIGHT
   (computed as a sum of logs). The predicted score (expected improvement) always has
   weight 1.0. For each uncertainty type:
       weight > 0  rewards it,   weight < 0  penalizes it,   weight == 0  ignores it.
"""
import argparse
import json
import math
import time

import torch
import torch.nn.functional as F
import torchvision
from botorch.acquisition import AcquisitionFunction, LogExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize, Standardize
from botorch.optim import optimize_acqf
from botorch.utils.sampling import draw_sobol_samples
from botorch.utils.transforms import t_batch_mode_transform
from gpytorch.mlls import ExactMarginalLogLikelihood

from probly.evaluation.ood import evaluate_ood
from probly.method import dropout
from probly.quantification import quantify
from probly.representer import representer

if __package__:
    from . import pytorch_training as training
else:
    import pytorch_training as training

dtype = torch.double
# Search space: [log10 lr, log10 weight_decay, dropout]
# SET BOUNDS HERE
bounds = torch.tensor([[-3.5, -6., 0.0],
                       [-0.5, -2., 0.5]], dtype=dtype)

# Influence of the PREDICTED uncertainty on the choice of the next trial (defaults; the
# command-line flags --epistemic-weight / --aleatoric-weight override them).
#   weight > 0: uncertainty is rewarded    weight < 0: uncertainty is penalized
#   weight = 0: uncertainty is ignored     (the predicted score always has weight 1.0)
EPISTEMIC_WEIGHT = -0.5
ALEATORIC_WEIGHT = 0.0

METRIC_NAMES = ('mc_nll', 'mc_accuracy', 'mean_epistemic', 'mean_aleatoric',
                'error_auroc_epistemic', 'error_auroc_aleatoric')


# ===========================================================================
# 1. Model
# ===========================================================================

def build_model(p, seed, device):
    """Build the model using the dropout function of probly to turn it uncertainty-aware."""
    torch.manual_seed(seed)
    net = training.GarmentClassifier(dropout=0.0)
    model = dropout(net, p=p, predictor_type="logit_classifier")
    return model.to(device)


# ===========================================================================
# 2. Uncertainty quantification (probly)
# ===========================================================================

@torch.no_grad()
def mc_probs(model, images, num_samples, chunk=1000):
    """MC-averaged class probabilities. train() keeps dropout on (this CNN has no batch-norm)."""
    model.train()
    return torch.cat([
        torch.stack([F.softmax(model(images[i:i + chunk]), dim=-1)
                     for _ in range(num_samples)]).mean(dim=0)
        for i in range(0, len(images), chunk)
    ])


@torch.no_grad()
def uncertainties(model, images, num_samples, chunk=1000):
    """Per-image (epistemic, aleatoric) uncertainty from probly's representer, as CPU tensors."""
    rep = representer(model, num_samples=num_samples)
    epistemic, aleatoric = [], []
    for i in range(0, len(images), chunk):
        q = quantify(rep.represent(images[i:i + chunk]))
        epistemic.append(q.epistemic.detach().float().flatten().cpu())
        aleatoric.append(q.aleatoric.detach().float().flatten().cpu())
    return torch.cat(epistemic), torch.cat(aleatoric)


def separation_auroc(scores_low, scores_high):
    """AUROC (probly's evaluate_ood) for telling `scores_high` apart from `scores_low`.

    Used in two ways:  correct vs. wrong predictions,  in-distribution vs. OOD images.
    1.0 = the second group is always more uncertain, 0.5 = no information.
    """
    if len(scores_low) == 0 or len(scores_high) == 0:
        return None
    return evaluate_ood(scores_low.numpy(), scores_high.numpy())['auroc']


def uncertainty_metrics(model, images, labels, *, num_samples):
    """Predictive quality and uncertainty quality of a trained MC-dropout model.

    Returns (metrics dict, per-image epistemic, per-image aleatoric).
    """
    probs = mc_probs(model, images, num_samples)
    epistemic, aleatoric = uncertainties(model, images, num_samples)
    correct = (probs.argmax(dim=1) == labels).cpu()
    nll = -probs.gather(1, labels.unsqueeze(1)).clamp_min(1e-12).log().mean().item()
    metrics = dict(
        mc_nll=nll,
        mc_accuracy=correct.float().mean().item(),
        mean_epistemic=epistemic.mean().item(),
        mean_aleatoric=aleatoric.mean().item(),
        error_auroc_epistemic=separation_auroc(epistemic[correct], epistemic[~correct]),
        error_auroc_aleatoric=separation_auroc(aleatoric[correct], aleatoric[~correct]),
    )
    return metrics, epistemic, aleatoric


def load_mnist_ood(device):
    """MNIST digits as an out-of-distribution set, preprocessed like FashionMNIST."""
    ds = torchvision.datasets.MNIST(training.data_dir, train=False, download=True)
    return ds.data.float().div(255).sub(0.5).div(0.5).unsqueeze(1).to(device)


def final_uncertainty_report(model, data, device, *, num_samples=50, size=2000):
    """Uncertainty on the untouched test set, plus OOD detection against MNIST."""
    images, labels = data.test[0][:size], data.test[1][:size]
    metrics, epi_id, ale_id = uncertainty_metrics(model, images, labels, num_samples=num_samples)
    epi_ood, ale_ood = uncertainties(model, load_mnist_ood(device)[:size], num_samples)
    metrics.update(
        mean_epistemic_ood=epi_ood.mean().item(),
        mean_aleatoric_ood=ale_ood.mean().item(),
        ood_auroc_epistemic=separation_auroc(epi_id, epi_ood),
        ood_auroc_aleatoric=separation_auroc(ale_id, ale_ood),
    )
    print('Uncertainty on test set (FashionMNIST) vs. OOD (MNIST):')
    for name, value in metrics.items():
        print(f'  {name}: {value:.4f}' if value is not None else f'  {name}: n/a')
    return metrics


# ===========================================================================
# 3. Objective of one trial
# ===========================================================================

def objective(x: torch.Tensor, data: training.FashionMNISTSplits, *, epochs: int,
              batch_size: int, seed: int, device: torch.device,
              uq_weight: float = 1.0, uq_samples: int = 20, uq_size: int = 2000
              ) -> tuple[float, dict]:
    """Train a fresh MC-dropout model; return (objective value, per-trial info).

    objective = -( validation_loss + uq_weight * (1 - error_auroc_epistemic) )

    `seed` fixes weight init, dropout masks and batch order, so the same (x, seed)
    reproduces the same value. Diverged runs (and runs worse than guessing) are scored
    as DIVERGED_LOSS and get no uncertainty metrics.
    """
    lr, wd, p = 10 ** x[0].item(), 10 ** x[1].item(), x[2].item()
    model = build_model(p, seed, device)
    optimizer = training.setOptimizer(model, lr, momentum=0.9, weight_decay=wd)
    validation_loss = training.fit_model(
        model, data.train_loader(batch_size, seed), data.val_loader(), optimizer, epochs=epochs,
    )
    diverged = not math.isfinite(validation_loss)
    validation_loss = training.DIVERGED_LOSS if diverged else min(validation_loss, training.DIVERGED_LOSS)

    metrics = dict.fromkeys(METRIC_NAMES)  # all None unless the model trained fine
    if not diverged:
        metrics, _, _ = uncertainty_metrics(model, data.val[0][:uq_size], data.val[1][:uq_size],
                                            num_samples=uq_samples)

    auroc = metrics['error_auroc_epistemic']
    if auroc is None or not math.isfinite(auroc):
        auroc = 0.5  # "uncertainty tells us nothing"

    y = -(validation_loss + uq_weight * (1.0 - auroc))
    return y, dict(val_loss=validation_loss, **metrics)


# ===========================================================================
# 4. Choosing the next trial
# ===========================================================================

class UncertaintyWeightedLogEI(AcquisitionFunction):
    """log EI(x) + sum over uncertainty types of: weight * predicted_log_uncertainty(x).

    This is the log of   EI(x)^1 * epistemic(x)^w_epistemic * aleatoric(x)^w_aleatoric :
      weight > 0 -> the uncertainty is rewarded   (higher predicted value is better)
      weight < 0 -> the uncertainty is penalized  (lower predicted value is better)
      weight = 0 -> no term at all (such types are never passed in, i.e. fully ignored)
    The score (expected improvement) has exponent 1.0, so an uncertainty with weight 1.0
    enters the decision with the same exponent as the score.
    """

    def __init__(self, log_ei, terms):
        """terms: list of (GP predicting log-uncertainty, weight) pairs."""
        super().__init__(model=log_ei.model)
        self.log_ei = log_ei
        self.terms = terms

    @t_batch_mode_transform(expected_q=1)
    def forward(self, X):
        value = self.log_ei(X)
        for gp, weight in self.terms:
            value = value + weight * gp.posterior(X).mean.squeeze(-1).squeeze(-1)
        return value


def fit_gp(X, Y):
    gp = SingleTaskGP(X, Y,
                      input_transform=Normalize(d=bounds.shape[1], bounds=bounds),
                      outcome_transform=Standardize(m=1))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
    return gp


def next_candidate(hyperparameters, train_Y, history, uncertainty_weights=None, min_points=5):
    """Fit the GP(s) on all trials so far and return the next hyperparameters to try.

    uncertainty_weights maps a history field ('mean_epistemic', 'mean_aleatoric') to its weight.
    Weight 0 (or a missing entry) means that uncertainty is ignored: no GP is even fitted for it.
    """
    # Score term: expected improvement of the predicted score (always weight 1.0)
    acq = LogExpectedImprovement(fit_gp(hyperparameters, train_Y), best_f=train_Y.max())

    # Uncertainty terms: one GP per type, hyperparameters -> log(mean uncertainty),
    # fitted only on trials that trained fine (diverged trials have no uncertainty value)
    terms = []
    for key, weight in (uncertainty_weights or {}).items():
        if weight == 0:
            continue
        ok = [i for i, r in enumerate(history) if r[key] is not None]
        if len(ok) < min_points:
            print(f'  (only {len(ok)} usable trials to model {key}; ignored in this iteration)')
            continue
        log_uncertainty = torch.tensor(
            [[math.log(max(history[i][key], 1e-6))] for i in ok], dtype=dtype)
        terms.append((fit_gp(hyperparameters[ok], log_uncertainty), weight))

    if terms:
        acq = UncertaintyWeightedLogEI(acq, terms)

    candidate, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=10, raw_samples=256)
    return candidate


# ===========================================================================
# 5. Search loop
# ===========================================================================

def search(data: training.FashionMNISTSplits, *, initial_trials: int = 8, iterations: int = 25,
           trial_epochs: int = 2, batch_size: int = 128, seed: int = 0,
           uq_weight: float = 1.0, uq_samples: int = 20, uq_size: int = 2000,
           uncertainty_weights: dict | None = None,
           device: torch.device = torch.device('cpu')) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    """Run BO; return (all evaluated hyperparameters, their objective values, per-trial log)."""
    # Note: the GPs/acquisition step is tiny and stays on CPU in double precision;
    # only the CNN training trials run on `device`.
    history: list[dict] = []  # history[i] belongs to row i of `hyperparameters`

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

        def fmt(v):
            return 'n/a' if v is None else f'{v:.3f}'
        print(f"  trial {trial:3d}: lr={record['lr']:.2e} wd={record['weight_decay']:.2e} "
              f"dropout={record['dropout']:.2f} -> val_loss={record['val_loss']:.4f} "
              f"epistemic={fmt(record['mean_epistemic'])} aleatoric={fmt(record['mean_aleatoric'])} "
              f"err_auroc(epi/ale)={fmt(record['error_auroc_epistemic'])}/"
              f"{fmt(record['error_auroc_aleatoric'])} objective={y:.4f} ({dt:.1f}s)", flush=True)
        return y

    # 1. Initial design
    hyperparameters = draw_sobol_samples(bounds, n=initial_trials, q=1, seed=seed).squeeze(1)
    train_Y = torch.tensor([[evaluate(x)] for x in hyperparameters], dtype=dtype)

    # 2. BO loop
    for _ in range(iterations):
        candidate = next_candidate(hyperparameters, train_Y, history, uncertainty_weights)
        y_new = torch.tensor([[evaluate(candidate.squeeze(0))]], dtype=dtype)
        hyperparameters = torch.cat([hyperparameters, candidate])
        train_Y = torch.cat([train_Y, y_new])

    return hyperparameters, train_Y, history


# ===========================================================================
# 6. Command line entry point
# ===========================================================================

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
                        help='weight of the (1 - error AUROC) term in the objective (0 = validation loss only)')
    parser.add_argument('--epistemic-weight', type=float, default=EPISTEMIC_WEIGHT,
                        help='weight of predicted epistemic uncertainty when choosing the next trial: '
                             '>0 rewards it, <0 penalizes it, 0 ignores it (predicted score has weight 1.0). '
                             'Negative values: use --epistemic-weight=-0.5')
    parser.add_argument('--aleatoric-weight', type=float, default=ALEATORIC_WEIGHT,
                        help='same for predicted aleatoric uncertainty')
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
                           uq_size=args.uq_size, device=device,
                           uncertainty_weights=dict(mean_epistemic=args.epistemic_weight,
                                                    mean_aleatoric=args.aleatoric_weight))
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
        # Retrain the winner (same construction and seed as its BO trial); test set is used only here.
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
