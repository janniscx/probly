"""
Example training loop, adapted from the PyTorch docs for use as a (fast) BO objective.
Src: https://docs.pytorch.org/tutorials/beginner/introyt/trainingyt.html

Differences to the tutorial:
- FashionMNIST is loaded once into tensors on the target device (CPU or GPU)
  instead of being fed through a DataLoader, which removes the per-batch CPU overhead.
- A validation split is carved out of the 60k training images; the official 10k
  test set is kept separate and only used for a final check.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
import torchvision

#Plotting and stuff
import matplotlib.pyplot as plt
import numpy as np

#Model
import torch.nn as nn
import torch.nn.functional as F


data_dir = Path(__file__).resolve().parents[1] / 'data'

# Class labels
classes = ('T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
           'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle Boot')

# Cross-entropy of a uniform guess over 10 classes. Used as the objective value for
# runs that diverge (NaN/inf) or end up no better than guessing.
DIVERGED_LOSS = math.log(len(classes))
print("DIVERGED_LOSS", DIVERGED_LOSS)

def get_device(name: str = 'auto') -> torch.device:
    """Resolve 'auto', 'cpu' or 'cuda'. On ROCm builds the AMD GPU is exposed as 'cuda'."""
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    if name.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('GPU requested but torch.cuda (ROCm/HIP) is not available')
    return torch.device(name)


def _model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class TensorLoader:
    """Minimal DataLoader replacement that yields minibatches from in-memory tensors."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor, batch_size: int,
                 shuffle: bool, seed: int = 0):
        self.images, self.labels = images, labels
        self.batch_size, self.shuffle = batch_size, shuffle
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return math.ceil(len(self.labels) / self.batch_size)

    def __iter__(self):
        n = len(self.labels)
        if self.shuffle:
            order = torch.randperm(n, generator=self.generator).to(self.labels.device)
        else:
            order = torch.arange(n, device=self.labels.device)
        for start in range(0, n, self.batch_size):
            idx = order[start:start + self.batch_size]
            yield self.images[idx], self.labels[idx]

    @property
    def dataset_size(self) -> int:
        return len(self.labels)


@dataclass
class FashionMNISTSplits:
    train: tuple[torch.Tensor, torch.Tensor]
    val: tuple[torch.Tensor, torch.Tensor]
    test: tuple[torch.Tensor, torch.Tensor]

    def train_loader(self, batch_size: int, seed: int) -> TensorLoader:
        return TensorLoader(*self.train, batch_size=batch_size, shuffle=True, seed=seed)

    def val_loader(self, batch_size: int = 1000) -> TensorLoader:
        return TensorLoader(*self.val, batch_size=batch_size, shuffle=False)

    def test_loader(self, batch_size: int = 1000) -> TensorLoader:
        return TensorLoader(*self.test, batch_size=batch_size, shuffle=False)


def _to_tensors(dataset, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    # Same preprocessing as the tutorial: scale to [0, 1], then normalize with mean/std 0.5
    images = dataset.data.to(torch.float32).div_(255).sub_(0.5).div_(0.5).unsqueeze(1)
    return images.to(device), dataset.targets.to(device)


def load_fashion_mnist(device: torch.device, *, val_size: int = 10_000,
                       train_subset: int | None = None, split_seed: int = 0) -> FashionMNISTSplits:
    """Load FashionMNIST onto `device` with a fixed train/validation split.

    The split is determined by `split_seed` only, so every BO trial sees exactly the
    same training and validation images. `train_subset` optionally shrinks the
    training part to speed up each evaluation.
    """
    full_train = torchvision.datasets.FashionMNIST(data_dir, train=True, download=True)
    test = torchvision.datasets.FashionMNIST(data_dir, train=False, download=True)

    images, labels = _to_tensors(full_train, device)
    perm = torch.randperm(len(labels), generator=torch.Generator().manual_seed(split_seed)).to(device)
    val_idx, train_idx = perm[:val_size], perm[val_size:]
    if train_subset is not None:
        train_idx = train_idx[:train_subset]

    return FashionMNISTSplits(
        train=(images[train_idx], labels[train_idx]),
        val=(images[val_idx], labels[val_idx]),
        test=_to_tensors(test, device),
    )


def validateDataset(training_loader):
    # Helper function for inline image display
    def matplotlib_imshow(img, one_channel=False):
        if one_channel:
            img = img.mean(dim=0)
        img = img / 2 + 0.5  # unnormalize
        npimg = img.numpy()
        if one_channel:
            plt.imshow(npimg, cmap="Greys")
        else:
            plt.imshow(np.transpose(npimg, (1, 2, 0)))

    images, labels = next(iter(training_loader))
    images, labels = images[:4].cpu(), labels[:4].cpu()

    # Create a grid from the images and show them
    img_grid = torchvision.utils.make_grid(images)
    matplotlib_imshow(img_grid, one_channel=True)
    print('  '.join(classes[labels[j]] for j in range(4)))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class GarmentClassifier(nn.Module):
    def __init__(self, dropout: float = 0.0):

        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.dropout = nn.Dropout(dropout)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
            x = self.pool(F.relu(self.conv1(x)))
            x = self.pool(F.relu(self.conv2(x)))
            x = x.view(-1, 16 * 4 * 4)
            x = F.relu(self.fc1(x))
            x = self.dropout(F.relu(self.fc2(x)))
            x = self.fc3(x)
            return x


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

class TrainingWriter(Protocol):
    def write(self, event: str, step: int, **metrics: float) -> None:
        """Record progress at a one-based global batch step or epoch number."""
        ...


class TerminalWriter:
    def write(self, event: str, step: int, **metrics: float) -> None:
        label = f'{event.replace("_", " ")} {step}'
        details = ' '.join(f'{name}={value:.6g}' for name, value in metrics.items())
        print(f'{label}: {details}' if details else label)


#Optimizer
def setOptimizer(model, lr, momentum, weight_decay=0.0):
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)


def train_one_epoch(epoch_index, model, training_loader, optimizer, loss_fn,
                    writer: TrainingWriter | None = None, log_every: int = 100) -> float:
    """Train for one epoch and return the mean training loss (NaN/inf if it diverged)."""
    device = _model_device(model)
    # Accumulate on the model's device so we don't force a host sync every batch
    epoch_loss = torch.zeros((), device=device)
    window_loss = torch.zeros((), device=device)

    for i, (inputs, labels) in enumerate(training_loader):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Zero your gradients for every batch!
        optimizer.zero_grad()

        # Make predictions for this batch
        outputs = model(inputs)

        # Compute the loss and its gradients
        loss = loss_fn(outputs, labels)
        loss.backward()

        # Adjust learning weights
        optimizer.step()

        # Gather data and report
        epoch_loss += loss.detach()
        window_loss += loss.detach()
        if writer is not None and i % log_every == log_every - 1:
            step = epoch_index * len(training_loader) + i + 1
            writer.write('batch', step, train_loss=window_loss.item() / log_every)
            window_loss.zero_()

    return epoch_loss.item() / len(training_loader)


@torch.no_grad()
def evaluate(model, loader) -> tuple[float, float]:
    """Return (mean cross-entropy loss, accuracy) of `model` on `loader`."""
    device = _model_device(model)
    model.eval()
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    n = 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        total_loss += F.cross_entropy(outputs, labels, reduction='sum')
        correct += (outputs.argmax(dim=1) == labels).sum()
        n += len(labels)
    return total_loss.item() / n, correct.item() / n


def fit_model(model, training_loader, validation_loader, optimizer, *,
              epochs: int, writer: TrainingWriter | None = None) -> float:
    """Train a model and return the lowest validation loss observed.

    Returns ``inf`` if training diverges (non-finite loss); training is stopped early then.
    """
    if epochs < 1:
        raise ValueError('epochs must be at least 1')

    loss_fn = torch.nn.CrossEntropyLoss()
    best_vloss = float('inf')

    for epoch_index in range(epochs):
        epoch_number = epoch_index + 1
        if writer is not None:
            writer.write('epoch_start', epoch_number)

        # Make sure gradient tracking is on, and do a pass over the data
        model.train(True)
        avg_loss = train_one_epoch(epoch_index, model, training_loader, optimizer, loss_fn, writer)
        avg_vloss, vacc = evaluate(model, validation_loader)

        if writer is not None:
            writer.write('epoch_end', epoch_number, train_loss=avg_loss,
                         validation_loss=avg_vloss, validation_accuracy=vacc)

        if not (math.isfinite(avg_loss) and math.isfinite(avg_vloss)):
            return float('inf')
        best_vloss = min(best_vloss, avg_vloss)

    return best_vloss


def train(writer: TrainingWriter | None = None, epochs: int = 5, device: str = 'auto',
          batch_size: int = 128, lr: float = 0.01, seed: int = 0):
    """Train the example model, optionally reporting progress through a writer."""
    device = get_device(device)
    print(f'Using device: {device}')
    torch.manual_seed(seed)
    data = load_fashion_mnist(device)
    print(f'Train/validation/test sizes: {len(data.train[1])}/{len(data.val[1])}/{len(data.test[1])}')

    model = GarmentClassifier().to(device)
    optimizer = setOptimizer(model, lr, .9)
    fit_model(model, data.train_loader(batch_size, seed), data.val_loader(), optimizer,
              epochs=epochs, writer=writer)
    test_loss, test_acc = evaluate(model, data.test_loader())
    print(f'Test loss {test_loss:.4f}, test accuracy {test_acc:.2%}')
    return model


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='auto', help="'auto', 'cpu' or 'cuda'")
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.01)
    args = parser.parse_args()
    train(writer=TerminalWriter(), epochs=args.epochs, device=args.device,
          batch_size=args.batch_size, lr=args.lr)
