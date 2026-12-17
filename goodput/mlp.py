"""Feed-forward network in PyTorch from nn.Linear layers with ReLU, trained from scratch with Adam, MSE and early stopping."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch
from torch import nn

import config


class FeedForward(nn.Module):
    """Fully connected network: nn.Linear then ReLU for each hidden layer, one nn.Linear output (lecture 4.3 pattern)."""

    def __init__(self, n_features: int, hidden_sizes: Sequence[int] = config.HIDDEN_SIZES, seed: int = config.SEED) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):  # seed the weight draw without touching the global generator
            torch.manual_seed(seed)
            widths = [n_features, *hidden_sizes]
            self.hidden = nn.ModuleList([nn.Linear(widths[i], widths[i + 1]) for i in range(len(hidden_sizes))])
            self.output = nn.Linear(widths[-1], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predicted goodput for each row of x."""
        for layer in self.hidden:
            x = torch.relu(layer(x))
        return self.output(x).squeeze(-1)


@dataclass
class TrainingHistory:
    """Losses per epoch and where early stopping chose the weights."""
    train_loss: list[float] = field(default_factory=list)
    validation_loss: list[float] = field(default_factory=list)
    best_epoch: int = 0  # 1-based epoch whose weights were restored
    epochs_run: int = 0


def _to_tensor(array: np.ndarray) -> torch.Tensor:
    """float32 tensor from a NumPy array."""
    return torch.as_tensor(np.asarray(array), dtype=torch.float32)


def train_network(
    model: FeedForward,
    train_features: np.ndarray,
    train_targets: np.ndarray,
    validation_features: np.ndarray,
    validation_targets: np.ndarray,
    learning_rate: float = config.LEARNING_RATE,
    batch_size: int = config.BATCH_SIZE,
    max_epochs: int = config.MAX_EPOCHS,
    patience: int = config.PATIENCE,
    seed: int = config.SEED,
) -> TrainingHistory:
    """Mini-batch Adam on MSE; stop after `patience` epochs without a better validation loss and restore the best weights."""
    x_train, y_train = _to_tensor(train_features), _to_tensor(train_targets)
    x_val, y_val = _to_tensor(validation_features), _to_tensor(validation_targets)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    shuffler = torch.Generator().manual_seed(seed)  # own generator, so batch order is reproducible and global state is untouched
    history = TrainingHistory()
    best_loss, best_state, waited = float("inf"), copy.deepcopy(model.state_dict()), 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=shuffler)
        total = 0.0
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(x_train[batch]), y_train[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)  # weight by batch size so a short last batch does not skew the mean
        model.eval()
        with torch.no_grad():
            validation_loss = loss_fn(model(x_val), y_val).item()
        history.train_loss.append(total / len(x_train))
        history.validation_loss.append(validation_loss)
        history.epochs_run = epoch
        if validation_loss < best_loss:
            best_loss, best_state, waited = validation_loss, copy.deepcopy(model.state_dict()), 0
            history.best_epoch = epoch
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)  # early stopping returns the best epoch, not the last
    return history


def predict_network(model: FeedForward, features: np.ndarray) -> np.ndarray:
    """Predictions as a NumPy array."""
    model.eval()
    with torch.no_grad():
        return model(_to_tensor(features)).numpy().astype(np.float64)
