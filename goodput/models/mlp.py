"""Feed-forward network in PyTorch from nn.Linear layers with ReLU, trained from scratch with Adam, MSE and early stopping."""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

import config

CHECKPOINT_DIR = config.RESULTS_DIR / "checkpoints"  # best weights during training; results/ is git-ignored


class FeedForward(nn.Module):
    """Fully connected network: nn.Linear then ReLU for each hidden layer, one nn.Linear output."""

    def __init__(self, n_features, hidden_sizes=config.HIDDEN_SIZES, seed=config.SEED):
        """seed torch, then draw the weights of every layer"""
        super().__init__()
        torch.manual_seed(seed)  # outside the course; seeded just before the draw, so one seed always gives the same weights
        widths = [n_features, *hidden_sizes]
        self.hidden = nn.ModuleList([nn.Linear(widths[i], widths[i + 1]) for i in range(len(hidden_sizes))])  # nn.ModuleList is outside the course; it holds a variable number of hidden layers
        self.output = nn.Linear(widths[-1], 1)

    def forward(self, x):
        """predicted goodput for each row of x"""
        for layer in self.hidden:
            x = F.relu(layer(x))
        return self.output(x).squeeze(-1)


@dataclass
class TrainingHistory:
    """Losses per epoch and where early stopping chose the weights."""
    train_loss: list[float] = field(default_factory=list)
    validation_loss: list[float] = field(default_factory=list)
    best_epoch: int = 0  # 1-based epoch whose weights were restored
    epochs_run: int = 0


def _to_tensor(array):
    """float32 tensor from a numpy array"""
    # torch.from_numpy is outside the course; it avoids copying the array
    return torch.from_numpy(np.asarray(array, dtype=np.float32))


class WindowData(Dataset):
    """features and targets of the windows as float32 tensors, one sample per window"""

    def __init__(self, x, y):
        """keep the inputs and targets as tensors"""
        self.x = torch.from_numpy(np.asarray(x, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.float32))

    def __len__(self):
        """number of windows"""
        return len(self.x)

    def __getitem__(self, i):
        """features and target of window i"""
        return self.x[i], self.y[i]


def train_network(model, train_x, train_y, val_x, val_y, learning_rate=config.LEARNING_RATE, batch_size=config.BATCH_SIZE,
                  max_epochs=config.MAX_EPOCHS, patience=config.PATIENCE, seed=config.SEED, path=None):
    """mini-batch adam on mse from a dataloader; stop after patience epochs without a better validation loss and restore the best weights"""
    temporary = path is None
    if temporary:  # a file of its own for each run, so two runs with one seed cannot overwrite each other's weights
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(dir=CHECKPOINT_DIR, prefix="best_seed{}_".format(seed), suffix=".pt")
        os.close(handle)
        path = name
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    train = WindowData(train_x, train_y)
    val = WindowData(val_x, val_y)
    torch.manual_seed(seed)  # outside the course; the batch order of every epoch follows from this seed, so one seed always gives the same training
    loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    history = TrainingHistory()
    best_loss, waited = float("inf"), 0
    try:
        torch.save(model.state_dict(), path)  # the starting weights, in case no epoch ever improves
        for epoch in range(1, max_epochs + 1):
            model.train()
            total = 0.0
            for x, y in loader:  # one shuffled mini-batch at a time
                optimizer.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(x)  # item() is outside the course; weight by batch size so a short last batch does not skew the mean
            model.eval()
            with torch.no_grad():
                validation_loss = loss_fn(model(val.x), val.y).item()
            history.train_loss.append(total / len(train))
            history.validation_loss.append(validation_loss)
            history.epochs_run = epoch
            if validation_loss < best_loss:
                best_loss, waited = validation_loss, 0
                torch.save(model.state_dict(), path)  # the best weights so far go to disk
                history.best_epoch = epoch
            else:
                waited += 1
                if waited >= patience:
                    break
        model.load_state_dict(torch.load(path))  # early stopping returns the best epoch, not the last
    finally:
        if temporary:
            path.unlink()  # the weights are in the model now
    return history


def predict_network(model: FeedForward, features: np.ndarray) -> np.ndarray:
    """Predictions as a NumPy array."""
    model.eval()
    with torch.no_grad():
        return model(_to_tensor(features)).numpy().astype(np.float64)  # tensor.numpy() is outside the course
