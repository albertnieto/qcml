# Copyright 2026 Albert Nieto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Mini-batch training of a PyTorch classifier."""

from __future__ import annotations

import logging

import numpy as np
import torch
from torch import nn

logger = logging.getLogger(__name__)


def _optimizer(name, parameters, lr):
    if name == "adam":
        return torch.optim.Adam(parameters, lr=lr)
    if name == "schedulefree":
        try:
            import schedulefree
        except ImportError as error:
            raise ImportError(
                'optimizer="schedulefree" needs: pip install "qcml[nn]"'
            ) from error
        return schedulefree.AdamWScheduleFree(parameters, lr=lr)
    raise ValueError(f"optimizer must be 'schedulefree' or 'adam', got {name!r}.")


def _set_mode(network, optimizer, training):
    network.train(training)
    # Schedule-free optimisers swap their weights between training and evaluation.
    mode = getattr(optimizer, "train" if training else "eval", None)
    if mode is not None:
        mode()


def evaluate(network, X, y, batch_size=64):
    """Mean cross-entropy and accuracy of ``network`` on tensors ``X``, ``y``."""
    with torch.no_grad():
        logits = torch.cat([network(part) for part in X.split(batch_size)])
    loss = nn.functional.cross_entropy(logits, y).item()
    return loss, (logits.argmax(1) == y).float().mean().item()


def train_network(
    network,
    X,
    y,
    X_val=None,
    y_val=None,
    epochs=30,
    batch_size=16,
    lr=0.01,
    optimizer="schedulefree",
    patience=10,
    random_state=42,
    device="cpu",
):
    """Train ``network`` with cross-entropy.

    Args:
        X, y: Training images and integer classes ``0 .. n_classes - 1``.
        X_val, y_val: Optional validation data. With it, training stops after
            ``patience`` epochs without a lower validation loss (``None``: never).
        random_state: Seed of the batch order.

    Returns:
        One dict per epoch: ``epoch``, ``train_loss``, ``train_accuracy`` and,
        with validation data, ``val_loss`` and ``val_accuracy``.
    """
    network.to(device)
    X = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=device)
    y = torch.as_tensor(np.asarray(y), dtype=torch.long, device=device)
    validate = X_val is not None
    if validate:
        X_val = torch.as_tensor(np.asarray(X_val), dtype=torch.float32, device=device)
        y_val = torch.as_tensor(np.asarray(y_val), dtype=torch.long, device=device)
    opt = _optimizer(optimizer, network.parameters(), lr)
    generator = torch.Generator().manual_seed(random_state)
    history, best, waited = [], float("inf"), 0
    for epoch in range(1, epochs + 1):
        _set_mode(network, opt, True)
        total, correct = 0.0, 0
        for index in torch.randperm(len(X), generator=generator).split(batch_size):
            opt.zero_grad()
            logits = network(X[index])
            loss = nn.functional.cross_entropy(logits, y[index])
            loss.backward()
            opt.step()
            total += loss.item() * len(index)
            correct += (logits.argmax(1) == y[index]).sum().item()
        row = {
            "epoch": epoch,
            "train_loss": total / len(X),
            "train_accuracy": correct / len(X),
        }
        _set_mode(network, opt, False)
        if validate:
            row["val_loss"], row["val_accuracy"] = evaluate(network, X_val, y_val)
        history.append(row)
        logger.info("%s", row)
        if validate and patience is not None:
            waited = 0 if row["val_loss"] < best else waited + 1
            best = min(best, row["val_loss"])
            if waited >= patience:
                break
    return history
