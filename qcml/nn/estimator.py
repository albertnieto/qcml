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

"""The image networks as a scikit-learn classifier, for ``GridSearch``.

arXiv versions of the works named above: arXiv:2506.20355v2.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from qcml.nn.models import HQNNParallel, HQNNQuanv, PureQuantumNet
from qcml.nn.training import train_network

_HYBRIDS = {"hqnn_parallel": HQNNParallel, "hqnn_quanv": HQNNQuanv}
_PURE = ("qcnn", "one_kernel", "two_kernels", "two_design")


class ImageClassifier(ClassifierMixin, BaseEstimator):
    """A hybrid or pure quantum image classifier with ``fit`` and ``predict``.

    Args:
        architecture: ``"hqnn_parallel"``, ``"hqnn_quanv"`` or ``"pure"``.
        encoding, measurement: Names, see :mod:`qcml.circuits`.
        ansatz: A block (``none``, ``full``, ``ring``, ``nq``) for the hybrids,
            or ``qcnn``, ``one_kernel``, ``two_kernels``, ``two_design`` for
            ``"pure"``.
        quantum: ``False`` gives the classical baseline of a hybrid.
        n_channels: Channels of the images. ``X`` is flat,
            ``(n_samples, n_channels * size * size)``, or
            ``(n_samples, n_channels, size, size)``.
        model_params: Extra arguments of the network, e.g.
            ``{"n_qubits": 4}`` or ``{"kernel_size": 3}``.
        epochs, batch_size, lr, optimizer, patience: See
            :func:`qcml.nn.train_network`.
        as_published: Reproduce the code behind arXiv:2506.20355, see the guide.
        random_state: Seed of the weights and the batch order.

    Early stopping only happens when ``fit`` is given validation data.

    Attributes:
        classes_: The labels seen in ``fit``.
        network_: The trained ``torch.nn.Module``.
        history_: One dict per epoch.
        n_parameters_: Number of trainable parameters.
    """

    def __init__(
        self,
        architecture="hqnn_parallel",
        encoding="angle_x",
        ansatz="full",
        measurement="z",
        quantum=True,
        n_channels=3,
        model_params=None,
        epochs=30,
        batch_size=16,
        lr=0.01,
        optimizer="schedulefree",
        patience=10,
        as_published=False,
        random_state=42,
        device="cpu",
    ):
        self.architecture = architecture
        self.encoding = encoding
        self.ansatz = ansatz
        self.measurement = measurement
        self.quantum = quantum
        self.n_channels = n_channels
        self.model_params = model_params
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.optimizer = optimizer
        self.patience = patience
        self.as_published = as_published
        self.random_state = random_state
        self.device = device

    def _images(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 4:
            return X
        size = math.isqrt(X.shape[1] // self.n_channels)
        if self.n_channels * size * size != X.shape[1]:
            raise ValueError(
                f"{X.shape[1]} features are not {self.n_channels} square channels."
            )
        return X.reshape(len(X), self.n_channels, size, size)

    def _build(self, n_classes, image_size):
        extra = dict(self.model_params or {})
        common = {
            "n_classes": n_classes,
            "in_channels": self.n_channels,
            "image_size": image_size,
        }
        if self.architecture == "pure":
            if self.encoding != "amplitude":
                raise ValueError('architecture="pure" needs encoding="amplitude".')
            if self.ansatz not in _PURE:
                raise ValueError(f"ansatz must be one of {list(_PURE)}.")
            return PureQuantumNet(
                ansatz=self.ansatz,
                measurement=self.measurement,
                **common,
                **{"seed": self.random_state, **extra},
            )
        if self.architecture not in _HYBRIDS:
            raise ValueError(
                f"architecture must be 'pure' or one of {sorted(_HYBRIDS)}."
            )
        quantum = {}
        if self.quantum:
            quantum = {
                "encoding": self.encoding,
                "ansatz": self.ansatz,
                "measurement": self.measurement,
                "seed": self.random_state,
            }
        if self.architecture == "hqnn_quanv" or self.quantum:
            quantum["as_published"] = self.as_published
        return _HYBRIDS[self.architecture](
            quantum=self.quantum, **common, **quantum, **extra
        )

    def fit(self, X, y, X_val=None, y_val=None):
        """Train on ``X``, ``y``; validation data enables early stopping."""
        images = self._images(X)
        self.classes_, targets = np.unique(y, return_inverse=True)
        if X_val is not None:
            if not np.isin(y_val, self.classes_).all():
                raise ValueError("y_val has labels that are not in y.")
            X_val = self._images(X_val)
            y_val = np.searchsorted(self.classes_, y_val)
        self.n_features_in_ = int(np.prod(images.shape[1:]))
        with torch.random.fork_rng():
            torch.manual_seed(self.random_state)
            self.network_ = self._build(len(self.classes_), images.shape[-1])
            self.n_parameters_ = sum(
                p.numel() for p in self.network_.parameters() if p.requires_grad
            )
            self.history_ = train_network(
                self.network_,
                images,
                targets,
                X_val,
                y_val,
                epochs=self.epochs,
                batch_size=self.batch_size,
                lr=self.lr,
                optimizer=self.optimizer,
                patience=self.patience,
                random_state=self.random_state,
                device=self.device,
            )
        return self

    def predict_proba(self, X):
        """Class probabilities, one column per entry of ``classes_``."""
        check_is_fitted(self, "network_")
        images = torch.as_tensor(self._images(X), device=self.device)
        with torch.no_grad():
            logits = torch.cat(
                [self.network_(part) for part in images.split(self.batch_size)]
            )
        return torch.softmax(logits.double(), dim=1).cpu().numpy()

    def predict(self, X):
        """Predicted labels."""
        check_is_fitted(self, "network_")
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
