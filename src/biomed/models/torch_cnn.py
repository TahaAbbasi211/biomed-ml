"""Optional PyTorch 1D CNN and Hybrid 1D CNN + aux classifier."""
import copy

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import (GroupShuffleSplit, ShuffleSplit,
                                     StratifiedGroupKFold,
                                     StratifiedShuffleSplit)

from ..data import SignalBatch


def _import_torch():
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for TorchCNN1DClassifier ('cnn1d'). "
            "Install optional deep learning dependencies with: "
            'pip install -e ".[dl]"'
        ) from exc
    return torch, nn, DataLoader, TensorDataset


def _unpack_inputs(X):
    if isinstance(X, SignalBatch):
        sig = np.asarray(X.signals, dtype=np.float32)
        aux = None if X.aux is None else np.asarray(X.aux, dtype=np.float32)
        return sig, aux
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 2:
        return arr[:, None, :], None
    if arr.ndim == 3:
        return arr, None
    raise ValueError(f"Expected SignalBatch, 2D, or 3D array, got {arr.ndim}D.")


def _make_val_split(y_idx, groups, val_fraction, seed):
    n = len(y_idx)
    if not val_fraction or val_fraction <= 0.0 or n < 8:
        return np.arange(n), np.empty(0, dtype=int)

    if groups is not None:
        g = np.asarray(groups)
        unique_g = np.unique(g)
        if len(unique_g) >= 4:
            n_splits = max(2, min(len(unique_g), int(round(1.0 / val_fraction))))
            try:
                splitter = StratifiedGroupKFold(
                    n_splits=n_splits, shuffle=True, random_state=seed
                )
                candidates = list(splitter.split(np.zeros(n), y_idx, g))
                full_classes = len(np.unique(y_idx))
                for tr_i, val_i in candidates:
                    if len(np.unique(y_idx[tr_i])) == full_classes and len(tr_i) > 1:
                        return tr_i, val_i
                return candidates[0]
            except ValueError:
                splitter = GroupShuffleSplit(
                    n_splits=1, test_size=val_fraction, random_state=seed
                )
                return next(splitter.split(np.zeros(n), y_idx, g))

    counts = np.bincount(y_idx)
    if len(counts) > 1 and counts.min() >= 2:
        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=val_fraction, random_state=seed
        )
        return next(splitter.split(np.zeros(n), y_idx))

    splitter = ShuffleSplit(
        n_splits=1, test_size=val_fraction, random_state=seed
    )
    return next(splitter.split(np.zeros(n)))


try:
    import torch as _torch
    import torch.nn as _nn

    class _CNN1DNet(_nn.Module):
        def __init__(self, in_channels, n_classes, n_aux=0, channels=(16, 32, 48),
                     stem_stride=2, aux_hidden=24, dropout=0.2):
            super().__init__()
            c1, c2, c3 = channels
            self.conv = _nn.Sequential(
                _nn.Conv1d(in_channels, c1, kernel_size=7,
                           stride=stem_stride, padding=3),
                _nn.BatchNorm1d(c1),
                _nn.ReLU(),
                _nn.MaxPool1d(2),
                _nn.Conv1d(c1, c2, kernel_size=5, padding=2),
                _nn.BatchNorm1d(c2),
                _nn.ReLU(),
                _nn.MaxPool1d(2),
                _nn.Conv1d(c2, c3, kernel_size=3, padding=1),
                _nn.BatchNorm1d(c3),
                _nn.ReLU(),
                _nn.AdaptiveAvgPool1d(1),
                _nn.Flatten(),
            )
            if n_aux > 0:
                self.aux_net = _nn.Sequential(
                    _nn.Linear(n_aux, aux_hidden),
                    _nn.ReLU(),
                    _nn.Linear(aux_hidden, 16),
                    _nn.ReLU(),
                )
                feat_dim = c3 + 16
            else:
                self.aux_net = None
                feat_dim = c3
            self.head = _nn.Sequential(
                _nn.Dropout(dropout),
                _nn.Linear(feat_dim, n_classes),
            )

        def forward(self, sig, aux=None):
            h = self.conv(sig)
            if self.aux_net is not None:
                h = _torch.cat([h, self.aux_net(aux)], dim=1)
            return self.head(h)

except ImportError:
    _CNN1DNet = None


class TorchCNN1DClassifier(ClassifierMixin, BaseEstimator):
    """Lightweight PyTorch 1D CNN (and Hybrid CNN+MLP when SignalBatch.aux is set).

    Uses a group-aware internal validation split for early stopping whenever
    groups are passed through fit(..., groups=...).
    """

    accepts_groups = True

    def __init__(self, epochs=15, batch_size=256, lr=2e-3, weight_decay=1e-4,
                 dropout=0.2, channels=(16, 32, 48), stem_stride=2,
                 aux_hidden=24, class_weight="balanced", val_fraction=0.15,
                 patience=4, seed=42, device="auto"):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.channels = channels
        self.stem_stride = stem_stride
        self.aux_hidden = aux_hidden
        self.class_weight = class_weight
        self.val_fraction = val_fraction
        self.patience = patience
        self.seed = seed
        self.device = device

    def _resolve_device(self, torch):
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _compute_class_weights(self, torch, y_tr, n_classes):
        if self.class_weight is None:
            return None
        if self.class_weight == "balanced":
            counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
            w = counts.sum() / (float(n_classes) * np.maximum(counts, 1.0))
            return torch.from_numpy(w.astype(np.float32))
        if isinstance(self.class_weight, dict):
            w = np.array(
                [float(self.class_weight.get(c, 1.0)) for c in self.classes_],
                dtype=np.float32,
            )
            return torch.from_numpy(w)
        w = np.asarray(self.class_weight, dtype=np.float32)
        if len(w) != n_classes:
            raise ValueError("class_weight length must match number of classes.")
        return torch.from_numpy(w)

    def fit(self, X, y, groups=None):
        torch, nn, DataLoader, TensorDataset = _import_torch()
        net_cls = _CNN1DNet

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        sig, aux = _unpack_inputs(X)
        y_arr = np.asarray(y)
        self.classes_, y_idx = np.unique(y_arr, return_inverse=True)
        n_classes = len(self.classes_)

        tr_i, val_i = _make_val_split(y_idx, groups, self.val_fraction, self.seed)
        if groups is not None and len(val_i) > 0:
            g_arr = np.asarray(groups)
            self.train_groups_ = np.unique(g_arr[tr_i])
            self.val_groups_ = np.unique(g_arr[val_i])
        else:
            self.train_groups_ = None
            self.val_groups_ = None

        if aux is not None:
            self.aux_mean_ = aux[tr_i].mean(axis=0, keepdims=True).astype(np.float32)
            self.aux_std_ = np.maximum(
                aux[tr_i].std(axis=0, keepdims=True), 1e-6
            ).astype(np.float32)
            aux_tr = (aux[tr_i] - self.aux_mean_) / self.aux_std_
            aux_val = (
                (aux[val_i] - self.aux_mean_) / self.aux_std_
                if len(val_i) > 0 else None
            )
            n_aux = aux.shape[1]
        else:
            self.aux_mean_ = None
            self.aux_std_ = None
            aux_tr, aux_val = None, None
            n_aux = 0

        dev = self._resolve_device(torch)
        self.n_channels_ = int(sig.shape[1])
        self.n_aux_ = int(n_aux)
        self.net_ = net_cls(
            in_channels=self.n_channels_,
            n_classes=n_classes,
            n_aux=self.n_aux_,
            channels=tuple(self.channels),
            stem_stride=int(self.stem_stride),
            aux_hidden=int(self.aux_hidden),
            dropout=float(self.dropout),
        ).to(dev)

        weights = self._compute_class_weights(torch, y_idx[tr_i], n_classes)
        loss_fn = nn.CrossEntropyLoss(
            weight=weights.to(dev) if weights is not None else None
        )
        optimizer = torch.optim.AdamW(
            self.net_.parameters(),
            lr=float(self.lr),
            weight_decay=float(self.weight_decay),
        )

        bs = max(2, int(self.batch_size))
        drop_last = len(tr_i) > bs and (len(tr_i) % bs == 1)
        if aux_tr is not None:
            ds_tr = TensorDataset(
                torch.from_numpy(sig[tr_i]),
                torch.from_numpy(aux_tr),
                torch.from_numpy(y_idx[tr_i].astype(np.int64)),
            )
        else:
            ds_tr = TensorDataset(
                torch.from_numpy(sig[tr_i]),
                torch.from_numpy(y_idx[tr_i].astype(np.int64)),
            )
        gen = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(
            ds_tr, batch_size=bs, shuffle=True, drop_last=drop_last, generator=gen
        )

        best_loss = float("inf")
        best_state = copy.deepcopy(self.net_.state_dict())
        self.best_epoch_ = 0
        no_improve = 0

        if len(val_i) > 0:
            sig_val_t = torch.from_numpy(sig[val_i]).to(dev)
            aux_val_t = (
                torch.from_numpy(aux_val).to(dev) if aux_val is not None else None
            )
            y_val_t = torch.from_numpy(y_idx[val_i].astype(np.int64)).to(dev)

        for epoch in range(1, int(self.epochs) + 1):
            self.net_.train()
            for batch in loader:
                optimizer.zero_grad()
                if self.n_aux_ > 0:
                    xb, ab, yb = batch
                    logits = self.net_(xb.to(dev), ab.to(dev))
                else:
                    xb, yb = batch
                    logits = self.net_(xb.to(dev))
                loss = loss_fn(logits, yb.to(dev))
                loss.backward()
                optimizer.step()

            if len(val_i) > 0:
                self.net_.eval()
                with torch.no_grad():
                    val_logits = self.net_(sig_val_t, aux_val_t)
                    val_loss = float(loss_fn(val_logits, y_val_t).item())
                if val_loss < best_loss - 1e-6:
                    best_loss = val_loss
                    best_state = copy.deepcopy(self.net_.state_dict())
                    self.best_epoch_ = epoch
                    no_improve = 0
                else:
                    no_improve += 1
                    if self.patience and no_improve >= int(self.patience):
                        break

        if len(val_i) > 0:
            self.net_.load_state_dict(best_state)
        self.net_.cpu()
        self.net_.eval()
        return self

    def predict_proba(self, X):
        torch, _, _, _ = _import_torch()
        sig, aux = _unpack_inputs(X)
        if self.n_aux_ > 0:
            if aux is None:
                raise ValueError("Expected SignalBatch with aux features at prediction time.")
            aux_norm = (aux - self.aux_mean_) / self.aux_std_
        else:
            aux_norm = None

        self.net_.eval()
        probs = []
        bs = max(64, int(self.batch_size))
        with torch.no_grad():
            for i in range(0, len(sig), bs):
                xb = torch.from_numpy(sig[i:i + bs])
                ab = (
                    torch.from_numpy(aux_norm[i:i + bs])
                    if aux_norm is not None else None
                )
                logits = self.net_(xb, ab)
                probs.append(torch.softmax(logits, dim=1).numpy())
        return np.vstack(probs).astype(float)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[proba.argmax(axis=1)]
