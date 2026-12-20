"""Step 4: the student, a tiny neural network that learns from the teacher.

Loss = KD_ALPHA * (match the teacher's soft answers)
     + (1 - KD_ALPHA) * (match the true labels, rare attacks weighted more)

Soft answers come from Hinton et al. 2015 (knowledge distillation).
Rare-class weights come from Cui et al. 2019 (class-balanced loss).
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from . import config


class TinyMLP(nn.Module):
    def __init__(self, n_in, n_out, hidden=config.STUDENT_HIDDEN):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CNN1D(nn.Module):
    """Small 1D-CNN baseline from the proposal (features treated as a sequence)."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv1d(16, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(32 * 4, 64), nn.ReLU(), nn.Linear(64, n_out))

    def forward(self, x):
        return self.head(self.conv(x.unsqueeze(1)))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def class_balanced_weights(y: np.ndarray, n_classes: int, beta=config.CB_BETA) -> np.ndarray:
    """Weight for each class = (1 - beta) / (1 - beta ** count). Rare classes get more."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1)
    w = (1.0 - beta) / (1.0 - np.power(beta, counts))
    return (w / w.sum() * n_classes).astype(np.float32)


def distillation_loss(student_logits, labels, teacher_logits, class_w, T, alpha):
    ce = F.cross_entropy(student_logits, labels, weight=class_w)
    if teacher_logits is None or alpha == 0:
        return ce
    kd = F.kl_div(F.log_softmax(student_logits / T, dim=1),
                  F.softmax(teacher_logits / T, dim=1), reduction="batchmean") * (T * T)
    return alpha * kd + (1 - alpha) * ce


class TorchClassifier:
    """sklearn-style wrapper: fit / predict / predict_proba, so all models look the same."""

    def __init__(self, arch="mlp", hidden=config.STUDENT_HIDDEN, alpha=config.KD_ALPHA,
                 T=config.KD_TEMPERATURE, class_balanced=True, epochs=config.EPOCHS,
                 batch_size=config.BATCH_SIZE, lr=config.LR, patience=config.PATIENCE,
                 seed=config.SEED, verbose=False):
        self.arch, self.hidden, self.alpha, self.T = arch, hidden, alpha, T
        self.class_balanced, self.epochs, self.batch_size = class_balanced, epochs, batch_size
        self.lr, self.patience, self.seed, self.verbose = lr, patience, seed, verbose
        self.model = None

    def _build(self, n_in, n_out):
        if self.arch == "cnn":
            return CNN1D(n_in, n_out)
        return TinyMLP(n_in, n_out, self.hidden)

    def fit(self, X, y, teacher_logits=None, X_val=None, y_val=None):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        self.n_classes_ = int(max(y.max() + 1, (y_val.max() + 1) if y_val is not None else 0))
        self.model = self._build(X.shape[1], self.n_classes_)

        if X_val is None:  # hold out 10% of training data for early stopping
            idx = np.random.permutation(len(X))
            cut = max(1, len(X) // 10)
            vi, ti = idx[:cut], idx[cut:]
            X_val, y_val = X[vi], y[vi]
            X, y = X[ti], y[ti]
            if teacher_logits is not None:
                teacher_logits = teacher_logits[ti]

        cw = class_balanced_weights(y, self.n_classes_) if self.class_balanced else np.ones(self.n_classes_, np.float32)
        cw_t = torch.from_numpy(cw)
        Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
        Tt = torch.from_numpy(np.asarray(teacher_logits, np.float32)) if teacher_logits is not None else None

        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
        best_f1, best_state, bad = -1.0, None, 0
        for epoch in range(self.epochs):
            self.model.train()
            perm = torch.randperm(len(Xt))
            for s in range(0, len(Xt), self.batch_size):
                b = perm[s:s + self.batch_size]
                out = self.model(Xt[b])
                loss = distillation_loss(out, yt[b], Tt[b] if Tt is not None else None,
                                         cw_t, self.T, self.alpha)
                opt.zero_grad()
                loss.backward()
                opt.step()
            val_f1 = f1_score(y_val, self.predict(X_val), average="macro", zero_division=0)
            sched.step(val_f1)
            if self.verbose:
                print(f"    epoch {epoch + 1:3d}  loss {loss.item():.4f}  val macro-F1 {val_f1:.4f}")
            if val_f1 > best_f1 + 1e-4:
                best_f1, best_state, bad = val_f1, copy.deepcopy(self.model.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.model.load_state_dict(best_state)
        self.best_val_f1_ = best_f1
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        self.model.eval()
        out = self.model(torch.as_tensor(np.asarray(X, np.float32)))
        return F.softmax(out, dim=1).numpy()

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def n_params(self):
        return count_params(self.model)
