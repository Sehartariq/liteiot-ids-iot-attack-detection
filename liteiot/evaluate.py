"""Measure models: accuracy, macro F1, size in KB and speed per connection."""
import io
import pickle
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


def model_size_kb(model) -> float:
    """Memory needed to store the model."""
    from .student import TorchClassifier

    if isinstance(model, TorchClassifier):
        return model.n_params() * 4 / 1024        # float32 weights
    counter = _ByteCounter()       # count bytes without holding a copy (big forests are ~1 GB)
    pickle.dump(model, counter, protocol=pickle.HIGHEST_PROTOCOL)
    return counter.n / 1024


class _ByteCounter(io.RawIOBase):
    def __init__(self):
        self.n = 0

    def writable(self):
        return True

    def write(self, b):
        n = memoryview(b).nbytes
        self.n += n
        return n


def latency_ms(model, X, n=300) -> float:
    """Average time to check ONE connection (one row at a time, like a router would)."""
    from .student import TorchClassifier

    rows = X[: min(n, len(X))]
    if isinstance(model, TorchClassifier):
        torch.set_num_threads(1)
    # warm up
    for r in rows[:10]:
        model.predict(r.reshape(1, -1))
    t0 = time.perf_counter()
    for r in rows:
        model.predict(r.reshape(1, -1))
    return (time.perf_counter() - t0) / len(rows) * 1000


def scores(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def full_report(name, model, X_test, y_test) -> dict:
    pred = np.asarray(model.predict(X_test)).ravel()
    row = {"model": name, **scores(y_test, pred),
           "size_kb": model_size_kb(model), "latency_ms": latency_ms(model, X_test)}
    return row
