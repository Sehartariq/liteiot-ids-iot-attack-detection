"""Step 3: the teacher, a big LightGBM model.

The teacher learns first. Its "soft answers" (for example 90% DDoS, 10% DoS)
are later used to teach the tiny student.
"""
import warnings

import numpy as np

from . import config


def train_teacher(X_train, y_train, X_val=None, y_val=None, seed=config.SEED, n_estimators=400):
    import lightgbm as lgb

    model = lgb.LGBMClassifier(
        n_estimators=n_estimators, learning_rate=0.05, num_leaves=63,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=seed, verbose=-1, n_jobs=-1,
    )
    kwargs = {}
    if X_val is not None:
        kwargs = dict(eval_set=[(X_val, y_val)],
                      callbacks=[lgb.early_stopping(30, verbose=False)])
    with warnings.catch_warnings():   # newer LightGBM warns about eval_set naming
        warnings.simplefilter("ignore")
        model.fit(X_train, y_train, **kwargs)
    return model


def teacher_logits(model, X) -> np.ndarray:
    """Raw scores (before softmax), shape (n, n_classes), also for 2 classes."""
    raw = model.predict(X, raw_score=True)
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim == 1:  # binary: LightGBM gives one score, logit of class 1
        raw = np.stack([np.zeros_like(raw), raw], axis=1)
    return raw
