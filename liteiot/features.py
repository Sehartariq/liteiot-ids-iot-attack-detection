"""Step 2: pick the most useful features and scale them.

Fewer features = smaller and faster model on the router. We train a quick
LightGBM model and keep the features it found most useful (by total gain).
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import config


def rank_features(X: pd.DataFrame, y, seed=config.SEED) -> pd.Series:
    """Return every feature with its importance score, best first."""
    import lightgbm as lgb

    model = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.1, num_leaves=31,
                               random_state=seed, verbose=-1, n_jobs=-1)
    model.fit(X, y)
    gain = model.booster_.feature_importance(importance_type="gain")
    imp = pd.Series(gain, index=X.columns, name="importance")
    imp = imp / imp.sum()
    return imp.sort_values(ascending=False)


class Preprocessor:
    """Keeps the chosen features, squashes huge values with a log, then scales.

    Network numbers (rates, sizes) can be tiny or in the millions. A signed log
    keeps them in a small range so the tiny network can learn from them.
    The same steps are written into the router export so the router does
    exactly the same thing.
    """

    def __init__(self, features):
        self.features = list(features)
        self.scaler = StandardScaler()

    @staticmethod
    def _log(a):
        return np.sign(a) * np.log1p(np.abs(a))

    def fit(self, X: pd.DataFrame):
        self.scaler.fit(self._log(X[self.features].to_numpy(dtype=np.float64)))
        # avoid divide-by-zero for constant features
        self.scaler.scale_[self.scaler.scale_ == 0] = 1.0
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        a = self._log(X[self.features].to_numpy(dtype=np.float64))
        return self.scaler.transform(a).astype(np.float32)

    def fit_transform(self, X):
        return self.fit(X).transform(X)
