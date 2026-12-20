"""The 9 models we compare against (from the proposal)."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from . import config
from .student import TorchClassifier


def make_baselines(n_classes, seed=config.SEED, quick=False):
    """Return {name: untrained model}. quick=True uses fewer trees (for testing)."""
    import lightgbm as lgb
    import xgboost as xgb

    trees = 50 if quick else 200
    return {
        "Logistic Regression": LogisticRegression(max_iter=500 if quick else 2000, n_jobs=-1),
        "Naive Bayes": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=trees, n_jobs=-1, random_state=seed),
        "XGBoost": xgb.XGBClassifier(n_estimators=trees, max_depth=8, learning_rate=0.1,
                                     tree_method="hist", n_jobs=-1, random_state=seed,
                                     objective="binary:logistic" if n_classes == 2 else "multi:softprob"),
        "LightGBM": lgb.LGBMClassifier(n_estimators=trees, random_state=seed, verbose=-1, n_jobs=-1),
        "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=50 if quick else 200,
                             early_stopping=True, random_state=seed),
        "1D-CNN": TorchClassifier(arch="cnn", alpha=0.0, class_balanced=False,
                                  epochs=5 if quick else 30, seed=seed),
    }
