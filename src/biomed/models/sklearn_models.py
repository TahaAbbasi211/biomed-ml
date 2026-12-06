from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .torch_cnn import TorchCNN1DClassifier

# Contract: every model has fit(X, y), predict(X) and predict_proba(X).
MODELS = {
    "logreg": lambda **kw: make_pipeline(
        StandardScaler(),
        LogisticRegression(**{"max_iter": 1000, "class_weight": "balanced", **kw}),
    ),
    "svm": lambda **kw: make_pipeline(
        StandardScaler(),
        SVC(**{"probability": True, "class_weight": "balanced", "random_state": 42, **kw}),
    ),
    "random_forest": lambda **kw: RandomForestClassifier(
        **{"n_estimators": 300, "class_weight": "balanced", "n_jobs": -1, "random_state": 42, **kw}
    ),
    "hist_gb": lambda **kw: HistGradientBoostingClassifier(
        **{"random_state": 42, **kw}
    ),
    # the small forest of the ECG arrhythmia project
    "ecg_rf": lambda **kw: RandomForestClassifier(
        **{"n_estimators": 50, "min_samples_leaf": 5, "class_weight": "balanced", "n_jobs": -1, "random_state": 42, **kw}
    ),
    "cnn1d": lambda **kw: TorchCNN1DClassifier(**kw),
}


def build_model(name, params=None):
    """Build a model from MODELS with optional parameter overrides."""
    if name not in MODELS:
        raise KeyError(f"Unknown model '{name}'. Available: {list(MODELS)}")
    return MODELS[name](**(params or {}))
