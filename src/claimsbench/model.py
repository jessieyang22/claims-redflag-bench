"""Baselines: rule score, logistic regression, gradient boosting, isotonic calibration."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def split3(X, y, seed: int, cal=0.2, test=0.2):
    """Stratified train / calibration / test split. Calibration data is never used to fit models."""
    Xtv, Xte, ytv, yte = train_test_split(X, y, test_size=test, stratify=y, random_state=seed)
    Xtr, Xca, ytr, yca = train_test_split(Xtv, ytv, test_size=cal / (1 - test), stratify=ytv,
                                          random_state=seed + 1)
    return Xtr, Xca, Xte, ytr, yca, yte


def _cols(X):
    from pandas.api.types import is_bool_dtype, is_numeric_dtype
    num = [c for c in X.columns if is_numeric_dtype(X[c]) and not is_bool_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    return num, cat


def build_logit(X: pd.DataFrame, C: float = 0.1) -> Pipeline:
    num, cat = _cols(X)
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), cat)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=C, max_iter=2000))])


def build_gbm(X: pd.DataFrame) -> Pipeline:
    num, cat = _cols(X)
    pre = ColumnTransformer([
        ("num", "passthrough", num),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat)])
    gbm = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                         l2_regularization=1.0, random_state=0)
    return Pipeline([("pre", pre), ("clf", gbm)])


def with_flags(X: pd.DataFrame, F: pd.DataFrame) -> pd.DataFrame:
    Z = X.copy()
    for c in F.columns:
        Z["flag_" + c] = F[c].astype(int)
    return Z


def rule_score(F: pd.DataFrame) -> np.ndarray:
    """Plain count of triggered flags, with ties broken deterministically by row order."""
    return F.sum(axis=1).to_numpy(dtype=float)


class Calibrated:
    """Fit isotonic regression on a held-out calibration split."""

    def __init__(self, base: Pipeline):
        self.base = base
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, Xtr, ytr, Xca, yca):
        self.base.fit(Xtr, ytr)
        self.iso.fit(self.base.predict_proba(Xca)[:, 1], yca)
        return self

    def raw(self, X):
        return self.base.predict_proba(X)[:, 1]

    def predict(self, X):
        return self.iso.predict(self.raw(X))
