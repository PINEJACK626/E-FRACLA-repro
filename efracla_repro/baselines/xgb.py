from __future__ import annotations

import numpy as np


class XGBoostFraud:
    """XGBoost baseline.

    Uses `xgboost.XGBClassifier` when available; otherwise falls back to
    `sklearn.ensemble.GradientBoostingClassifier` with the same interface.
    """

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        try:
            from xgboost import XGBClassifier
            self.model = XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=1.0,
                random_state=self.seed,
                eval_metric="logloss",
                n_jobs=4,
            )
        except Exception:
            from sklearn.ensemble import GradientBoostingClassifier
            self.model = GradientBoostingClassifier(random_state=self.seed)
        self.model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit first")
        return self.model.predict(X).astype(int)
