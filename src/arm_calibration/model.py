"""Regression model: predict positional residual error from joint angles."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class ResidualErrorModel:
    """
    Learns δ(q) ≈ p_actual(q) - p_commanded(q).

    Features are joint angles; targets are 3D Cartesian residuals (meters).
    """

    def __init__(self, kind: str = "gbr", random_state: int = 0) -> None:
        self.kind = kind
        self.random_state = random_state
        self.pipeline: Pipeline | None = None
        self.n_joints: int | None = None

    def _build_estimator(self):
        if self.kind == "gbr":
            base = GradientBoostingRegressor(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.08,
                random_state=self.random_state,
            )
            return MultiOutputRegressor(base)
        if self.kind == "rf":
            return RandomForestRegressor(
                n_estimators=200,
                max_depth=12,
                random_state=self.random_state,
                n_jobs=-1,
            )
        if self.kind == "mlp":
            return MLPRegressor(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                max_iter=500,
                random_state=self.random_state,
                early_stopping=True,
            )
        raise ValueError(f"unknown model kind: {self.kind}")

    def fit(self, q: np.ndarray, error: np.ndarray) -> ResidualErrorModel:
        q = np.asarray(q, dtype=float)
        error = np.asarray(error, dtype=float)
        if q.ndim != 2 or error.ndim != 2 or error.shape[1] != 3:
            raise ValueError("q must be (N, n_joints) and error (N, 3)")
        self.n_joints = q.shape[1]
        self.pipeline = Pipeline(
            [
                ("scale", StandardScaler()),
                ("reg", self._build_estimator()),
            ]
        )
        self.pipeline.fit(q, error)
        return self

    def predict(self, q: np.ndarray) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("model is not fitted")
        q = np.asarray(q, dtype=float)
        single = q.ndim == 1
        if single:
            q = q.reshape(1, -1)
        pred = self.pipeline.predict(q)
        return pred[0] if single else pred

    def score_rmse(self, q: np.ndarray, error: np.ndarray) -> float:
        pred = self.predict(q)
        return float(np.sqrt(np.mean((pred - error) ** 2)))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "kind": self.kind,
                "random_state": self.random_state,
                "n_joints": self.n_joints,
                "pipeline": self.pipeline,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> ResidualErrorModel:
        payload = joblib.load(path)
        model = cls(kind=payload["kind"], random_state=payload["random_state"])
        model.n_joints = payload["n_joints"]
        model.pipeline = payload["pipeline"]
        return model
