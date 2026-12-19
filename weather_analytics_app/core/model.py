from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)

DEFAULT_NUMERIC_FEATURES = [
    "Apparent Temperature (C)",
    "Humidity",
    "Wind Speed (km/h)",
    "Wind Bearing (degrees)",
    "Visibility (km)",
    "Pressure (millibars)",
]

DEFAULT_CATEGORICAL_FEATURES = [
    "Summary",
    "Precip Type",
]


@dataclass
class ModelResult:
    task_type: str
    target_column: str
    metrics: dict[str, float]
    test_size: int
    train_size: int
    sample_predictions: list[Any]


class WeatherModelTrainer:
    """Library-based Scikit-learn wrapper with leakage-free preprocessing."""

    def __init__(
        self,
        target_column: str = "Temperature (C)",
        task_type: str = "regression",
        numeric_features: list[str] | None = None,
        categorical_features: list[str] | None = None,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> None:
        self.target_column = target_column
        self.task_type = task_type.lower().strip()
        self.numeric_features = numeric_features or list(DEFAULT_NUMERIC_FEATURES)
        self.categorical_features = categorical_features or list(DEFAULT_CATEGORICAL_FEATURES)
        self.test_size = test_size
        self.random_state = random_state
        self.pipeline: Pipeline | None = None
        self.feature_columns: list[str] = []

        if self.task_type not in {"regression", "classification"}:
            raise ValueError("task_type must be 'regression' or 'classification'.")

    def _build_preprocessor(self, df: pd.DataFrame) -> ColumnTransformer:
        num_cols = [c for c in self.numeric_features if c in df.columns and c != self.target_column]
        cat_cols = [c for c in self.categorical_features if c in df.columns and c != self.target_column]

        # Fallback: automatically pick available numeric/categorical columns if needed
        if not num_cols and not cat_cols:
            remaining = [c for c in df.columns if c != self.target_column]
            num_cols = df[remaining].select_dtypes(include=[np.number]).columns.tolist()
            cat_cols = df[remaining].select_dtypes(exclude=[np.number]).columns.tolist()

        self.feature_columns = num_cols + cat_cols
        if not self.feature_columns:
            raise ValueError("No valid feature columns found for training.")

        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )

        return ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, num_cols),
                ("cat", categorical_transformer, cat_cols),
            ],
            remainder="drop",
        )

    def _build_estimator(self) -> Any:
        if self.task_type == "regression":
            return RandomForestRegressor(
                n_estimators=100,
                max_depth=16,
                n_jobs=-1,
                random_state=self.random_state,
            )
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=16,
            n_jobs=-1,
            random_state=self.random_state,
        )

    def train_and_evaluate(self, df: pd.DataFrame) -> ModelResult:
        if df.empty:
            raise ValueError("Input DataFrame is empty.")
        if self.target_column not in df.columns:
            raise KeyError(f"Target column '{self.target_column}' not found in dataset.")

        try:
            working_df = df.dropna(subset=[self.target_column]).copy()
            preprocessor = self._build_preprocessor(working_df)

            X = working_df[self.feature_columns]
            y = working_df[self.target_column]

            if self.task_type == "classification":
                y = y.astype(str)
                stratify_target = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
            else:
                stratify_target = None

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=stratify_target,
            )

            self.pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", self._build_estimator()),
                ]
            )

            logger.info(
                "Training %s model on target '%s' (train=%d, test=%d)",
                self.task_type,
                self.target_column,
                len(X_train),
                len(X_test),
            )
            self.pipeline.fit(X_train, y_train)
            predictions = self.pipeline.predict(X_test)

            if self.task_type == "regression":
                metrics = {
                    "mae": float(mean_absolute_error(y_test, predictions)),
                    "rmse": float(root_mean_squared_error(y_test, predictions)),
                    "r2": float(r2_score(y_test, predictions)),
                }
            else:
                metrics = {
                    "accuracy": float(accuracy_score(y_test, predictions)),
                    "f1_weighted": float(
                        f1_score(y_test, predictions, average="weighted", zero_division=0)
                    ),
                }

            return ModelResult(
                task_type=self.task_type,
                target_column=self.target_column,
                metrics=metrics,
                train_size=len(X_train),
                test_size=len(X_test),
                sample_predictions=predictions[:10].tolist(),
            )
        except Exception as exc:
            logger.exception("Model training failed: %s", exc)
            raise

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Model has not been trained yet. Call train_and_evaluate() first.")
        missing_cols = [c for c in self.feature_columns if c not in df.columns]
        if missing_cols:
            raise KeyError(f"Missing required feature columns for prediction: {missing_cols}")
        return self.pipeline.predict(df[self.feature_columns])