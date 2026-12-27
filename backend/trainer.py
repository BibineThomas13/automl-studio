import time
from typing import Any
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from preprocessor import (
    ScalerType,
    _get_feature_columns,
    _to_py_float,
    build_sklearn_preprocessor,
    infer_task_type,
)

DEFAULT_ALGORITHMS: dict[str, str] = {
    "classification": "logistic_regression",
    "regression": "linear_regression",
}

ALGORITHM_LABELS: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "linear_regression": "Linear Regression",
    "knn": "K-Nearest Neighbors",
    "decision_tree": "Decision Tree",
}

ALLOWED_ALGORITHMS: dict[str, tuple[str, ...]] = {
    "classification": ("logistic_regression", "knn", "decision_tree"),
    "regression": ("linear_regression", "knn", "decision_tree"),
}


def _build_estimator(
    task_type: str, algorithm: str, n_train: int
) -> tuple[Any, dict[str, Any]]:
    k_neighbors = min(5, max(1, n_train))
    if task_type == "classification":
        if algorithm == "logistic_regression":
            return (
                LogisticRegression(max_iter=1000, random_state=42),
                {"max_iter": 1000, "random_state": 42},
            )
        if algorithm == "knn":
            return (
                KNeighborsClassifier(n_neighbors=k_neighbors),
                {"n_neighbors": k_neighbors},
            )
        if algorithm == "decision_tree":
            return (
                DecisionTreeClassifier(random_state=42),
                {"random_state": 42},
            )
    else:
        if algorithm == "linear_regression":
            return LinearRegression(), {}
        if algorithm == "knn":
            return (
                KNeighborsRegressor(n_neighbors=k_neighbors),
                {"n_neighbors": k_neighbors},
            )
        if algorithm == "decision_tree":
            return (
                DecisionTreeRegressor(random_state=42),
                {"random_state": 42},
            )

    allowed = ", ".join(ALLOWED_ALGORITHMS[task_type])
    raise ValueError(
        f"Unsupported algorithm '{algorithm}' for {task_type}. Allowed: {allowed}."
    )


def train_baseline_model(
    df: pd.DataFrame,
    target_column: str,
    excluded_columns: list[str] | None = None,
    preprocessing_config: dict[str, Any] | None = None,
    algorithm: str | None = None,
    scaler: ScalerType = "standard",
    test_size: float = 0.2,
) -> dict[str, Any]:
    """
    Train a single leakage-free baseline Scikit-Learn Pipeline on the dataset.
    Performs train_test_split strictly before fitting the ColumnTransformer or model.
    """
    if not target_column or target_column not in df.columns:
        raise ValueError(
            "A valid target_column is required. Set and save one in Step 1 first."
        )

    working = df.dropna(subset=[target_column]).copy()
    if len(working) < 5:
        raise ValueError(
            "Dataset needs at least 5 non-null target rows for train/test splitting."
        )

    cfg = preprocessing_config or {}
    numeric_cols, categorical_cols = _get_feature_columns(
        working, target_column, excluded_columns
    )
    feature_cols = numeric_cols + categorical_cols
    if not feature_cols:
        raise ValueError("No feature columns available after exclusions.")

    X = working[feature_cols]
    y = working[target_column]
    task_type, task_detail = infer_task_type(y)
    if task_type == "invalid":
        raise ValueError("Target column has fewer than 2 unique values.")

    selected_algorithm = algorithm or DEFAULT_ALGORITHMS[task_type]
    if selected_algorithm not in ALLOWED_ALGORITHMS[task_type]:
        allowed = ", ".join(ALLOWED_ALGORITHMS[task_type])
        raise ValueError(
            f"Unsupported algorithm '{selected_algorithm}' for {task_type}. "
            f"Allowed: {allowed}."
        )

    # Stratify only when classification classes have enough rows for both splits
    stratify_y = None
    if task_type == "classification":
        min_class_count = int(y.value_counts().min())
        n_classes = int(y.nunique())
        n_test = max(1, int(round(len(working) * test_size)))
        if min_class_count >= 2 and n_test >= n_classes:
            stratify_y = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify_y
    )

    if task_type == "classification" and int(y_train.nunique()) < 2:
        raise ValueError(
            "Training split contains only 1 class. Increase dataset size or adjust test_size."
        )

    estimator, model_params = _build_estimator(
        task_type, selected_algorithm, len(X_train)
    )

    preprocessor = build_sklearn_preprocessor(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        numeric_imputation=cfg.get("numeric_imputation", "median"),
        categorical_imputation=cfg.get("categorical_imputation", "most_frequent"),
        categorical_encoding=cfg.get("categorical_encoding", "onehot"),
        scaler=scaler,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )

    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

    if task_type == "classification":
        metrics = {
            "accuracy": _to_py_float(accuracy_score(y_test, preds)),
            "precision": _to_py_float(
                precision_score(
                    y_test, preds, average="weighted", zero_division=0
                )
            ),
            "recall": _to_py_float(
                recall_score(
                    y_test, preds, average="weighted", zero_division=0
                )
            ),
            "f1": _to_py_float(
                f1_score(y_test, preds, average="weighted", zero_division=0)
            ),
        }
        primary_metric = "f1"
        primary_score = metrics["f1"]
    else:
        rmse_val = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae_val = float(mean_absolute_error(y_test, preds))
        r2_val = float(r2_score(y_test, preds)) if len(y_test) >= 2 else None
        metrics = {
            "rmse": _to_py_float(rmse_val),
            "mae": _to_py_float(mae_val),
            "r2": _to_py_float(r2_val),
        }
        primary_metric = "r2" if r2_val is not None else "rmse"
        primary_score = metrics["r2"]

    best_params: dict[str, Any] = {
        "test_size": test_size,
        **model_params,
        "preprocessing": {
            "numeric_imputation": cfg.get("numeric_imputation", "median"),
            "categorical_imputation": cfg.get(
                "categorical_imputation", "most_frequent"
            ),
            "categorical_encoding": cfg.get("categorical_encoding", "onehot"),
            "outlier_method": cfg.get("outlier_method"),
            "outlier_action": cfg.get("outlier_action"),
        },
    }

    return {
        "status": "trained",
        "leakage_free": True,
        "task_type": task_type,
        "task_detail": task_detail,
        "target_column": target_column,
        "algorithm": selected_algorithm,
        "algorithm_label": ALGORITHM_LABELS.get(
            selected_algorithm, selected_algorithm
        ),
        "scaler": scaler,
        "test_size": test_size,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "stratified": stratify_y is not None,
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "best_params": best_params,
        "metrics": metrics,
        "primary_metric": primary_metric,
        "primary_score": primary_score,
        "elapsed_ms": elapsed_ms,
    }
