from typing import Any, Literal
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

OutlierMethod = Literal["iqr", "zscore", "isolation_forest"]
OutlierAction = Literal["retain", "winsorize", "drop"]
NumericImputeStrategy = Literal["median", "mean", "most_frequent"]
CategoricalImputeStrategy = Literal["most_frequent", "constant"]
CategoricalEncodingStrategy = Literal["onehot", "ordinal"]
ScalerType = Literal["none", "standard", "minmax"]


def _to_py_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    if np.isnan(f) or np.isinf(f):
        return None
    return round(f, 4)


def _safe_preview(df: pd.DataFrame, rows: int = 5) -> list[dict[str, Any]]:
    head = df.head(rows).astype(object)
    head = head.where(pd.notna(head), "NULL")
    return head.to_dict(orient="records")


def _get_feature_columns(
    df: pd.DataFrame,
    target_column: str | None = None,
    excluded_columns: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    excluded = set(excluded_columns or [])
    if target_column:
        excluded.add(target_column)

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in df.columns:
        if col in excluded:
            continue
        if pd.api.types.is_bool_dtype(df[col]):
            categorical_cols.append(col)
        elif pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    return numeric_cols, categorical_cols


def infer_task_type(series: pd.Series) -> tuple[str, str]:
    """Return (task_type, detail) matching Step 1 frontend logic."""
    non_null = series.dropna()
    unique_count = int(non_null.nunique())
    if unique_count < 2:
        return "invalid", "zero_variance"

    is_numeric = pd.api.types.is_numeric_dtype(non_null) and not pd.api.types.is_bool_dtype(non_null)
    if not is_numeric:
        return "classification", "binary" if unique_count == 2 else "multiclass"

    is_float = pd.api.types.is_float_dtype(non_null)
    if not is_float and unique_count <= 10:
        return "classification", "binary" if unique_count == 2 else "multiclass"

    return "regression", "continuous"


def _compute_iqr_bounds(
    series: pd.Series, multiplier: float = 1.5
) -> tuple[float | None, float | None, float | None, float | None]:
    non_null = series.dropna().astype(float)
    if len(non_null) < 4 or non_null.nunique() <= 2:
        return None, None, None, None
    q1 = float(non_null.quantile(0.25))
    q3 = float(non_null.quantile(0.75))
    iqr = q3 - q1
    if iqr == 0:
        return None, None, q1, q3
    return q1 - multiplier * iqr, q3 + multiplier * iqr, q1, q3


def _compute_zscore_bounds(
    series: pd.Series, threshold: float = 3.0
) -> tuple[float | None, float | None, float | None, float | None]:
    non_null = series.dropna().astype(float)
    if len(non_null) < 4 or non_null.nunique() <= 2:
        return None, None, None, None
    mean = float(non_null.mean())
    std = float(non_null.std(ddof=0))
    if std == 0 or np.isnan(std):
        return None, None, mean, std
    return mean - threshold * std, mean + threshold * std, mean, std


def _detect_outliers(
    df: pd.DataFrame,
    numeric_cols: list[str],
    method: OutlierMethod = "iqr",
    iqr_multiplier: float = 1.5,
    zscore_threshold: float = 3.0,
    contamination: float | Literal["auto"] = 0.05,
) -> tuple[pd.Series, list[dict[str, Any]], dict[str, tuple[float, float]]]:
    """
    Detect outliers across numeric feature columns.
    Returns:
      - row_outlier_mask: boolean Series aligned to df.index
      - column_reports: per-column diagnostics for UI display
      - cap_bounds: {col: (lower, upper)} used when action == 'winsorize'
    """
    row_mask = pd.Series(False, index=df.index)
    column_reports: list[dict[str, Any]] = []
    cap_bounds: dict[str, tuple[float, float]] = {}

    if not numeric_cols or len(df) == 0:
        return row_mask, column_reports, cap_bounds

    if method in ("iqr", "zscore"):
        for col in numeric_cols:
            s = pd.to_numeric(df[col], errors="coerce")
            non_null = s.dropna()

            if method == "iqr":
                lower, upper, stat_a, stat_b = _compute_iqr_bounds(s, iqr_multiplier)
            else:
                lower, upper, stat_a, stat_b = _compute_zscore_bounds(s, zscore_threshold)

            if lower is None or upper is None:
                column_reports.append({
                    "column": col,
                    "method": method,
                    "skipped": True,
                    "skip_reason": "Constant, binary, or insufficient numeric rows",
                    "outlier_count": 0,
                    "outlier_pct": 0.0,
                    "lower_bound": None,
                    "upper_bound": None,
                    "min_val": _to_py_float(non_null.min()) if not non_null.empty else None,
                    "max_val": _to_py_float(non_null.max()) if not non_null.empty else None,
                    "sample_outliers": [],
                })
                continue

            col_mask = s.notna() & ((s < lower) | (s > upper))
            outlier_vals = s[col_mask].tolist()
            count = int(col_mask.sum())
            pct = round((count / len(non_null)) * 100, 2) if len(non_null) > 0 else 0.0

            row_mask = row_mask | col_mask
            cap_bounds[col] = (lower, upper)

            report: dict[str, Any] = {
                "column": col,
                "method": method,
                "skipped": False,
                "outlier_count": count,
                "outlier_pct": pct,
                "lower_bound": _to_py_float(lower),
                "upper_bound": _to_py_float(upper),
                "min_val": _to_py_float(non_null.min()),
                "max_val": _to_py_float(non_null.max()),
                "sample_outliers": [_to_py_float(v) for v in outlier_vals[:5]],
            }
            if method == "iqr":
                report["q1"] = _to_py_float(stat_a)
                report["q3"] = _to_py_float(stat_b)
            else:
                report["mean"] = _to_py_float(stat_a)
                report["std"] = _to_py_float(stat_b)
            column_reports.append(report)

        return row_mask, column_reports, cap_bounds

    # Multivariate Isolation Forest
    usable_cols = [
        c for c in numeric_cols
        if pd.to_numeric(df[c], errors="coerce").dropna().nunique() > 1
    ]
    if not usable_cols or len(df) < 5:
        for col in numeric_cols:
            column_reports.append({
                "column": col,
                "method": "isolation_forest",
                "skipped": True,
                "skip_reason": "Requires at least 5 rows and non-constant numeric features",
                "outlier_count": 0,
                "outlier_pct": 0.0,
                "lower_bound": None,
                "upper_bound": None,
                "sample_outliers": [],
            })
        return row_mask, column_reports, cap_bounds

    # Temporary median fill strictly for Isolation Forest scoring (does not mutate df)
    num_frame = df[usable_cols].apply(pd.to_numeric, errors="coerce")
    scored_matrix = SimpleImputer(strategy="median").fit_transform(num_frame)

    clf = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_estimators=100,
    )
    preds = clf.fit_predict(scored_matrix)
    row_mask = pd.Series(preds == -1, index=df.index)
    flagged_count = int(row_mask.sum())
    flagged_pct = round((flagged_count / len(df)) * 100, 2) if len(df) > 0 else 0.0

    # Compute IQR fences as fallback Winsorize bounds for flagged anomalous rows
    for col in numeric_cols:
        s = pd.to_numeric(df[col], errors="coerce")
        non_null = s.dropna()
        lower, upper, _, _ = _compute_iqr_bounds(s, 1.5)
        if lower is not None and upper is not None:
            cap_bounds[col] = (lower, upper)
        elif not non_null.empty:
            p01 = float(non_null.quantile(0.01))
            p99 = float(non_null.quantile(0.99))
            cap_bounds[col] = (p01, p99)

        flagged_vals = s[row_mask & s.notna()].tolist()
        column_reports.append({
            "column": col,
            "method": "isolation_forest",
            "skipped": col not in usable_cols,
            "outlier_count": flagged_count if col in usable_cols else 0,
            "outlier_pct": flagged_pct if col in usable_cols else 0.0,
            "lower_bound": _to_py_float(cap_bounds[col][0]) if col in cap_bounds else None,
            "upper_bound": _to_py_float(cap_bounds[col][1]) if col in cap_bounds else None,
            "min_val": _to_py_float(non_null.min()) if not non_null.empty else None,
            "max_val": _to_py_float(non_null.max()) if not non_null.empty else None,
            "sample_outliers": [_to_py_float(v) for v in flagged_vals[:5]],
        })

    return row_mask, column_reports, cap_bounds


def preview_outliers_and_missing(
    df: pd.DataFrame,
    target_column: str | None = None,
    excluded_columns: list[str] | None = None,
    method: OutlierMethod = "iqr",
    iqr_multiplier: float = 1.5,
    zscore_threshold: float = 3.0,
    contamination: float | Literal["auto"] = 0.05,
) -> dict[str, Any]:
    """Inspect missing values and numeric outliers without modifying stored CSVs."""
    numeric_cols, categorical_cols = _get_feature_columns(
        df, target_column, excluded_columns
    )

    row_mask, column_reports, _ = _detect_outliers(
        df=df,
        numeric_cols=numeric_cols,
        method=method,
        iqr_multiplier=iqr_multiplier,
        zscore_threshold=zscore_threshold,
        contamination=contamination,
    )

    missing_summary: list[dict[str, Any]] = []
    total_missing_cells = 0
    for col in numeric_cols + categorical_cols:
        null_count = int(df[col].isna().sum())
        if null_count > 0:
            total_missing_cells += null_count
            missing_summary.append({
                "column": col,
                "feature_type": "numeric" if col in numeric_cols else "categorical",
                "null_count": null_count,
                "null_pct": round((null_count / len(df)) * 100, 2) if len(df) > 0 else 0.0,
            })

    flagged_rows = int(row_mask.sum())
    return {
        "row_count": int(len(df)),
        "numeric_feature_count": len(numeric_cols),
        "categorical_feature_count": len(categorical_cols),
        "method": method,
        "params": {
            "iqr_multiplier": iqr_multiplier,
            "zscore_threshold": zscore_threshold,
            "contamination": contamination,
        },
        "total_outlier_rows": flagged_rows,
        "outlier_row_pct": round((flagged_rows / len(df)) * 100, 2) if len(df) > 0 else 0.0,
        "outlier_columns": column_reports,
        "total_missing_cells": total_missing_cells,
        "missing_columns": missing_summary,
    }


def apply_outliers_and_preprocessing(
    df: pd.DataFrame,
    target_column: str | None = None,
    excluded_columns: list[str] | None = None,
    method: OutlierMethod = "iqr",
    action: OutlierAction = "winsorize",
    iqr_multiplier: float = 1.5,
    zscore_threshold: float = 3.0,
    contamination: float | Literal["auto"] = 0.05,
    numeric_imputation: NumericImputeStrategy = "median",
    categorical_imputation: CategoricalImputeStrategy = "most_frequent",
    categorical_encoding: CategoricalEncodingStrategy = "onehot",
    apply_imputation_now: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """
    Apply outlier handling (retain / winsorize / drop) and record the
    leakage-free imputation & encoding configuration for Scikit-Learn Pipelines.
    """
    working = df.copy()
    rows_before = int(len(working))
    numeric_cols, categorical_cols = _get_feature_columns(
        working, target_column, excluded_columns
    )

    row_mask, column_reports, cap_bounds = _detect_outliers(
        df=working,
        numeric_cols=numeric_cols,
        method=method,
        iqr_multiplier=iqr_multiplier,
        zscore_threshold=zscore_threshold,
        contamination=contamination,
    )

    rows_dropped_outliers = 0
    cells_winsorized = 0

    if action == "drop" and row_mask.any():
        working = working.loc[~row_mask].reset_index(drop=True)
        rows_dropped_outliers = rows_before - len(working)
    elif action == "winsorize" and row_mask.any():
        for col, (lower, upper) in cap_bounds.items():
            cap_lower = round(float(lower), 4)
            cap_upper = round(float(upper), 4)
            s = pd.to_numeric(working[col], errors="coerce")
            target_rows = row_mask if method == "isolation_forest" else s.notna()
            to_cap = target_rows & s.notna() & ((s < cap_lower) | (s > cap_upper))
            if to_cap.any():
                cells_winsorized += int(to_cap.sum())
                working.loc[to_cap, col] = s.loc[to_cap].clip(
                    lower=cap_lower, upper=cap_upper
                )

    cells_imputed_now = 0
    if apply_imputation_now:
        for col in numeric_cols:
            null_mask = working[col].isna()
            if null_mask.any():
                s = pd.to_numeric(working[col], errors="coerce")
                if numeric_imputation == "mean":
                    fill_val = s.mean()
                elif numeric_imputation == "most_frequent":
                    modes = s.mode(dropna=True)
                    fill_val = modes.iloc[0] if not modes.empty else 0.0
                else:
                    fill_val = s.median()
                if pd.notna(fill_val):
                    working.loc[null_mask, col] = fill_val
                    cells_imputed_now += int(null_mask.sum())

        for col in categorical_cols:
            null_mask = working[col].isna()
            if null_mask.any():
                if categorical_imputation == "constant":
                    fill_val = "Missing"
                else:
                    modes = working[col].mode(dropna=True)
                    fill_val = modes.iloc[0] if not modes.empty else "Missing"
                working.loc[null_mask, col] = fill_val
                cells_imputed_now += int(null_mask.sum())

    preprocessing_config = {
        "outlier_method": method,
        "outlier_action": action,
        "iqr_multiplier": iqr_multiplier,
        "zscore_threshold": zscore_threshold,
        "contamination": contamination,
        "numeric_imputation": numeric_imputation,
        "categorical_imputation": categorical_imputation,
        "categorical_encoding": categorical_encoding,
        "imputation_mode": (
            "eager_dataset_level" if apply_imputation_now else "leak_free_pipeline_train_only"
        ),
    }

    audit_log = {
        "rows_before": rows_before,
        "rows_after": int(len(working)),
        "rows_dropped_outliers": int(rows_dropped_outliers),
        "cells_winsorized": int(cells_winsorized),
        "cells_imputed_now": int(cells_imputed_now),
        "outlier_method": method,
        "outlier_action": action,
        "imputation_deferred_to_pipeline": not apply_imputation_now,
        "outlier_columns": column_reports,
        "preview": _safe_preview(working, rows=5),
    }

    return working, audit_log, preprocessing_config


def build_sklearn_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    numeric_imputation: NumericImputeStrategy = "median",
    categorical_imputation: CategoricalImputeStrategy = "most_frequent",
    categorical_encoding: CategoricalEncodingStrategy = "onehot",
    scaler: ScalerType = "none",
) -> ColumnTransformer:
    """
    Build a leakage-free Scikit-Learn ColumnTransformer to be fitted strictly
    on X_train inside model training and Module 4 A/B feature scaling runs.
    """
    transformers: list[tuple[str, Any, list[str]]] = []

    if numeric_cols:
        num_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy=numeric_imputation)),
        ]
        if scaler == "standard":
            num_steps.append(("scaler", StandardScaler()))
        elif scaler == "minmax":
            num_steps.append(("scaler", MinMaxScaler()))
        transformers.append(("num", Pipeline(steps=num_steps), numeric_cols))

    if categorical_cols:
        cat_imputer = (
            SimpleImputer(strategy="constant", fill_value="Missing")
            if categorical_imputation == "constant"
            else SimpleImputer(strategy="most_frequent")
        )
        cat_encoder = (
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            if categorical_encoding == "ordinal"
            else OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        )
        cat_steps: list[tuple[str, Any]] = [
            ("imputer", cat_imputer),
            ("encoder", cat_encoder),
        ]
        transformers.append(("cat", Pipeline(steps=cat_steps), categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def verify_leakage_free_pipeline(
    df: pd.DataFrame,
    target_column: str,
    excluded_columns: list[str] | None = None,
    preprocessing_config: dict[str, Any] | None = None,
    test_size: float = 0.2,
    scaler: ScalerType = "none",
) -> dict[str, Any]:
    """
    Dry-run the leakage-free train/test split and fit the ColumnTransformer
    strictly on X_train before transforming X_test.
    """
    if not target_column or target_column not in df.columns:
        raise ValueError("A valid target_column is required to verify the ML pipeline.")

    working = df.dropna(subset=[target_column]).copy()
    if len(working) < 5:
        raise ValueError("Dataset needs at least 5 non-null target rows for train/test splitting.")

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

    preprocessor = build_sklearn_preprocessor(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        numeric_imputation=cfg.get("numeric_imputation", "median"),
        categorical_imputation=cfg.get("categorical_imputation", "most_frequent"),
        categorical_encoding=cfg.get("categorical_encoding", "onehot"),
        scaler=scaler,
    )

    # Fit strictly on X_train to prevent data leakage
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    try:
        output_features = list(preprocessor.get_feature_names_out())
    except Exception:
        output_features = [f"feature_{i}" for i in range(X_train_transformed.shape[1])]

    return {
        "status": "verified",
        "leakage_free": True,
        "task_type": task_type,
        "task_detail": task_detail,
        "scaler": scaler,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "stratified": stratify_y is not None,
        "input_numeric_features": numeric_cols,
        "input_categorical_features": categorical_cols,
        "transformed_feature_count": int(X_train_transformed.shape[1]),
        "transformed_feature_names": output_features[:30],
        "train_nulls_remaining": int(np.isnan(X_train_transformed).sum()),
        "test_nulls_remaining": int(np.isnan(X_test_transformed).sum()),
    }