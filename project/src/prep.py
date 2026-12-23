"""Reusable cleaning and preprocessing steps for the UCI Bike Sharing data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "cnt"
REQUIRED_COLUMNS = {
    "dteday", "season", "yr", "mnth", "hr", "holiday", "weekday",
    "workingday", "weathersit", "temp", "atemp", "hum", "windspeed", TARGET,
}
NUMERIC_COLUMNS = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday",
                   "weathersit", "temp", "atemp", "hum", "windspeed"]
CATEGORICAL_COLUMNS = ["season", "yr", "mnth", "hr", "holiday", "weekday",
                       "workingday", "weathersit", "month_name", "day_of_week", "is_weekend"]
MISSING_INDICATORS = [f"{column}_missing" for column in NUMERIC_COLUMNS]


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required Bike Sharing columns and numeric values."""
    if df.empty:
        raise ValueError("Input dataset is empty")
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    result = df.copy()
    for column in NUMERIC_COLUMNS + [TARGET]:
        try:
            result[column] = pd.to_numeric(result[column], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Column {column!r} contains invalid numeric values") from exc
    parsed = pd.to_datetime(result["dteday"], errors="coerce")
    if parsed.isna().any():
        raise ValueError("Column 'dteday' contains invalid dates")
    if (result[TARGET] < 0).any():
        raise ValueError("Target 'cnt' must be non-negative")
    return result


def fix_types(df: pd.DataFrame) -> pd.DataFrame:
    """Parse dates and normalize numeric columns to explicit numeric types."""
    result = df.copy()
    result["dteday"] = pd.to_datetime(result["dteday"], errors="raise")
    for column in NUMERIC_COLUMNS + [TARGET]:
        result[column] = pd.to_numeric(result[column], errors="raise")
    return result


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Add missingness indicators and median-impute numeric input columns."""
    result = df.copy()
    for column in NUMERIC_COLUMNS:
        result[f"{column}_missing"] = result[column].isna().astype("int8")
        if result[column].isna().any():
            result[column] = result[column].fillna(result[column].median())
    return result


def handle_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce documented [0, 1] bounds for normalized weather measurements.

    Unlike sample-estimated IQR bounds, these physical encoding limits do not
    learn from the test set. Rental-count peaks are retained as real observations.
    """
    result = df.copy()
    for column in ["temp", "atemp", "hum", "windspeed"]:
        result[column] = result[column].clip(0, 1)
    return result


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create calendar features from the date and hour columns."""
    result = df.copy()
    result["month_name"] = result["dteday"].dt.month_name()
    result["day_of_week"] = result["dteday"].dt.day_name()
    result["is_weekend"] = (result["dteday"].dt.dayofweek >= 5).astype("int8")
    result["rush_hour"] = result["hr"].isin([7, 8, 9, 16, 17, 18]).astype("int8")
    return result


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply validated type conversion, deduplication, cleaning and features."""
    result = (df.pipe(validate)
              .pipe(fix_types)
              .drop_duplicates()
              .pipe(handle_missing)
              .pipe(handle_outliers)
              .pipe(add_features))
    return result


def build_preprocessor(categorical_columns: list[str] | None = None,
                       numeric_columns: list[str] | None = None) -> ColumnTransformer:
    """Build preprocessing; callers must fit it on training data only."""
    categorical = categorical_columns or CATEGORICAL_COLUMNS + ["rush_hour"]
    numeric = numeric_columns or ["temp", "atemp", "hum", "windspeed"] + MISSING_INDICATORS
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                             ("scaler", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                 ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("numeric", numeric_pipe, numeric),
                              ("categorical", categorical_pipe, categorical)],
                             remainder="drop", verbose_feature_names_out=False)
