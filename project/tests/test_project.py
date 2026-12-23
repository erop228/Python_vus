from pathlib import Path

import pandas as pd
import pytest

from src.prep import TARGET, build_preprocessor, clean, validate
from src.report import make_report


DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "bike_hour.csv"


def test_validate_reports_missing_required_columns():
    with pytest.raises(ValueError, match="Missing required columns"):
        validate(pd.DataFrame({"cnt": [1]}))


def test_clean_adds_calendar_features_and_removes_duplicates():
    raw = pd.read_csv(DATA).head(10)
    result = clean(pd.concat([raw, raw.iloc[[0]]], ignore_index=True))
    assert len(result) == len(raw)
    assert {"month_name", "day_of_week", "is_weekend", "rush_hour"} <= set(result.columns)
    assert result[TARGET].notna().all()


def test_report_writes_expected_artifacts(tmp_path):
    output = tmp_path / "report"
    make_report(DATA, output)
    expected = {"report.xlsx", "summary.csv", "cleaned.csv", "X_train.csv",
                "X_test.csv", "y_train.csv", "y_test.csv", "preprocessor.joblib", "eda.png"}
    assert expected <= {path.name for path in output.iterdir()}
    assert pd.read_csv(output / "X_train.csv").shape[1] == pd.read_csv(output / "X_test.csv").shape[1]
    assert "casual" not in pd.read_csv(output / "X_train.csv", nrows=1).columns


def test_preprocessor_fits_and_transforms():
    clean_data = clean(pd.read_csv(DATA).head(30))
    categorical = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday",
                   "weathersit", "month_name", "day_of_week", "is_weekend", "rush_hour"]
    numeric = ["temp", "atemp", "hum", "windspeed"]
    preprocessor = build_preprocessor(categorical, numeric)
    train = clean_data[categorical + numeric]
    transformed = preprocessor.fit_transform(train)
    assert transformed.shape[0] == len(train)
