"""Command-line data profiling and train/test preparation report."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.prep import MISSING_INDICATORS, TARGET, build_preprocessor, clean


def _quality(df: pd.DataFrame) -> pd.DataFrame:
    """Return a compact dataset quality profile."""
    numeric = df.select_dtypes(include="number")
    outliers = {}
    for column in numeric:
        q1, q3 = numeric[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers[column] = int(((numeric[column] < q1 - 1.5 * iqr) |
                                (numeric[column] > q3 + 1.5 * iqr)).sum())
    return pd.DataFrame({
        "rows": [len(df)],
        "columns": [df.shape[1]],
        "missing_cells": [int(df.isna().sum().sum())],
        "missing_share": [float(df.isna().mean().mean())],
        "duplicate_rows": [int(df.duplicated().sum())],
        "iqr_outliers_numeric_total": [sum(outliers.values())],
    })


def make_report(source: str | Path, target: str | Path) -> Path:
    """Prepare the Bike Sharing data and save spreadsheet, CSV, model inputs and plots."""
    source_path = Path(source)
    output = Path(target)
    output.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(source_path)
    before = _quality(raw)
    cleaned = clean(raw)
    after = _quality(cleaned)

    feature_columns = [column for column in cleaned.columns
                       if column not in {TARGET, "instant", "dteday", "casual", "registered"}
                       and column not in MISSING_INDICATORS]
    X = cleaned[feature_columns].copy()
    y = cleaned[TARGET].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    categorical = [column for column in feature_columns
                   if column in {"season", "yr", "mnth", "hr", "holiday", "weekday",
                                 "workingday", "weathersit", "month_name", "day_of_week",
                                 "is_weekend", "rush_hour"}]
    numeric = [column for column in feature_columns if column not in categorical]
    preprocessor = build_preprocessor(categorical, numeric)
    X_train_ready = preprocessor.fit_transform(X_train)
    X_test_ready = preprocessor.transform(X_test)
    names = preprocessor.get_feature_names_out()
    if hasattr(X_train_ready, "toarray"):
        X_train_ready = X_train_ready.toarray()
        X_test_ready = X_test_ready.toarray()

    summary = (cleaned.groupby("month_name", observed=True)
               .agg(rides_mean=(TARGET, "mean"), rides_median=(TARGET, "median"),
                    rows=(TARGET, "size")).reset_index())
    feature_table = pd.DataFrame({"feature": feature_columns,
                                  "dtype": [str(cleaned[c].dtype) for c in feature_columns],
                                  "role": ["categorical" if c in categorical else "numeric"
                                           for c in feature_columns]})
    report_path = output / "report.xlsx"
    with pd.ExcelWriter(report_path, engine="openpyxl") as writer:
        before.to_excel(writer, sheet_name="quality_before", index=False, freeze_panes=(1, 0))
        after.to_excel(writer, sheet_name="quality_after", index=False, freeze_panes=(1, 0))
        summary.to_excel(writer, sheet_name="summary", index=False, freeze_panes=(1, 0))
        feature_table.to_excel(writer, sheet_name="features", index=False, freeze_panes=(1, 0))
    summary.to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    cleaned.to_csv(output / "cleaned.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(X_train_ready, columns=names).to_csv(output / "X_train.csv", index=False)
    pd.DataFrame(X_test_ready, columns=names).to_csv(output / "X_test.csv", index=False)
    y_train.to_csv(output / "y_train.csv", index=False, header=True)
    y_test.to_csv(output / "y_test.csv", index=False, header=True)
    joblib.dump(preprocessor, output / "preprocessor.joblib")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    cleaned[TARGET].plot.hist(bins=40, ax=axes[0], title="Hourly rental count")
    cleaned.groupby("hr", observed=True)[TARGET].mean().plot(ax=axes[1], marker="o",
                                                               title="Mean rentals by hour")
    axes[0].set_xlabel("cnt")
    axes[1].set_xlabel("hour")
    fig.tight_layout()
    fig.savefig(output / "eda.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return report_path


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python src/report.py data/raw/data.csv reports")
    make_report(sys.argv[1], sys.argv[2])
