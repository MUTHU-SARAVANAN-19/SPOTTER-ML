from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
TARGET = "posted_rate"
TRAIN_START = pd.Timestamp("2025-01-01")
TEST_MONTHS = (pd.Timestamp("2025-08-01"), pd.Timestamp("2025-09-01"))


def load_development_data(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"])
    cutoff = TEST_MONTHS[-1] + pd.offsets.MonthBegin()
    frame = frame.loc[frame["date"].ge(TRAIN_START) & frame["date"].lt(cutoff)].copy()
    for column in ("distance", TARGET):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[column]).all():
            raise ValueError(f"{column} must be finite for all development loads")
    if frame["distance"].le(0).any():
        raise ValueError("distance must be positive for all development loads")
    return frame


def predict_baseline(train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    rate_per_mile = train[TARGET] / train["distance"]
    by_equipment = rate_per_mile.groupby(train["equipment"]).median()
    test_rates = test["equipment"].map(by_equipment).fillna(rate_per_mile.median())
    return test_rates * test["distance"]


def predict_catboost(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    from catboost import CatBoostRegressor

    categories = ["pickup", "delivery", "equipment"]
    columns = categories + ["distance", "weight"]

    def features(frame: pd.DataFrame) -> pd.DataFrame:
        inputs = frame[columns].copy()
        inputs[categories] = inputs[categories].fillna("").astype(str)
        inputs["weekday"] = frame["date"].dt.dayofweek
        return inputs

    model = CatBoostRegressor(
        iterations=500,
        loss_function="RMSE",
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(features(train), train[TARGET], cat_features=categories)
    return model.predict(features(test))


def evaluate(frame: pd.DataFrame, predict) -> pd.DataFrame:
    rows = []
    for month in TEST_MONTHS:
        next_month = month + pd.offsets.MonthBegin()
        dates = frame["date"]
        train = frame.loc[dates.lt(month)]
        test = frame.loc[dates.ge(month) & dates.lt(next_month)]
        if train.empty or test.empty:
            raise ValueError(f"Missing training or evaluation loads for {month:%Y-%m}")
        errors = predict(train, test) - test[TARGET].to_numpy()
        rows.append(
            {
                "training_start": TRAIN_START.date(),
                "training_end": (month - pd.Timedelta(days=1)).date(),
                "test_month": month.strftime("%Y-%m"),
                "train_loads": len(train),
                "test_loads": len(test),
                "mae_usd": np.abs(errors).mean(),
                "rmse_usd": np.sqrt(np.square(errors).mean()),
            }
        )
    return pd.DataFrame(rows)


def print_results(label: str, results: pd.DataFrame) -> None:
    for row in results.itertuples(index=False):
        print(f"{label} {row.test_month} | MAE ${row.mae_usd:,.2f} | RMSE ${row.rmse_usd:,.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate freight rates on August and September 2025.")
    default_data = ROOT / "data" / "train_test.csv"
    if not default_data.is_file():
        default_data = ROOT / "data" / "train-test.csv"
    parser.add_argument("--data", type=Path, default=default_data)
    parser.add_argument("--catboost", action="store_true", help="Also evaluate CatBoost on identical splits.")
    args = parser.parse_args()

    frame = load_development_data(args.data)
    baseline = evaluate(frame, predict_baseline)
    baseline.to_csv(ROOT / "baseline_results.csv", index=False, float_format="%.6f")
    print_results("Baseline", baseline)

    if args.catboost:
        catboost = evaluate(frame, predict_catboost)
        print_results("CatBoost", catboost)
        comparison = baseline.merge(
            catboost,
            on=["training_start", "training_end", "test_month", "train_loads", "test_loads"],
            suffixes=("_baseline", "_catboost"),
            validate="one_to_one",
        )
        comparison.to_csv(ROOT / "catboost_comparison.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
