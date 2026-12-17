"""Chronological freight-rate backtesting, holdout evaluation, and inference."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from baseline import TARGET, TEST_MONTHS, TRAIN_START, predict_baseline


SEED = 42
OCTOBER = pd.Timestamp("2025-10-01")
NOVEMBER = pd.Timestamp("2025-11-01")
CATEGORICAL = ["pickup", "delivery", "equipment"]
REDUCED = CATEGORICAL + ["distance", "weight"]
FULL = REDUCED + ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index"]
FEATURES = {"reduced": REDUCED, "no_quote": FULL, "with_quote": FULL + ["quote_signal"]}
MODEL_SETTINGS = {
    "catboost": {
        "iterations": 500, "depth": 6, "learning_rate": 0.05, "loss_function": "RMSE",
        "random_seed": SEED, "thread_count": 4, "verbose": False, "allow_writing_files": False,
    },
    "lightgbm": {
        "n_estimators": 500, "num_leaves": 31, "learning_rate": 0.05, "objective": "regression",
        "random_state": SEED, "n_jobs": 4, "verbosity": -1, "deterministic": True,
        "force_col_wise": True,
    },
}
FILES = {
    "train": ("train_test.csv", "train-test.csv", "train-test(1).csv"),
    "validation": ("validation.csv", "validation(1).csv"),
    "template": ("validation_predictions_template.csv", "validation-predictions-template.csv",
                 "validation-predictions-template(1).csv"),
    "december": ("december_chart_inputs.csv", "december-chart-inputs.csv", "december-chart-inputs(1).csv"),
}
EXPECTED_IDS = {f"TE-{index:06d}" for index in range(1, 12_001)}
VERSIONS = ("numpy", "pandas", "matplotlib", "scipy", "reportlab", "catboost", "lightgbm", "scikit-learn")


def input_path(folder: Path, kind: str) -> Path:
    for name in FILES[kind]:
        path = folder / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing {kind} input in {folder}. Expected one of {', '.join(FILES[kind])}.")


def read_loads(path: Path, before: pd.Timestamp | None = None) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
    if frame["date"].isna().any():
        raise ValueError(f"{path.name} has missing dates")
    if before is not None:
        frame = frame.loc[frame["date"].lt(before)].copy()
    if "load_id" in frame and (frame["load_id"].isna().any() or not frame["load_id"].is_unique):
        raise ValueError(f"{path.name} has missing or duplicate load IDs")
    for column in ("distance", TARGET):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
            if not np.isfinite(frame[column]).all() or frame[column].le(0).any():
                raise ValueError(f"{path.name} has invalid or non-positive {column}")
    return frame


def model_inputs(frame: pd.DataFrame, variant: str) -> pd.DataFrame:
    columns = FEATURES[variant]
    inputs = frame.loc[:, columns].copy()
    for column in CATEGORICAL:
        inputs[column] = inputs[column].astype("string").fillna("<missing>").astype(str)
    for column in columns[len(CATEGORICAL):]:
        numbers = pd.to_numeric(inputs[column], errors="coerce").astype(float)
        inputs[column] = numbers.where(np.isfinite(numbers))
    inputs["weight"] = inputs["weight"].where(inputs["weight"].gt(0))
    inputs["weekday"] = frame["date"].dt.dayofweek
    return inputs


def model_predict(train: pd.DataFrame, test: pd.DataFrame, variant: str, config: dict) -> np.ndarray:
    if variant == "baseline":
        return predict_baseline(train, test).to_numpy(dtype=float)

    train_inputs = model_inputs(train, variant)
    test_inputs = model_inputs(test, variant)
    if config["backend"] == "catboost":
        from catboost import CatBoostRegressor

        model = CatBoostRegressor(**config["settings"])
        model.fit(train_inputs, train[TARGET], cat_features=CATEGORICAL)
    else:
        from lightgbm import LGBMRegressor

        for column in CATEGORICAL:
            train_inputs[column] = train_inputs[column].astype("category")
            test_inputs[column] = pd.Categorical(test_inputs[column], categories=train_inputs[column].cat.categories)
        model = LGBMRegressor(**config["settings"])
        model.fit(train_inputs, train[TARGET], categorical_feature=CATEGORICAL)
    return np.asarray(model.predict(test_inputs), dtype=float)


def split(frame: pd.DataFrame, month: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = frame["date"]
    train = frame.loc[dates.ge(TRAIN_START) & dates.lt(month)]
    test = frame.loc[dates.ge(month) & dates.lt(month + pd.offsets.MonthBegin())]
    expected = {8: (33_718, 4_759), 9: (38_477, 4_670), 10: (43_147, 4_853)}[month.month]
    if (len(train), len(test)) != expected:
        raise ValueError(f"{month:%Y-%m}: expected {expected} train/evaluation loads, got {(len(train), len(test))}")
    return train, test


def metrics(errors: np.ndarray) -> dict:
    if not np.isfinite(errors).all():
        raise ValueError("Non-finite evaluation errors")
    return {
        "mae_usd": float(np.mean(np.abs(errors))),
        "rmse_usd": float(np.sqrt(np.mean(np.square(errors)))),
        "mean_error_usd": float(np.mean(errors)),
    }


def evaluate(train: pd.DataFrame, test: pd.DataFrame, variant: str, config: dict) -> tuple[dict, np.ndarray]:
    errors = model_predict(train, test, variant, config) - test[TARGET].to_numpy()
    result = {
        "backend": "median" if variant == "baseline" else config["backend"],
        "model": variant,
        "training_start": train["date"].min().date(),
        "training_end": train["date"].max().date(),
        "evaluation_start": test["date"].min().date(),
        "evaluation_end": test["date"].max().date(),
        "train_loads": len(train),
        "test_loads": len(test),
        **metrics(errors),
    }
    print(f"{result['evaluation_start']:%Y-%m} {variant:>10} ({result['backend']}): "
          f"MAE ${result['mae_usd']:,.2f}, RMSE ${result['rmse_usd']:,.2f}", flush=True)
    return result, errors


def versions() -> dict:
    result = {"python": platform.python_version()}
    for package in VERSIONS:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return result


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_digests() -> dict:
    root = Path(__file__).resolve().parent
    return {filename: file_digest(root / filename) for filename in ("spotter.py", "baseline.py")}


def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def print_versions(backend: str) -> dict:
    runtime = versions()
    if backend not in runtime:
        raise SystemExit(f"{backend} is unavailable in this interpreter. Install the requirements before comparing.")
    print(json.dumps(runtime), flush=True)
    return runtime


def compare(frame: pd.DataFrame, path: Path, output: Path, backend: str) -> None:
    runtime = print_versions(backend)
    config = {"backend": backend, "settings": MODEL_SETTINGS[backend]}
    development = frame.loc[frame["date"].lt(OCTOBER)]
    rows = []
    coverage = {}
    for month in TEST_MONTHS:
        train, test = split(development, month)
        coverage[month.strftime("%Y-%m")] = category_coverage(train, test)
        for variant in ("baseline", *FEATURES):
            result, _ = evaluate(train, test, variant, config)
            rows.append(result)
    comparison = pd.DataFrame(rows)
    means = comparison.groupby("model")[["mae_usd", "rmse_usd"]].mean()
    # Quote provenance is unknown. Keep its scores diagnostic and choose among the other candidates.
    eligible = means.loc[["baseline", "reduced", "no_quote"]].sort_values(["mae_usd", "rmse_usd"])
    config.update({
        "submission": eligible.index[0], "chart": "reduced", "seed": SEED,
        "rule": "Lowest mean August and September MAE among eligible candidates, then lowest mean RMSE. "
                "Quote-signal features are diagnostic only because their pre-quote provenance is unverified. "
                "The chart uses the reduced feature set supplied for its scenario.",
        "development_means": means.to_dict(orient="index"),
        "train_sha256": file_digest(path), "code_sha256": source_digests(), "versions": runtime,
    })
    comparison.to_csv(output / "model_comparison.csv", index=False, float_format="%.8f")
    save_json(output / "development_audit.json", {"train": profile(development), "category_coverage": coverage})
    save_json(output / "model_selection.json", config)
    print(f"Frozen before October: submission={config['submission']}, chart={config['chart']}", flush=True)


def load_selection(path: Path, output: Path) -> dict:
    config = json.loads((output / "model_selection.json").read_text(encoding="utf-8"))
    if config["train_sha256"] != file_digest(path) or config["code_sha256"] != source_digests():
        raise ValueError("Input or model code differs from the frozen comparison. Use the matching run.")
    runtime = print_versions(config["backend"])
    for name in ("python", "numpy", "pandas", config["backend"]):
        if runtime[name] != config["versions"][name]:
            raise ValueError(f"{name} differs from the frozen comparison environment")
    return config


def holdout(frame: pd.DataFrame, output: Path, config: dict) -> None:
    train, test = split(frame, OCTOBER)
    results = []
    segments = []
    bands = pd.cut(test["distance"], [0, 250, 500, 1000, np.inf],
                   labels=["<=250", "250-500", "500-1000", ">1000"])
    for variant in dict.fromkeys(("baseline", config["chart"], config["submission"])):
        result, errors = evaluate(train, test, variant, config)
        roles = [role for role in ("chart", "submission") if config[role] == variant]
        results.append({**result, "role": "+".join(roles) or "benchmark"})
        signed_errors = pd.Series(errors, index=test.index)
        for feature, groups in (("equipment", test["equipment"]), ("distance_miles", bands)):
            for category, values in signed_errors.groupby(groups, observed=True):
                segments.append({"model": variant, "feature": feature, "segment": category,
                                 "loads": len(values), **metrics(values.to_numpy())})
    pd.DataFrame(results).to_csv(output / "october_holdout.csv", index=False, float_format="%.8f")
    pd.DataFrame(segments).to_csv(output / "october_segments.csv", index=False, float_format="%.8f")
    save_json(output / "holdout_run.json", {
        "selection_sha256": file_digest(output / "model_selection.json"),
        "category_coverage": category_coverage(train, test),
    })


def profile(frame: pd.DataFrame) -> dict:
    weight = pd.to_numeric(frame["weight"], errors="coerce")
    entries = {
        "loads": len(frame), "start": str(frame["date"].min().date()), "end": str(frame["date"].max().date()),
        "monthly_counts": {str(month): int(count) for month, count in
                           frame.groupby(frame["date"].dt.to_period("M")).size().items()},
        "missing": {column: int(n) for column, n in frame.isna().sum().items()},
        "invalid_nonblank_weights": int((frame["weight"].notna() & ~np.isfinite(weight)).sum()),
        "nonpositive_weights": int(weight.le(0).sum()),
        "unique_categories": {column: int(frame[column].nunique()) for column in CATEGORICAL},
        "equipment_counts": {str(key): int(value) for key, value in frame["equipment"].value_counts().items()},
        "unique_lanes": len(frame[["pickup", "delivery"]].drop_duplicates()),
    }
    if TARGET in frame:
        rates = frame[TARGET]
        entries["rates"] = {
            "min": float(rates.min()), "median": float(rates.median()),
            "p99": float(rates.quantile(.99)), "max": float(rates.max()),
        }
        if "quote_signal" in frame:
            quote = pd.to_numeric(frame["quote_signal"], errors="coerce") * frame["distance"]
            entries["quote_proxy_mae"] = {
                str(month): float(errors.mean()) for month, errors in (quote - rates).abs().groupby(
                    frame["date"].dt.to_period("M")
                ) if errors.notna().any()
            }
    return entries


def category_coverage(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    unseen = {column: int((~test[column].isin(train[column].dropna())).sum()) for column in CATEGORICAL}
    known_lanes = pd.MultiIndex.from_frame(train[["pickup", "delivery"]].drop_duplicates())
    test_lanes = pd.MultiIndex.from_frame(test[["pickup", "delivery"]])
    unseen["lane"] = int((~test_lanes.isin(known_lanes)).sum())
    return unseen


def positive_rates(rates: np.ndarray, expected: int) -> np.ndarray:
    if rates.shape != (expected,) or not np.isfinite(rates).all():
        raise ValueError("Prediction count mismatch or non-finite predictions")
    return np.maximum(rates, 0.01)


def predict(
    frame: pd.DataFrame, data: Path, output: Path, artifacts: Path, config: dict
) -> None:
    record = json.loads((output / "holdout_run.json").read_text(encoding="utf-8"))
    if record["selection_sha256"] != file_digest(output / "model_selection.json"):
        raise ValueError("Run the October holdout for the frozen configuration before refitting")
    train = frame.loc[frame["date"].ge(TRAIN_START) & frame["date"].lt(NOVEMBER)]
    if len(train) != 48_000 or len(train) != len(frame):
        raise ValueError("The refit requires exactly 48,000 January-October rows")
    validation = read_loads(input_path(data, "validation"))
    if TARGET in validation or not validation["date"].between("2025-11-01", "2025-12-31").all():
        raise ValueError("Expected unlabeled validation loads from November and December 2025")
    template = pd.read_csv(input_path(data, "template"))
    columns = ["load_id", "predicted_rate"]
    if list(template.columns) != columns:
        raise ValueError("Unexpected validation template columns or column order")
    for label, ids in (("template", template["load_id"]), ("validation", validation["load_id"])):
        if len(ids) != len(EXPECTED_IDS) or set(ids) != EXPECTED_IDS:
            raise ValueError(f"{label} does not contain exactly the 12,000 expected IDs")

    december_path = input_path(data, "december")
    december = read_loads(december_path)
    expected_dates = set(pd.date_range("2025-12-01", "2025-12-31"))
    if len(december) != len(expected_dates) or set(december["date"]) != expected_dates:
        raise ValueError("Expected every December day exactly once")
    if list(december.columns) != ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]:
        raise ValueError("Unexpected December scenario columns or order")
    fixed = {"pickup": "Lexington", "delivery": "Fort Wayne", "distance": 360.0,
             "equipment": "Dry Van", "weight": 32000.0}
    if not all(december[column].eq(value).all() for column, value in fixed.items()):
        raise ValueError("December scenario inputs do not match the assessed lane")

    validation_rates = model_predict(train, validation, config["submission"], config)
    lookup = validation[["load_id"]].assign(predicted_rate=positive_rates(validation_rates, len(validation)))
    submission = template[["load_id"]].merge(lookup, on="load_id", how="left", validate="one_to_one", sort=False)
    if not submission["load_id"].equals(template["load_id"]) or submission["predicted_rate"].isna().any():
        raise ValueError("Failed to match the prediction template in order")
    december_rates = model_predict(train, december, config["chart"], config)
    chart_rates = positive_rates(december_rates, len(december))
    december_output = pd.read_csv(december_path, dtype=str, keep_default_na=False)
    december_output["predicted_rate"] = chart_rates

    artifacts.mkdir(parents=True, exist_ok=True)
    submission[columns].to_csv(artifacts / "validation_predictions.csv", index=False, float_format="%.8f")
    december_output.to_csv(artifacts / "december_predictions.csv", index=False, float_format="%.8f")
    save_json(output / "data_audit.json", {
        "train": profile(train), "validation": profile(validation),
        "category_coverage": category_coverage(train, validation),
        "submission_clamped_rates": int(np.count_nonzero(validation_rates < 0.01)),
        "chart_clamped_rates": int(np.count_nonzero(december_rates < 0.01)),
        "december_min_usd": float(chart_rates.min()),
        "december_max_usd": float(chart_rates.max()),
    })
    print(f"Wrote {len(submission):,} template-ordered final rates and {len(december)} December rates")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("compare", "holdout", "predict"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--train", type=Path, help="Override the labeled CSV path.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("."))
    parser.add_argument("--backend", choices=tuple(MODEL_SETTINGS), default="catboost",
                        help="Comparison backend. Later phases read the frozen selection.")
    args = parser.parse_args()
    path = args.train if args.train is not None else input_path(args.data_dir, "train")
    frame = read_loads(path, before=OCTOBER if args.phase == "compare" else None)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "compare":
        compare(frame, path, args.results_dir, args.backend)
    else:
        config = load_selection(path, args.results_dir)
        if args.phase == "holdout":
            holdout(frame, args.results_dir, config)
        else:
            predict(frame, args.data_dir, args.results_dir, args.artifacts_dir, config)


if __name__ == "__main__":
    main()
