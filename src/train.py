"""Rebuild the Walmart training data and train chronologically validated models."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder

if __package__:
    from .utils import preprocess_input
else:
    from utils import preprocess_input


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
FINAL_TRAIN_PATH = DATA_DIR / "final_train.csv"
TARGET = "Weekly_Sales"
DATE = "Date"
RAW_FEATURES = ["Dept", "Size", "Store", "CPI", "Week", "Unemployment", "Type"]
EXPECTED_FEATURE_COUNT = 9


def build_final_training_data(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Recreate final_train.csv using the cleaning notebook's source data and steps."""
    required_paths = [
        data_dir / "train.csv",
        data_dir / "stores.csv",
        data_dir / "features.csv",
    ]
    missing_paths = [path for path in required_paths if not path.is_file()]
    if missing_paths:
        missing = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"Required source datasets are missing: {missing}")

    sales = pd.read_csv(required_paths[0])
    stores = pd.read_csv(required_paths[1])
    features = pd.read_csv(required_paths[2])

    sales = sales.merge(stores, on="Store", how="left", validate="many_to_one")
    sales = sales.merge(
        features,
        on=["Store", "Date", "IsHoliday"],
        how="left",
        validate="many_to_one",
    )

    markdown_columns = [f"MarkDown{i}" for i in range(1, 6)]
    sales[markdown_columns] = sales[markdown_columns].fillna(0)
    sales[DATE] = pd.to_datetime(sales[DATE])
    sales = sales.sort_values(["Store", DATE])
    sales[["CPI", "Unemployment"]] = (
        sales.groupby("Store")[["CPI", "Unemployment"]].ffill()
    )
    sales["IsHoliday"] = sales["IsHoliday"].astype(int)
    sales["Year"] = sales[DATE].dt.year
    sales["Month"] = sales[DATE].dt.month
    sales["Week"] = sales[DATE].dt.isocalendar().week.astype(int)
    sales = sales.sort_values(["Store", DATE])

    if sales.isna().any().any():
        missing_counts = sales.isna().sum()
        missing_counts = missing_counts[missing_counts.gt(0)].to_dict()
        raise ValueError(f"Missing values remain after notebook preprocessing: {missing_counts}")
    return sales


def chronological_split(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by whole dates at the nearest 70% and 85% cumulative row boundaries."""
    if DATE not in frame or TARGET not in frame:
        raise ValueError(f"Input data must contain {DATE!r} and {TARGET!r}.")

    ordered = frame.copy()
    ordered[DATE] = pd.to_datetime(ordered[DATE])
    date_counts = ordered.groupby(DATE, sort=True).size()
    date_count = len(date_counts)
    if date_count < 3:
        raise ValueError("At least three unique dates are required for chronological splitting.")

    cumulative_rows = date_counts.cumsum().to_numpy()

    def nearest_boundary(target_rows: float, first: int, last: int) -> int:
        boundaries = np.arange(first, last + 1)
        row_counts = cumulative_rows[boundaries - 1]
        return int(boundaries[np.abs(row_counts - target_rows).argmin()])

    train_end = nearest_boundary(len(ordered) * 0.70, 1, date_count - 2)
    validation_end = nearest_boundary(
        len(ordered) * 0.85, train_end + 1, date_count - 1
    )
    dates = date_counts.index

    train = ordered[ordered[DATE].isin(dates[:train_end])].copy()
    validation = ordered[
        ordered[DATE].isin(dates[train_end:validation_end])
    ].copy()
    test = ordered[ordered[DATE].isin(dates[validation_end:])].copy()
    return train, validation, test


def encode_splits(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    OneHotEncoder,
    list[str],
]:
    """Fit the Type encoder on training rows and preserve training feature order."""
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoder.fit(train[["Type"]])
    encoded_columns = list(encoder.get_feature_names_out(["Type"]))

    def transform(partition: pd.DataFrame) -> pd.DataFrame:
        features = partition[RAW_FEATURES].drop(columns=["Type"]).reset_index(drop=True)
        encoded = pd.DataFrame(
            encoder.transform(partition[["Type"]]),
            columns=encoded_columns,
        )
        return pd.concat([features, encoded], axis=1)

    train_features = transform(train)
    validation_features = transform(validation)
    test_features = transform(test)
    feature_names = list(train_features.columns)
    if not (
        list(validation_features.columns)
        == list(test_features.columns)
        == feature_names
    ):
        raise ValueError("Training, validation, and test feature order is inconsistent.")
    if len(feature_names) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} model features, got {len(feature_names)}: "
            f"{feature_names}"
        )
    return (
        train_features,
        validation_features,
        test_features,
        encoder,
        feature_names,
    )


def regression_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
    }


def save_verified_artifacts(
    model: RandomForestRegressor,
    encoder: OneHotEncoder,
    feature_names: list[str],
    metrics: dict[str, float],
    sample: pd.Series,
    model_dir: Path = MODEL_DIR,
) -> float:
    """Stage, reload, and smoke-test all artifacts before replacing deployed files."""
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_names = {
        "best_model_top.pkl": model,
        "encoder_top.pkl": encoder,
        "model_top_features.pkl": feature_names,
        "raw_top_features.pkl": RAW_FEATURES,
    }

    with tempfile.TemporaryDirectory(prefix=".training-stage-", dir=model_dir) as stage:
        stage_dir = Path(stage)
        for filename, artifact in artifact_names.items():
            joblib.dump(artifact, stage_dir / filename, compress=3)
        metrics_path = stage_dir / "model_metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

        staged_model = joblib.load(stage_dir / "best_model_top.pkl")
        staged_encoder = joblib.load(stage_dir / "encoder_top.pkl")
        staged_features = joblib.load(stage_dir / "model_top_features.pkl")
        staged_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if staged_features != list(staged_model.feature_names_in_):
            raise ValueError("Staged model feature names/order do not match the feature artifact.")
        if staged_metrics != metrics:
            raise ValueError("Staged evaluation metrics do not match the test results.")
        encoded_columns = list(staged_encoder.get_feature_names_out(["Type"]))
        if staged_features[-len(encoded_columns) :] != encoded_columns:
            raise ValueError("Staged encoder output order does not match model features.")

        deployment_payload = {
            "Dept": int(sample["Dept"]),
            "Size": float(sample["Size"]),
            "Store": int(sample["Store"]),
            "CPI": float(sample["CPI"]),
            "Week": int(sample["Week"]),
            "Unemployment": float(sample["Unemployment"]),
            "Type": str(sample["Type"]),
        }
        inference_frame = preprocess_input(
            deployment_payload, staged_encoder, staged_features
        )
        if list(inference_frame.columns) != staged_features:
            raise ValueError("Deployment preprocessing returned the wrong feature order.")
        prediction = float(staged_model.predict(inference_frame)[0])
        if not np.isfinite(prediction):
            raise ValueError("Deployment smoke test returned a non-finite prediction.")

        for filename in (*artifact_names, "model_metrics.json"):
            os.replace(stage_dir / filename, model_dir / filename)

    return prediction


def run_training(rebuild_data: bool = False) -> dict[str, object]:
    if sys.version_info[:2] != (3, 11) or sklearn.__version__ != "1.7.2":
        raise RuntimeError(
            "Artifact training requires Python 3.11 and scikit-learn 1.7.2; "
            f"found Python {sys.version_info.major}.{sys.version_info.minor} "
            f"and scikit-learn {sklearn.__version__}."
        )

    if rebuild_data or not FINAL_TRAIN_PATH.is_file():
        frame = build_final_training_data()
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        frame.to_csv(FINAL_TRAIN_PATH, index=False)
        print(f"Recreated {FINAL_TRAIN_PATH} from train.csv, stores.csv, and features.csv.")
    else:
        frame = pd.read_csv(FINAL_TRAIN_PATH, parse_dates=[DATE])
        frame["Year"] = frame[DATE].dt.year
        frame["Month"] = frame[DATE].dt.month
        frame["Week"] = frame[DATE].dt.isocalendar().week.astype(int)

    train, validation, test = chronological_split(frame)
    (
        x_train,
        x_validation,
        x_test,
        encoder,
        feature_names,
    ) = encode_splits(train, validation, test)
    y_train = train[TARGET].reset_index(drop=True)
    y_validation = validation[TARGET].reset_index(drop=True)
    y_test = test[TARGET].reset_index(drop=True)

    selected_name = "random_forest_top_features"
    selected_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        random_state=42,
        n_jobs=2,
    )
    print(f"Fitting {selected_name}")
    selected_model.fit(x_train, y_train)

    validation_metrics = regression_metrics(
        y_validation, selected_model.predict(x_validation)
    )
    test_prediction = selected_model.predict(x_test)
    test_metrics = regression_metrics(y_test, test_prediction)
    deployment_prediction = save_verified_artifacts(
        selected_model,
        encoder,
        feature_names,
        test_metrics,
        train.iloc[0],
    )

    print("\nChronological split:")
    for name, partition in (
        ("Training", train),
        ("Validation", validation),
        ("Test", test),
    ):
        print(
            f"  {name}: {partition[DATE].min().date()} through "
            f"{partition[DATE].max().date()} "
            f"({len(partition):,} rows, {len(partition) / len(frame):.1%})"
        )
    print(f"\nEncoded features ({len(feature_names)}): {feature_names}")
    print(
        "\nValidation results: "
        f"MAE={validation_metrics['MAE']:.2f}, "
        f"RMSE={validation_metrics['RMSE']:.2f}, "
        f"R2={validation_metrics['R2']:.4f}"
    )
    print(
        "Untouched test results: "
        f"MAE={test_metrics['MAE']:.2f}, RMSE={test_metrics['RMSE']:.2f}, "
        f"R2={test_metrics['R2']:.4f}"
    )
    print(f"Deployment payload smoke-test prediction: {deployment_prediction:.2f}")
    print(f"Verified artifacts saved to {MODEL_DIR}")

    return {
        "selected_model": selected_name,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "feature_names": feature_names,
        "split_ranges": {
            name: (partition[DATE].min(), partition[DATE].max())
            for name, partition in (
                ("train", train),
                ("validation", validation),
                ("test", test),
            )
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild-data",
        action="store_true",
        help="Regenerate data/final_train.csv from the three source CSVs.",
    )
    args = parser.parse_args()
    run_training(rebuild_data=args.rebuild_data)


if __name__ == "__main__":
    main()
