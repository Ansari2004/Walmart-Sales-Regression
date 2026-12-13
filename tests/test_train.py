import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder

from src.train import (
    RAW_FEATURES,
    chronological_split,
    encode_splits,
    save_verified_artifacts,
)


class ChronologicalSplitTests(unittest.TestCase):
    def test_splits_whole_dates_at_record_proportions(self):
        frame = pd.DataFrame(
            {
                "Date": [
                    date
                    for date in pd.date_range("2020-01-03", periods=20, freq="W-FRI")
                    for _ in range(10)
                ],
                "Weekly_Sales": range(200),
            }
        )

        train, validation, test = chronological_split(frame)

        self.assertEqual((len(train), len(validation), len(test)), (140, 30, 30))
        self.assertLess(train["Date"].max(), validation["Date"].min())
        self.assertLess(validation["Date"].max(), test["Date"].min())
        self.assertEqual(
            len(pd.concat([train, validation, test]).drop_duplicates()),
            len(frame),
        )


class TrainingEncodingTests(unittest.TestCase):
    def test_encoder_is_fit_on_training_types_and_feature_order_is_shared(self):
        def partition(types):
            return pd.DataFrame(
                {
                    "Store": [1] * len(types),
                    "Dept": [1] * len(types),
                    "IsHoliday": [0] * len(types),
                    "Type": types,
                    "Size": [1000] * len(types),
                    "Temperature": [50.0] * len(types),
                    "Fuel_Price": [2.5] * len(types),
                    **{f"MarkDown{i}": [0.0] * len(types) for i in range(1, 6)},
                    "CPI": [200.0] * len(types),
                    "Unemployment": [7.0] * len(types),
                    "Year": [2012] * len(types),
                    "Month": [1] * len(types),
                    "Week": [1] * len(types),
                    "Weekly_Sales": [100.0] * len(types),
                    "Date": pd.to_datetime(["2012-01-06"] * len(types)),
                }
            )

        train = partition(["A", "B", "C"])
        validation = partition(["A", "D"])
        test = partition(["C", "D"])

        x_train, x_validation, x_test, encoder, feature_names = encode_splits(
            train, validation, test
        )

        self.assertEqual(
            feature_names,
            [
                "Dept",
                "Size",
                "Store",
                "CPI",
                "Week",
                "Unemployment",
                "Type_A",
                "Type_B",
                "Type_C",
            ],
        )
        self.assertEqual(list(encoder.categories_[0]), ["A", "B", "C"])
        self.assertNotIn("Type_D", feature_names)
        self.assertEqual(list(x_train.columns), list(x_validation.columns))
        self.assertEqual(list(x_train.columns), list(x_test.columns))
        self.assertEqual(len(x_validation), 2)


class ArtifactSavingTests(unittest.TestCase):
    def test_saves_and_verifies_model_feature_and_metric_artifacts(self):
        feature_names = [
            "Dept",
            "Size",
            "Store",
            "CPI",
            "Week",
            "Unemployment",
            "Type_A",
            "Type_B",
            "Type_C",
        ]
        features = pd.DataFrame(
            [
                [1, 1000, 1, 200, 1, 7.0, 1, 0, 0],
                [2, 2000, 2, 210, 2, 6.0, 0, 1, 0],
                [3, 3000, 3, 220, 3, 5.0, 0, 0, 1],
            ],
            columns=feature_names,
        )
        model = RandomForestRegressor(n_estimators=2, random_state=42).fit(
            features, [100.0, 200.0, 300.0]
        )
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(
            pd.DataFrame({"Type": ["A", "B", "C"]})
        )
        metrics = {"MAE": 1.0, "RMSE": 2.0, "R2": 0.9}
        sample = pd.Series(
            {
                "Dept": 1,
                "Size": 1000,
                "Store": 1,
                "CPI": 200,
                "Week": 1,
                "Unemployment": 7.0,
                "Type": "A",
            }
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir)
            prediction = save_verified_artifacts(
                model, encoder, feature_names, metrics, sample, model_dir
            )

            self.assertTrue(np.isfinite(prediction))
            self.assertEqual(
                joblib.load(model_dir / "raw_top_features.pkl"), RAW_FEATURES
            )
            self.assertEqual(
                joblib.load(model_dir / "model_top_features.pkl"), feature_names
            )
            self.assertEqual(
                json.loads((model_dir / "model_metrics.json").read_text()),
                metrics,
            )


if __name__ == "__main__":
    unittest.main()
