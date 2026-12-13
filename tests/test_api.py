import math
import unittest

from src.api import app, model_metrics, predict_endpoint


class PredictionEndpointTests(unittest.TestCase):
    def test_package_import_and_prediction_endpoint(self):
        payload = {
            "Dept": 1,
            "Size": 150000,
            "Store": 1,
            "CPI": 215.0,
            "Week": 1,
            "Unemployment": 7.0,
            "Type": "A",
        }
        route = next(route for route in app.routes if route.path == "/predict")
        self.assertIs(route.endpoint, predict_endpoint)
        response = predict_endpoint(payload)

        self.assertTrue(math.isfinite(response["prediction"]))
        self.assertEqual(set(model_metrics), {"MAE", "RMSE", "R2"})
        self.assertTrue(all(math.isfinite(value) for value in model_metrics.values()))


if __name__ == "__main__":
    unittest.main()
