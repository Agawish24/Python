import unittest

import app as service


class ClusteringForecastValidationTests(unittest.TestCase):
    def setUp(self):
        self.previous_key = service._PYTHON_API_KEY
        service._PYTHON_API_KEY = "test-secret"
        self.client = service.app.test_client()
        self.headers = {"X-API-Key": "test-secret"}

    def tearDown(self):
        service._PYTHON_API_KEY = self.previous_key

    def rows(self, count=20):
        return [{"x": i, "y": i * 2} for i in range(count)]

    def test_clustering_rejects_unknown_algorithm(self):
        response = self.client.post("/analytics/clustering", json={
            "data": self.rows(), "features": ["x", "y"], "algorithm": "spectral"
        }, headers=self.headers)
        self.assertEqual(response.status_code, 400)

    def test_clustering_rejects_cluster_count_above_rows(self):
        response = self.client.post("/analytics/clustering", json={
            "data": self.rows(5), "features": ["x", "y"], "n_clusters": 6
        }, headers=self.headers)
        self.assertEqual(response.status_code, 400)

    def test_clustering_rejects_non_positive_dbscan_eps(self):
        response = self.client.post("/analytics/clustering", json={
            "data": self.rows(), "features": ["x", "y"], "algorithm": "dbscan", "eps": 0
        }, headers=self.headers)
        self.assertEqual(response.status_code, 400)


    def test_outliers_rejects_unknown_feature(self):
        response = self.client.post("/analytics/outliers", json={
            "data": self.rows(), "features": ["missing"],
        }, headers=self.headers)
        self.assertEqual(response.status_code, 400)


    def test_prophet_endpoint_is_registered_and_validates_required_fields(self):
        response = self.client.post("/prophet-forecast", json={}, headers=self.headers)
        self.assertEqual(response.status_code, 400)
        self.assertIn("required", response.get_json()["error"])

    def test_prophet_rejects_unbounded_periods_before_model_import(self):
        rows = [{"date": f"2025-01-{i:02d}", "value": i} for i in range(1, 12)]
        response = self.client.post("/prophet-forecast", json={
            "rows": rows, "date_col": "date", "value_col": "value", "periods": 366,
        }, headers=self.headers)
        self.assertEqual(response.status_code, 400)

    def test_prophet_rejects_unsupported_frequency(self):
        rows = [{"date": f"2025-01-{i:02d}", "value": i} for i in range(1, 12)]
        response = self.client.post("/prophet-forecast", json={
            "rows": rows, "date_col": "date", "value_col": "value", "freq": "__import__",
        }, headers=self.headers)
        self.assertEqual(response.status_code, 400)

    def test_forecast_rejects_periods_above_limit(self):
        response = self.client.post("/analytics/forecast", json={
            "data": [{"value": i} for i in range(10)],
            "value_column": "value", "periods": 366,
        }, headers=self.headers)
        self.assertEqual(response.status_code, 400)

    def test_forecast_rejects_unknown_method(self):
        response = self.client.post("/analytics/forecast", json={
            "data": [{"value": i} for i in range(10)],
            "value_column": "value", "method": "unsupported",
        }, headers=self.headers)
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
