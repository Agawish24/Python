import unittest

import app as service


class ModelInputValidationTests(unittest.TestCase):
    def setUp(self):
        self.previous_key = service._PYTHON_API_KEY
        service._PYTHON_API_KEY = "test-secret"
        self.client = service.app.test_client()
        self.headers = {"X-API-Key": "test-secret"}

    def tearDown(self):
        service._PYTHON_API_KEY = self.previous_key

    def rows(self, count=30):
        return [{"x": i, "y": i * 2, "label": "A" if i % 2 == 0 else "B"} for i in range(count)]

    def test_regression_rejects_unknown_feature(self):
        response = self.client.post("/analytics/regression", json={
            "data": self.rows(), "target": "y", "features": ["missing"]
        }, headers=self.headers)
        self.assertEqual(response.status_code, 400)
        self.assertIn("Unknown column", response.get_json()["error"])

    def test_regression_rejects_duplicate_features(self):
        response = self.client.post("/analytics/regression", json={
            "data": self.rows(), "target": "y", "features": ["x", "x"]
        }, headers=self.headers)
        self.assertEqual(response.status_code, 400)
        self.assertIn("duplicate", response.get_json()["error"])

    def test_regression_rejects_target_as_feature(self):
        response = self.client.post("/analytics/regression", json={
            "data": self.rows(), "target": "y", "features": ["x", "y"]
        }, headers=self.headers)
        self.assertEqual(response.status_code, 400)
        self.assertIn("target", response.get_json()["error"])

    def test_regression_rejects_unknown_model(self):
        response = self.client.post("/analytics/regression", json={
            "data": self.rows(), "target": "y", "features": ["x"], "model": "unsupported"
        }, headers=self.headers)
        self.assertEqual(response.status_code, 400)

    def test_classification_rejects_single_class_target(self):
        rows = [{"x": i, "label": "only-class"} for i in range(30)]
        response = self.client.post("/analytics/classification", json={
            "data": rows, "target": "label", "features": ["x"]
        }, headers=self.headers)
        self.assertEqual(response.status_code, 400)
        self.assertIn("two classes", response.get_json()["error"])

    def test_classification_rejects_target_in_features(self):
        response = self.client.post("/analytics/classification", json={
            "data": self.rows(), "target": "label", "features": ["x", "label"]
        }, headers=self.headers)
        self.assertEqual(response.status_code, 400)
        self.assertIn("target", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
