import unittest

import app as service


class SyntheticDataValidationTests(unittest.TestCase):
    def setUp(self):
        self.previous_key = service._PYTHON_API_KEY
        service._PYTHON_API_KEY = "test-secret"
        self.client = service.app.test_client()
        self.headers = {"X-API-Key": "test-secret"}

    def tearDown(self):
        service._PYTHON_API_KEY = self.previous_key

    def post(self, payload):
        return self.client.post("/synthetic/generate", json=payload, headers=self.headers)

    def test_rejects_row_count_outside_limit(self):
        response = self.post({
            "n_rows": 50001,
            "schema": [{"name": "amount", "type": "float"}],
        })
        self.assertEqual(response.status_code, 400)

    def test_rejects_duplicate_column_names(self):
        response = self.post({
            "n_rows": 10,
            "schema": [
                {"name": "amount", "type": "float"},
                {"name": "amount", "type": "integer"},
            ],
        })
        self.assertEqual(response.status_code, 400)

    def test_rejects_invalid_categorical_weights(self):
        response = self.post({
            "n_rows": 10,
            "schema": [{
                "name": "segment", "type": "categorical",
                "params": {"categories": ["A", "B"], "weights": [1, -1]},
            }],
        })
        self.assertEqual(response.status_code, 400)

    def test_rejects_unknown_numeric_distribution(self):
        response = self.post({
            "n_rows": 10,
            "schema": [{
                "name": "amount", "type": "float",
                "params": {"distribution": "cauchy"},
            }],
        })
        self.assertEqual(response.status_code, 400)

    def test_generates_small_valid_dataset(self):
        response = self.post({
            "n_rows": 5,
            "seed": 7,
            "schema": [{
                "name": "amount", "type": "float",
                "params": {"distribution": "uniform", "min": 1, "max": 2},
            }],
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["n_rows"], 5)


if __name__ == "__main__":
    unittest.main()
