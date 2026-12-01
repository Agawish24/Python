import unittest

import app as service


class MonteCarloValidationTests(unittest.TestCase):
    def setUp(self):
        self.previous_key = service._PYTHON_API_KEY
        service._PYTHON_API_KEY = "test-secret"
        self.client = service.app.test_client()
        self.headers = {"X-API-Key": "test-secret"}

    def tearDown(self):
        service._PYTHON_API_KEY = self.previous_key

    def post(self, payload):
        return self.client.post("/monte-carlo", json=payload, headers=self.headers)


    def test_zero_baseline_still_returns_probability(self):
        response = self.post({
            "baseline_value": 0,
            "iterations": 100,
            "variables": [{"name": "revenue", "baseValue": 100, "uncertainty": 0.1}],
        })
        self.assertEqual(response.status_code, 200)
        self.assertIsInstance(response.get_json()["prob_above_baseline"], float)

    def test_rejects_iteration_count_below_minimum(self):
        response = self.post({
            "iterations": 99,
            "variables": [{"name": "revenue", "baseValue": 100}],
        })
        self.assertEqual(response.status_code, 400)

    def test_rejects_unknown_distribution(self):
        response = self.post({
            "variables": [{"name": "revenue", "baseValue": 100, "distribution": "cauchy"}],
        })
        self.assertEqual(response.status_code, 400)

    def test_rejects_triangular_mode_outside_bounds(self):
        response = self.post({
            "variables": [{
                "name": "revenue", "baseValue": 100, "distribution": "triangular",
                "min": 110, "max": 150,
            }],
        })
        self.assertEqual(response.status_code, 400)


    def test_rejects_non_string_distribution(self):
        response = self.post({
            "variables": [{"name": "revenue", "baseValue": 100, "distribution": ["normal"]}],
        })
        self.assertEqual(response.status_code, 400)

    def test_rejects_duplicate_variable_names(self):
        response = self.post({
            "variables": [
                {"name": "revenue", "baseValue": 100},
                {"name": "revenue", "baseValue": 200},
            ],
        })
        self.assertEqual(response.status_code, 400)

    def test_rejects_non_finite_baseline(self):
        response = self.post({
            "baseline_value": "nan",
            "variables": [{"name": "revenue", "baseValue": 100}],
        })
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
