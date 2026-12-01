import unittest

import app as service


class CausalAnalysisValidationTests(unittest.TestCase):
    def setUp(self):
        self.previous_key = service._PYTHON_API_KEY
        service._PYTHON_API_KEY = "test-secret"
        self.client = service.app.test_client()
        self.headers = {"X-API-Key": "test-secret"}

    def tearDown(self):
        service._PYTHON_API_KEY = self.previous_key

    def post(self, rows):
        return self.client.post("/causal", json={
            "rows": rows, "treatment_col": "treated", "outcome_col": "outcome"
        }, headers=self.headers)

    def test_rejects_continuous_treatment_instead_of_median_splitting(self):
        rows = [{"treated": i, "outcome": i * 2} for i in range(30)]
        response = self.post(rows)
        self.assertEqual(response.status_code, 400)
        self.assertIn("binary", response.get_json()["error"])

    def test_rejects_missing_treatment_or_outcome_values_without_coercing_to_zero(self):
        rows = [
            {"treated": 0 if i < 15 else 1, "outcome": None if i == 0 else i}
            for i in range(30)
        ]
        response = self.post(rows)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["n_treated"] + response.get_json()["n_control"], 29)

    def test_does_not_claim_causation_from_observational_data(self):
        rows = [{"treated": 0 if i < 15 else 1, "outcome": i * 1.5} for i in range(30)]
        response = self.post(rows)
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertIsNone(body["ate_estimates"]["ipw_ate"])
        self.assertIn("do not establish causation", body["interpretation"])
        self.assertIn("causal_claim_warning", body)


if __name__ == "__main__":
    unittest.main()
