import unittest

import app as service


class AnomalyStreamTests(unittest.TestCase):
    def setUp(self):
        self.previous_key = service._PYTHON_API_KEY
        service._PYTHON_API_KEY = "test-secret"
        self.client = service.app.test_client()
        self.headers = {"X-API-Key": "test-secret"}

    def tearDown(self):
        service._PYTHON_API_KEY = self.previous_key

    def post(self, data, **extra):
        return self.client.post("/anomaly-stream", json={"data": data, **extra}, headers=self.headers)

    def test_detects_spike_against_previous_window(self):
        response = self.post([10, 10, 10, 10, 10, 100], window=5, threshold=2.5)
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["anomalies_found"], 1)
        self.assertEqual(body["anomalies"][0]["index"], 5)

    def test_rejects_non_finite_data(self):
        response = self.post([1, 2, "nan", 4])
        self.assertEqual(response.status_code, 400)

    def test_rejects_unbounded_window(self):
        response = self.post([1, 2, 3], window=5001)
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
