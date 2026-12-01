import unittest

import app as service


class GeoClusteringValidationTests(unittest.TestCase):
    def setUp(self):
        self.previous_key = service._PYTHON_API_KEY
        service._PYTHON_API_KEY = "test-secret"
        self.client = service.app.test_client()
        self.headers = {"X-API-Key": "test-secret"}

    def tearDown(self):
        service._PYTHON_API_KEY = self.previous_key

    def post(self, payload):
        return self.client.post("/geo-cluster", json=payload, headers=self.headers)

    def test_rejects_out_of_range_coordinates(self):
        response = self.post({"points": [{"lat": 95, "lng": 10}, {"lat": 20, "lng": 30}]})
        self.assertEqual(response.status_code, 400)

    def test_rejects_non_finite_coordinates(self):
        response = self.post({"points": [{"lat": "nan", "lng": 10}, {"lat": 20, "lng": 30}]})
        self.assertEqual(response.status_code, 400)

    def test_rejects_unsupported_algorithm(self):
        response = self.post({
            "points": [{"lat": 10, "lng": 10}, {"lat": 20, "lng": 20}],
            "algorithm": "agglomerative",
        })
        self.assertEqual(response.status_code, 400)

    def test_rejects_cluster_count_larger_than_points(self):
        response = self.post({
            "points": [{"lat": 10, "lng": 10}, {"lat": 20, "lng": 20}],
            "n_clusters": 3,
        })
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
