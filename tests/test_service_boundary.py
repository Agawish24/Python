import unittest

import app as service


class ServiceBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.previous_key = service._PYTHON_API_KEY
        service._PYTHON_API_KEY = "test-secret"
        service.app.config.update(TESTING=True, MAX_CONTENT_LENGTH=10 * 1024 * 1024)
        self.client = service.app.test_client()

    def tearDown(self):
        service._PYTHON_API_KEY = self.previous_key
        service.app.config.update(MAX_CONTENT_LENGTH=10 * 1024 * 1024)

    def test_health_is_public(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "ok")

    def test_protected_endpoint_requires_api_key(self):
        response = self.client.post("/analytics/regression", json={"data": []})
        self.assertEqual(response.status_code, 401)

    def test_valid_api_key_reaches_endpoint_validation(self):
        response = self.client.post(
            "/analytics/regression",
            json={"data": []},
            headers={"X-API-Key": "test-secret"},
        )
        self.assertEqual(response.status_code, 400)

    def test_post_rejects_non_json_content_type(self):
        response = self.client.post(
            "/analytics/regression",
            data="{}",
            content_type="text/plain",
            headers={"X-API-Key": "test-secret"},
        )
        self.assertEqual(response.status_code, 415)

    def test_post_rejects_non_object_json(self):
        response = self.client.post(
            "/analytics/regression",
            json=[{"x": 1}],
            headers={"X-API-Key": "test-secret"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("object", response.get_json()["error"])

    def test_oversized_request_is_json_413(self):
        service.app.config["MAX_CONTENT_LENGTH"] = 64
        response = self.client.post(
            "/analytics/regression",
            json={"data": [{"value": "x" * 256}]},
            headers={"X-API-Key": "test-secret"},
        )
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.content_type.split(";")[0], "application/json")


if __name__ == "__main__":
    unittest.main()
