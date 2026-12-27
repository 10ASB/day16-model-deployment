"""Exercise the lightweight lab API with python -m unittest test_api.
Install fastapi and httpx. No running server or model artifact is needed.
"""
import unittest
from fastapi.testclient import TestClient
from lab import app


class TravelApiTests(unittest.TestCase):
    def test_health_and_distance_boundaries(self):
        with TestClient(app) as client:
            self.assertEqual(client.get('/health').json(), {'status':'ok'})
            for distance, expected in [(0,10), (2.25,14.5), (10000,20010)]:
                with self.subTest(distance=distance):
                    result = client.post('/predict', json={'distance_km':distance})
                    self.assertEqual(result.status_code, 200)
                    self.assertEqual(result.json()['estimated_minutes'], expected)

    def test_invalid_distances(self):
        with TestClient(app) as client:
            for payload in [{}, {'distance':3}, *({'distance_km':v}
                            for v in [-.1, 10000.01, None, 'unknown'])]:
                with self.subTest(payload=payload):
                    response = client.post('/predict', json=payload)
                    self.assertEqual(response.status_code, 422)
                    self.assertIn('distance_km', response.json()['detail'][0]['loc'])


if __name__ == '__main__':
    unittest.main()
