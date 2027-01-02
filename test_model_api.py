"""Exercise deployment readiness without touching the user's saved model."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import joblib
from sklearn.linear_model import LinearRegression
import practical


class DeploymentTests(unittest.TestCase):
    def test_model_lifecycle(self):
        with TemporaryDirectory() as folder, TestClient(practical.app) as client:
            path = Path(folder) / 'model.joblib'
            with patch.object(practical, 'path', path):
                self.assertFalse(client.get('/health').json()['ready'])
                self.assertEqual(client.post('/predict', json={'distance': 5}).status_code, 503)
                joblib.dump(LinearRegression().fit([[0], [10]], [10, 30]), path)
                self.assertTrue(client.get('/health').json()['ready'])
                for km in (0, 5, 100):
                    result = client.post('/predict', json={'distance': km})
                    self.assertAlmostEqual(result.json()['minutes'], 10 + 2 * km)
                for km in (-1, 101):
                    self.assertEqual(client.post('/predict', json={'distance': km}).status_code, 422)
                path.unlink()
                self.assertFalse(client.get('/health').json()['ready'])


    def test_boolean_distance_is_not_a_kilometre_value(self):
        with TestClient(practical.app) as client:
            for value in (True, False, "5", None):
                with self.subTest(value=value):
                    response = client.post('/predict', json={'distance': value})
                    self.assertEqual(response.status_code, 422)
                    self.assertEqual(response.json()['detail'][0]['loc'][-1], 'distance')


if __name__ == '__main__':
    unittest.main()
