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


if __name__ == '__main__':
    unittest.main()
