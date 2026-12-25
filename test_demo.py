import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from model.train_model import synthetic_data


class DemoTests(unittest.TestCase):
    def test_repeatable(self):
        self.assertTrue(synthetic_data().equals(synthetic_data()))

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "demo.pkl")
            def run(script, values=""):
                return subprocess.run([sys.executable, script, "--model", path],
                                      input=values, text=True, capture_output=True)
            result = run("model/train_model.py")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("baseline", result.stdout)
            self.assertIn("Demo estimate", run("predict.py","70\n10\n90\n8\n3\n").stdout)
            self.assertEqual(run("predict.py","70\n10\n101\n8\n3\n").returncode, 2)
