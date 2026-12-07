"""Regression checks for output protection and stale success markers."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class EntrypointTests(unittest.TestCase):
    def rejected(self, script, *args):
        result = subprocess.run([sys.executable, str(ROOT / script), *args],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        return result.stderr

    def test_analysis_cannot_overwrite_archive(self):
        self.assertIn('protect archived', self.rejected('reproduce.py', '--output', str(ROOT)))

    def test_simulation_cannot_use_output_root(self):
        self.assertIn('protect archived', self.rejected('rerun_campaign.py', '--output', str(ROOT / 'outputs')))

    def test_run_limit_must_be_positive(self):
        self.assertIn('positive', self.rejected('rerun_campaign.py', '--max-runs', '0'))

    def test_verification_cannot_be_disabled(self):
        result = subprocess.run([sys.executable, '-O', str(ROOT / 'reproduce.py')],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('without -O', result.stderr)

    def test_failure_removes_previous_success_marker(self):
        spec = importlib.util.spec_from_file_location('reproduce', ROOT / 'reproduce.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / 'outputs/test'
            out.mkdir(parents=True)
            marker = out / 'REPRODUCTION_CHECK.json'
            marker.write_text('{"status":"pass"}')
            with patch.object(module, 'ROOT', root), patch.object(sys, 'argv', ['reproduce.py', '--output', str(out)]):
                # Missing provenance prevents the new run from passing.
                with self.assertRaises(FileNotFoundError):
                    module.main()
            self.assertFalse(marker.exists())


if __name__ == '__main__':
    unittest.main()
