"""Ensure the archive comparison rejects changes and non-finite results."""
import unittest
from compare_reproduction import compare


class ComparisonTests(unittest.TestCase):
    def test_changed_measurement_fails(self):
        with self.assertRaises(ValueError):
            compare({'loss': 1.}, {'loss': 2.}, 'run', set(), {})

    def test_nan_cannot_pass(self):
        with self.assertRaises(ValueError):
            compare(1., float('nan'), 'loss', set(), {})

    def test_new_fields_cannot_be_ignored(self):
        with self.assertRaises(ValueError):
            compare({'loss': 1.}, {'loss': 1., 'extra': 0}, 'run', set(), {})

    def test_only_named_metadata_is_skipped(self):
        stats = {'numeric_fields': 0, 'maximum_absolute_error': 0.}
        compare({'runtime_s': 1., 'loss': 2.}, {'runtime_s': 8., 'loss': 2.},
                'run', {'runtime_s'}, stats)
        self.assertEqual(stats['numeric_fields'], 1)
        self.assertEqual(stats['maximum_absolute_error'], 0.)
