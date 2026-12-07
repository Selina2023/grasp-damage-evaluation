"""Platform reports must expose mismatches and reject corrupt results."""
import unittest
from reproduce import compare_analysis


class AnalysisReportTests(unittest.TestCase):
    def test_difference_is_not_a_pass(self):
        result = compare_analysis({'mae': 1.}, {'mae': 1.01})
        self.assertFalse(result['archive_match'])
        self.assertEqual(result['difference_count'], 1)

    def test_nonfinite_result_is_rejected(self):
        with self.assertRaises(AssertionError):
            compare_analysis({'mae': 1.}, {'mae': float('nan')})

    def test_missing_result_is_rejected(self):
        with self.assertRaises(AssertionError):
            compare_analysis({'mae': 1.}, {})

    def test_empty_calibration_bin_change_is_reported(self):
        result = compare_analysis({'calibration_bins': [{'mean_probability': None}]},
                                  {'calibration_bins': [{'mean_probability': .4}]})
        self.assertFalse(result['archive_match'])
        self.assertEqual(result['difference_count'], 1)
