"""Check that each starting state is held out once, without platform tie sorting."""
import unittest
import numpy as np
from reference_folds import ReferenceGroupKFold, validation_starts


class FoldTests(unittest.TestCase):
    def test_partition_and_group_separation(self):
        starts = [start for fold in validation_starts() for start in fold]
        groups = np.repeat(starts, 20)
        visits = np.zeros(len(groups), dtype=int)
        for train, validation in ReferenceGroupKFold().split(np.zeros(len(groups)), groups=groups):
            self.assertFalse(set(groups[train]) & set(groups[validation]))
            self.assertEqual(len(validation), 80)
            visits[validation] += 1
        np.testing.assert_array_equal(visits, np.ones(len(groups)))

    def test_unknown_start_is_rejected(self):
        groups = [start for fold in validation_starts() for start in fold]
        groups[0] = 'unrecognized_start'
        with self.assertRaisesRegex(ValueError, 'Training starts'):
            list(ReferenceGroupKFold().split(np.zeros(len(groups)), groups=groups))
