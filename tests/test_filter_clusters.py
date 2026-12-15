"""Verify cluster frame numbering and explicit straight/bent assignments."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                       / 'scripts/analysis/conformation/clusters'))
from filter_clusters import filter_clusters, read_cluster_frames


class FilterClustersTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.index = self.root / 'cluster_frames.ndx'
        self.index.write_text(
            '[Cluster_0001]\n1 7\n[Cluster_0002]\n2 5\n[Cluster_0003]\n3 9\n')

    def run_filter(self, n=2, straight=(1,), bent=(2,)):
        return filter_clusters(self.root, self.index.name, n, straight, bent)

    def test_numbering_gaps_and_excluded_clusters_without_trajectory(self):
        straight, bent = self.run_filter()
        np.testing.assert_array_equal(straight, [0, 6])
        np.testing.assert_array_equal(bent, [1, 4])
        coordinates = np.arange(54).reshape(9, 2, 3)
        np.testing.assert_array_equal(coordinates[bent, 0, 0], [6, 24])

    def test_merge_sorted_by_frame_not_cluster_and_empty_category(self):
        straight, bent = self.run_filter(3, (3, 1, 2), ())
        np.testing.assert_array_equal(straight, [0, 1, 2, 4, 6, 8])
        self.assertEqual(bent.size, 0)
        self.assertTrue(np.issubdtype(bent.dtype, np.integer))

    def test_invalid_assignments(self):
        for args in [(2, (1,), (1, 2)), (2, (1,), ()), (2, (1, 1), (2,)),
                     (4, (1, 2), (3, 4)), (2, (1.0,), (2,)), (0, (), ())]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.run_filter(*args)

    def test_invalid_index(self):
        for text in ['', '[Cluster_0001]\n0\n', '[atoms]\n1\n',
                     '[Cluster_0001]\n1\n[Cluster_0002]\n1\n',
                     '[Cluster_0001]\n1\n[Cluster_0001]\n2\n']:
            self.index.write_text(text)
            with self.subTest(text=text), self.assertRaises(ValueError):
                read_cluster_frames(self.index)


if __name__ == '__main__':
    unittest.main()
