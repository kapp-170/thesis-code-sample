"""Check local-angle labels and saved elapsed-cutoff provenance."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import MDAnalysis as mda
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis/conformation/local'))
import calc_local_bending as bending
import conformation_helpers as helpers
from analysis_helpers import read_csv


def universe():
    u = mda.Universe.empty(4, n_residues=4, atom_resindex=np.arange(4))
    u.add_TopologyAttr('names', ['CA'] * 4)
    u.add_TopologyAttr('resnames', ['ALA'] * 4)
    u.add_TopologyAttr('resids', [8, 9, 10, 11])
    # Internal angles 90 and 135 degrees; signed torsion +90 degrees.
    xyz = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0], [2, 0, 1]], dtype=np.float32)
    u.load_new(np.tile(xyz, (3, 1, 1)), dt=1000, time_offset=5000)
    return u


class LocalBendingTests(unittest.TestCase):
    def test_cli_to_csv_geometry_and_elapsed_cutoff(self):
        with tempfile.TemporaryDirectory() as directory:
            system = Path(directory) / 'wt_cpx/plasma_membrane'
            args = bending.parser().parse_args([
                '--input-dir', str(system), '--resid', '8', '9', '10', '11',
                '--equilibration-time', '1'])
            with patch.object(helpers, 'find_system_dirs', return_value=[system]), \
                 patch.object(helpers, 'replica_directories', return_value=[system / 'R1']), \
                 patch.object(helpers.mda, 'Universe', return_value=universe()):
                bending.run(args)
            metadata, data = read_csv(system / 'conformation/local_bending_8_9_10_11.csv')
            self.assertEqual(metadata['equilibration_time_ns'], 1)
            self.assertEqual(metadata['local_residues'], [8, 9, 10, 11])
            np.testing.assert_array_equal(data.R1_frame, [1, 2])
            np.testing.assert_allclose(data.R1_time_ns, [6, 7])
            for name, expected in [('angle_8_9_10', 90), ('angle_9_10_11', 135),
                                   ('torsion_8_9_10_11', 90)]:
                np.testing.assert_allclose(data[f'R1_{name}_deg'], expected)

    def test_nonconsecutive_residues(self):
        args = bending.parser().parse_args([
            '--input-dir', '.', '--resid', '8', '9', '11', '12'])
        with self.assertRaisesRegex(ValueError, '--resid must contain'):
            bending.prepare(universe().residues, args)


if __name__ == '__main__':
    unittest.main()
