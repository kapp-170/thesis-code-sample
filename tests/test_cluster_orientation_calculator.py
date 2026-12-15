"""Verify cluster CSV output, units, leaflet resets and shared trajectory lifetime."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import MDAnalysis as mda
from MDAnalysis.lib.formats.libmdaxdr import XTCFile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                       / 'scripts/analysis/conformation/clusters'))
import calc_cluster_orientation as calc
from analysis_helpers import read_csv


def make_universe(path, cg=False):
    u = mda.Universe.empty(12, n_residues=12, atom_resindex=np.arange(12))
    u.add_TopologyAttr('names', (['BB'] * 4 + ['PO4'] * 8) if cg else ['CA'] * 4 + ['P'] * 8)
    u.add_TopologyAttr('resnames', ['ALA'] * 4 + ['POPC'] * 8)
    u.add_TopologyAttr('resids', np.arange(1, 13))
    u.add_TopologyAttr('masses', np.ones(12))
    helix = np.array([[-3, .5, 12], [-1, -.5, 12], [1, -.5, 12], [3, .5, 12]])
    upper = np.array([[-2, -2, 10], [-2, 2, 10], [2, -2, 10], [2, 2, 10]])
    lower = upper.copy(); lower[:, 2] = -10
    with XTCFile(str(path), 'w') as writer:
        for frame, time in enumerate([0, 100, 0, 100, 200, 300]):
            xyz = np.concatenate([helix, upper, lower])
            if frame in (2, 3):
                xyz[:4, 2] = -12
                xyz[4:8] = lower
                xyz[8:] = upper
            # Low-level XTC uses nm; MDAnalysis converts back to angstrom.
            xyz = np.asarray(xyz / 10, dtype=np.float32)
            writer.write(xyz, np.eye(3, dtype=np.float32) * 5, frame, time, 1000.)
    u.load_new(str(path))
    return u


class ClusterCalculatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'wt_cpx/synaptic_vesicle'
        self.root.mkdir(parents=True)
        self.index = self.root / 'cluster_frames.ndx'
        self.index.write_text('[Cluster_0001]\n1 2 3\n[Cluster_0002]\n4 6\n')
        self.args = calc.parser().parse_args([
            '--input-dir', str(self.root), '--ndx', self.index.name,
            '--n-clusters', '2', '--straight', '1', '--bent', '2',
            '--resid', '1', '4', '--ref-resid', '1', '--leaflet-cutoff', '6'])

    def test_outputs_geometry_times_and_lifetime_aa_and_cg(self):
        for cg in (False, True):
            with self.subTest(cg=cg):
                self.args.resolution = 'CG' if cg else 'AA'
                u = make_universe(self.root / 'combined_replicas.xtc', cg)
                self.addCleanup(u.trajectory.close)
                with patch.object(calc, 'require_files'), \
                     patch.object(calc.mda, 'Universe', return_value=u), \
                     patch.object(u.trajectory, 'close', wraps=u.trajectory.close) as close, \
                     patch.object(calc, 'write_csv', wraps=calc.write_csv) as write, \
                     redirect_stdout(io.StringIO()):
                    calc.run(self.args)
                    self.assertEqual(close.call_count, 1)
                    self.assertEqual(write.call_count, 2)
                for name, frames, times, sides in [
                    ('straight', [0, 1, 2], [0, .1, 0], ['upper', 'lower']),
                    ('bent', [3, 5], [.1, .3], ['lower', 'upper'])]:
                    path = self.root / 'conformation/cluster' / name / 'orientation/orientation.csv'
                    metadata, table = read_csv(path)
                    self.assertEqual(table.shape, (len(frames), 8))
                    np.testing.assert_array_equal(table.frame, frames)
                    np.testing.assert_allclose(table.time_ns, times)
                    np.testing.assert_allclose(table.insertion_depth_nm, .2, atol=1e-6)
                    np.testing.assert_allclose(table.tilt_deg, 90, atol=1e-6)
                    expected_azimuth = [0, 0, 180] if name == 'straight' else [180, 0]
                    np.testing.assert_allclose(np.abs(table.azimuth_deg), expected_azimuth, atol=1e-6)
                    self.assertEqual(metadata['system'], ['wt_cpx', 'synaptic_vesicle'])
                    self.assertEqual(metadata['conformation'], name)
                    self.assertEqual(metadata['n_frames'], len(frames))
                    self.assertEqual([segment['side'] for segment in metadata['segments']], sides)

    def test_closes_on_calculation_failure(self):
        u = make_universe(self.root / 'combined_replicas.xtc')
        with patch.object(calc, 'require_files'), \
             patch.object(calc.mda, 'Universe', return_value=u), \
             patch.object(calc, 'calculate_conformations', side_effect=ValueError('bad geometry')), \
             patch.object(u.trajectory, 'close', wraps=u.trajectory.close) as close:
            with self.assertRaisesRegex(ValueError, 'bad geometry'):
                calc.run(self.args)
            close.assert_called_once()

    def test_invalid_arguments(self):
        calc.validate_args(self.args)
        for name, value in [('leaflet_cutoff', float('nan')), ('leaflet_cutoff', 0),
                            ('ref_resid', 5), ('resid', [1, 3]), ('n', 0),
                            ('min_leaflet_coverage', 0), ('gro', Path('../outside.gro'))]:
            old = getattr(self.args, name)
            setattr(self.args, name, value)
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                calc.validate_args(self.args)
            setattr(self.args, name, old)

    def test_invalid_clusters_fail_before_universe(self):
        self.args.bent = [1]
        with patch.object(calc, 'require_files'), patch.object(calc.mda, 'Universe') as universe:
            with self.assertRaisesRegex(ValueError, 'overlap'):
                calc.run(self.args)
            universe.assert_not_called()


if __name__ == '__main__':
    unittest.main()
