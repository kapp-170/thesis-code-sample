"""Synthetic geometry and trajectory checks for the main orientation calculator."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import MDAnalysis as mda
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from analysis.orientation import calc_orientation as calc
from analysis_helpers import read_csv, write_csv


def helix():
    """Return a nondegenerate +x axis with reference residue pointing along +y."""
    return np.array([[-3, .5, 0], [-1, -.5, 0], [1, -.5, 0], [3, .5, 0.]])


def trajectory(cg=False):
    """Build 60 frames at 1 ns spacing, with planar leaflets at +/-10 Å."""
    u = mda.Universe.empty(12, n_residues=12, atom_resindex=np.arange(12))
    u.add_TopologyAttr('names', ['BB' if cg else 'CA'] * 4 + ['PO4' if cg else 'P'] * 8)
    u.add_TopologyAttr('resnames', ['ALA'] * 4 + ['POPC'] * 8)
    u.add_TopologyAttr('resids', np.arange(1, 13))
    u.add_TopologyAttr('masses', np.ones(12))
    lipids = np.array([[x, y, z] for z in (10, -10) for x in (-2, 2) for y in (-2, 2)])
    xyz = np.tile(np.vstack([helix() + [0, 0, 12], lipids]), (60, 1, 1)).astype(np.float32)
    # A whole-peptide periodic image shift after leaflet selection must not change depth.
    xyz[30, :4, 2] += 50
    u.load_new(xyz, dt=1000, time_offset=5000,
               dimensions=np.tile([50, 50, 50, 90, 90, 90], (60, 1)))
    return u


class OrientationCalculatorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.system = Path(temporary.name).resolve() / 'wt_cpx/plasma_membrane'
        self.replica = self.system / 'R1'
        self.output = self.replica / 'orientation/orientation.csv'
        self.contact_path = self.system / 'contacts/membrane_contact.csv'

    def contacts(self, frames, states=None, times=None):
        frames = np.asarray(frames)
        write_csv(self.contact_path, {'fixture': 'synthetic'}, pd.DataFrame({
            'frame': frames, 'time_ns': frames + 5. if times is None else times,
            'R1': np.ones(len(frames)) if states is None else states}))

    def arguments(self, *extra):
        return calc.parser().parse_args([
            '--input-dir', str(self.system), '--resid', '1', '4', '--ref-resid', '1',
            '--leaflet-cutoff', '6', '--equilibration-time', '2', *extra])

    def test_axis_direction_and_translation(self):
        np.testing.assert_allclose(calc.helix_axis(helix()), [1, 0, 0], atol=1e-12)
        np.testing.assert_allclose(calc.helix_axis(helix()[::-1]), [-1, 0, 0], atol=1e-12)
        np.testing.assert_allclose(calc.orientation(helix() + [13, -9, 21], 0),
                                   calc.orientation(helix(), 0), atol=1e-12)

    def test_angles_on_upper_and_lower_leaflets(self):
        np.testing.assert_allclose(calc.orientation(helix(), 0), [90, 0, 90], atol=1e-12)
        tilt, azimuth, roll = calc.orientation(helix(), 0, [0, 0, -1])
        np.testing.assert_allclose([tilt, abs(azimuth), roll], [90, 180, -90], atol=1e-12)

    def test_antiparallel_axis_rotation(self):
        points = helix() * [-1, 1, -1]
        np.testing.assert_allclose(calc.orientation(points, 0), [90, 0, -90], atol=1e-12)

    def test_undefined_geometry(self):
        with self.assertRaisesRegex(ValueError, 'degenerate'):
            calc.helix_axis(np.zeros((4, 3)))
        straight = np.column_stack([np.arange(4), np.zeros((4, 2))])
        tilt, azimuth, roll = calc.orientation(straight, 0)
        self.assertEqual(tilt, 90)
        self.assertTrue(np.isnan([azimuth, roll]).all())
        vertical = helix()[:, [2, 1, 0]]
        tilt, _, roll = calc.orientation(vertical, 0)
        self.assertAlmostEqual(tilt, 0)
        self.assertTrue(np.isnan(roll))

    def test_bound_run_threshold_and_missing_samples(self):
        # 49 frames fail, 50 pass, and a missing observation splits a long run.
        frames = np.r_[np.arange(49), np.arange(50, 100), np.arange(110, 170)]
        states = np.ones(len(frames)); states[frames == 140] = np.nan
        self.contacts(frames, states)
        bound, metadata = calc.contact_samples(self.contact_path, 'R1')
        self.assertEqual(list(bound), list(range(50, 100)))
        self.assertEqual(bound[50], 55.)
        self.assertEqual(metadata['fixture'], 'synthetic')

    def test_unbound_state_splits_runs(self):
        states = np.ones(101); states[50] = 0
        self.contacts(np.arange(101), states)
        bound, _ = calc.contact_samples(self.contact_path, 'R1')
        self.assertEqual(len(bound), 100)
        self.assertNotIn(50, bound)

    def test_invalid_contact_records(self):
        for frames, states, times in [([0, 0], [1, 1], [0, 1]),
                                     ([0, 1], [1, 2], [0, 1]),
                                     ([0, .5], [1, 1], [0, 1]),
                                     ([0, 1], [1, 1], [0, np.inf])]:
            with self.subTest(frames=frames, states=states, times=times):
                self.contacts(frames, states, times)
                with self.assertRaises(ValueError):
                    calc.contact_samples(self.contact_path, 'R1')

    def test_leaflet_retained_until_frame_gap(self):
        self.assertEqual(calc.leaflet_reference([10, -10], 12, None, None, 0),
                         (0, 10, 0, 1))
        self.assertEqual(calc.leaflet_reference([10, -10], -12, 0, 0, 1),
                         (0, 10, 0, 1))
        self.assertEqual(calc.leaflet_reference([10, -10], -12, 0, 1, 3),
                         (1, -10, 0, -1))

    def test_replica_csv_units_cutoff_stride_and_periodic_depth(self):
        self.contacts(np.arange(60))
        for cg in (False, True):
            with self.subTest(cg=cg):
                u = trajectory(cg)
                args = self.arguments('--resolution', 'CG' if cg else 'AA', '--step', '2')
                with patch.object(calc.mda, 'Universe', return_value=u), \
                     patch.object(u.trajectory, 'close', wraps=u.trajectory.close) as close:
                    calc.calculate_replica(args, self.replica, self.output)
                    close.assert_called_once()
                meta, data = read_csv(self.output)
                np.testing.assert_array_equal(data.frame, np.arange(2, 60, 2))
                np.testing.assert_allclose(data.time_ns, np.arange(2, 60, 2) + 5)
                np.testing.assert_allclose(data.insertion_depth_nm, .2, atol=1e-6)
                np.testing.assert_allclose(data.tilt_deg, 90, atol=1e-6)
                self.assertEqual(meta['resid'], [1, 4])
                self.assertEqual(meta['contact_metadata'], {'fixture': 'synthetic'})
                self.assertEqual(meta['resolution'], 'CG' if cg else 'AA')

    def test_time_mismatch_closes_reader_without_output(self):
        self.contacts(np.arange(60), times=np.arange(60) + 6.)
        u = trajectory()
        with patch.object(calc.mda, 'Universe', return_value=u), \
             patch.object(u.trajectory, 'close', wraps=u.trajectory.close) as close:
            with self.assertRaisesRegex(ValueError, 'time does not match'):
                calc.calculate_replica(self.arguments(), self.replica, self.output)
            close.assert_called_once()
        self.assertFalse(self.output.exists())

    def test_short_bound_run_produces_no_output(self):
        self.contacts(np.arange(49))
        u = trajectory()
        with patch.object(calc.mda, 'Universe', return_value=u), \
             patch.object(u.trajectory, 'close', wraps=u.trajectory.close) as close:
            with self.assertRaisesRegex(ValueError, 'No contact frames'):
                calc.calculate_replica(self.arguments(), self.replica, self.output)
            close.assert_called_once()
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
