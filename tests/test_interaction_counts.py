"""Count statistics, streaming export, smoothing, alignment and stacked plot tests."""
from argparse import Namespace
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis/contacts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import interaction_counts as counts
import calc_interaction_counts as calculator
import plot_interaction_time_series as plotting
import contact_summary_helpers as helpers
from analysis_helpers import read_csv, write_csv
from test_contacts_calculator import universe, arguments, c


def fixture(system, kind):
    meta = dict(system_names=[system.parent.name, system.name], resolution='AA', step=1,
                equilibration_time_ns=100., event_fields=['peptide_resindex', 'lipid_resindex'],
                replicas={r: {'residues': {'0': [1, 'LYS'], '1': [2, 'POPC']}}
                          for r in ('R1', 'R2')})
    data = pd.DataFrame(dict(frame=[0, 1, 2, 3], time_ns=[100., 101., 102., 103.],
                             R1=['[[0,1],[0,1]]', '[]', '[[0,1]]', '[]'],
                             R2=['[[0,1]]', None, None, None]))
    write_csv(system / 'contacts' / counts.EVENT_FILES[kind], meta, data)
    return meta, data


class InteractionCountTests(unittest.TestCase):
    def test_event_counts_and_equal_replica_statistics(self):
        with TemporaryDirectory() as tmp:
            system = Path(tmp) / 'wt_cpx/plasma_membrane'
            meta, events = fixture(system, 'hbonds')
            data = counts.extract_counts(meta, events)
            np.testing.assert_array_equal(data.R1, [2, 0, 1, 0])
            self.assertTrue(data.R2.iloc[1:].isna().all())
            stats = counts.summary(data, ['R1', 'R2'])
            self.assertEqual(stats['mean_count'], .875)
            self.assertAlmostEqual(stats['stddev_count'], np.std([.75, 1], ddof=1))
            self.assertTrue(np.isnan(counts.summary(data, ['R1'])['stddev_count']))
            events.loc[0, 'R1'] = '{}'
            with self.assertRaisesRegex(ValueError, 'event lists'):
                counts.extract_counts(meta, events)

    def test_saved_pipeline_summary_and_stale_detection(self):
        with TemporaryDirectory() as tmp, patch.object(helpers, 'ANALYSIS_ROOT', Path(tmp)):
            root = Path(tmp).resolve()
            system = root / 'wt_cpx/plasma_membrane'
            for kind in counts.COUNT_FILES:
                fixture(system, kind)
            args = Namespace(aa_dir=root, cg_dir=None, input_dir=None, parent_dir=None,
                             analyses=['hbonds', 'charged'], refresh=False)
            calculator.run(args)
            for kind in counts.COUNT_FILES:
                meta, data, replicas = counts.load_counts(system, kind)
                path = root / 'comparisons/contacts/table_summaries' / f'{counts.COUNT_FILES[kind][:-4]}_pm.csv'
                _, table = read_csv(path)
                self.assertEqual(list(table), ['protein', 'mean_count', 'stddev_count'])
                self.assertEqual(table.mean_count.item(), .875)
                self.assertEqual(data.R1.iloc[0], 2)
            with patch.object(calculator, 'convert_events', side_effect=AssertionError('must reuse counts')):
                calculator.run(args)
            source = system / 'contacts/hydrogen_bonds.csv'
            with source.open('a') as handle:
                handle.write('\n')
            with self.assertRaisesRegex(ValueError, 'Stale counts'):
                counts.load_counts(system, 'hbonds')
            args.refresh = True
            calculator.run(args)

    def test_smoothing_windows_and_gaps(self):
        data = pd.DataFrame(dict(frame=[0, 1, 2, 4, 5], time_ns=[0., 1., 2., 4., 5.], count=[0, 2, 4, 8, 10]))
        x, y, _ = plotting.smooth_trace(data, 1, 2)
        np.testing.assert_allclose(x, [.5, 1.5, np.nan, 4.5], equal_nan=True)
        np.testing.assert_allclose(y, [1, 3, np.nan, 9], equal_nan=True)
        xx, yy, _ = plotting.smooth_trace(data, 1, window_ns=2)
        np.testing.assert_allclose(xx, x, equal_nan=True)
        np.testing.assert_allclose(yy, y, equal_nan=True)
        with self.assertRaises(ValueError):
            plotting.smooth_trace(data, 1, window=0)
        with self.assertWarns(UserWarning):
            x, _, _ = plotting.smooth_trace(data, 1, window=50)
        self.assertEqual(len(x), 0)

    def test_mean_uses_common_samples_and_default_window(self):
        data = pd.DataFrame(dict(frame=[0, 1, 2], time_ns=[0., 1., 2.], R1=[0, 4, 8], R2=[2, 2, np.nan]))
        traces, _ = plotting.panel_traces({'step': 1}, data, ['R1', 'R2'], window=2)
        np.testing.assert_allclose(traces['Mean'][0], [.5])
        np.testing.assert_allclose(traces['Mean'][1], [2])
        self.assertEqual(len(traces['R1'][0]), 2)
        long = pd.DataFrame(dict(frame=np.arange(60), time_ns=np.arange(60), R1=np.arange(60)))
        traces, _ = plotting.panel_traces({'step': 1}, long, ['R1'])
        self.assertEqual(len(traces['R1'][0]), 11)
        self.assertEqual(traces['R1'][1][0], 24.5)

    def test_cross_membrane_panels_and_output(self):
        with TemporaryDirectory() as tmp, patch.object(helpers, 'ANALYSIS_ROOT', Path(tmp)):
            root = Path(tmp).resolve()
            specs = [plotting.panel_spec('wt_cpx:pm:hbonds'), plotting.panel_spec('wt_cpx:sv:charged')]
            panels = []
            for protein, membrane, kind in specs:
                system = root / protein / membrane
                fixture(system, kind)
                counts.convert_events(system, kind)
                panels.append((protein, membrane, kind, *counts.load_counts(system, kind)))
            fig = plotting.plot_panels(panels, window=1)
            self.assertEqual(len(fig.axes), 2)
            self.assertEqual(fig.axes[0].lines[-1].get_color(), 'black')
            self.assertEqual(fig.axes[0].lines[-1].get_label(), 'Mean')
            plotting.plt.close(fig)
            plotting.run(Namespace(aa_dir=root, panel=specs, output=None, window=1, window_ns=None))
            files = list((root / 'comparisons/contacts/plots').glob('*.png'))
            self.assertEqual(len(files), 1)
            self.assertGreater(files[0].stat().st_size, 1000)

    def test_trajectory_pass_exports_counts_without_recalculation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            system = root / 'wt_cpx/plasma_membrane'
            args = arguments('--analyses', 'hbonds', 'charged')
            u = universe([3, 5])
            hb = [[0, 0, 1, 0, 1, .3, 180.]]
            charged = [[0, 'positive', 1, 'negative', [0], [1], .3]]
            with patch.object(c, 'ANALYSIS_ROOT', root), \
                    patch.object(c, 'find_system_dirs', return_value=[system]), \
                    patch.object(c, 'replica_directories', return_value=[system / 'R1']), \
                    patch.object(c.mda, 'Universe', return_value=u), \
                    patch.object(c, 'prepare_hbonds'), patch.object(c, 'prepare_charged'), \
                    patch.object(c, 'hydrogen_bonds', side_effect=[hb * 2, []]) as hydrogen, \
                    patch.object(c, 'charged_contacts', side_effect=[charged, []]) as charge:
                c.run(args)
            self.assertEqual(hydrogen.call_count, 2)
            self.assertEqual(charge.call_count, 2)
            for kind, expected in [('hbonds', [2, 0]), ('charged', [1, 0])]:
                _, data, _ = counts.load_counts(system, kind)
                np.testing.assert_array_equal(data.R1, expected)
                before = data.copy()
                counts.convert_events(system, kind)
                _, after, _ = counts.load_counts(system, kind)
                pd.testing.assert_frame_equal(before, after)


if __name__ == '__main__':
    unittest.main()
