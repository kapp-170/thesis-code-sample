"""Check conformation input routing, paired samples and comparison layouts."""
from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT = (Path(__file__).resolve().parents[1]
          / 'scripts/analysis/conformation/clusters/plot_orientation_comparison.py')
spec = importlib.util.spec_from_file_location('cluster_orientation_plot', SCRIPT)
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)
from analysis_helpers import write_csv


class ClusterOrientationPlotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve() / 'wt_cpx'
        self.root.mkdir()
        self.table = pd.DataFrame({
            'insertion_depth_nm': [-0.3, -0.2, -0.1, 0.0],
            'tilt_deg': [70., np.nan, 90., 100.],
            'azimuth_deg': [179., 181., np.nan, -175.],
        })
        self.addCleanup(plt.close, 'all')

    def write(self, path, table=None):
        if table is None:
            table = self.table
        with redirect_stdout(io.StringIO()):
            write_csv(path, {}, table)

    def populate(self):
        for membrane in plot.MEMBRANES:
            system = self.root / membrane
            for replica in ('R1', 'R2'):
                self.write(system / replica / plot.CSV_SUBPATH)
            for conformation in ('straight', 'bent'):
                self.write(system / plot.CLUSTER_SUBPATH / conformation / 'orientation/orientation.csv')

    def test_cluster_input_without_replicas_and_pairing(self):
        system = self.root / 'plasma_membrane'
        self.write(system / plot.CLUSTER_SUBPATH / 'straight/orientation/orientation.csv')
        result = plot.load_conformation(self.root, 'plasma_membrane', 'straight')
        np.testing.assert_array_equal(result['values']['azimuth_deg'], [179, -179, -175])
        np.testing.assert_array_equal(result['pairs'], [[179, 70], [-175, 100]])
        self.assertEqual(len(result['sources']), 1)
        probability, _, _ = plot.azimuth_tilt_histogram(result['pairs'])
        self.assertAlmostEqual(probability.sum(), 1.)
        self.assertEqual(probability[179, 70], .5)
        self.assertEqual(probability[185, 100], .5)

    def test_general_pools_only_replica_csvs(self):
        self.populate()
        result = plot.load_conformation(self.root, 'plasma_membrane', 'general')
        self.assertEqual(len(result['sources']), 2)
        self.assertEqual(len(result['values']['tilt_deg']), 6)
        self.assertEqual(result['pairs'].shape, (4, 2))
        self.assertTrue(all('/R' in source for source in result['sources']))

    def test_cli_rejects_cluster_distributions_and_missing_membrane(self):
        for extra in [[], ['--membrane', 'plasma_membrane', '--distribution']]:
            args = plot.parser().parse_args([
                '--aa-dir', str(self.root), '--compare', 'clusters', *extra])
            with self.assertRaises(ValueError):
                plot.comparison_inputs(args)
        options = {option for action in plot.parser()._actions for option in action.option_strings}
        self.assertTrue(options.isdisjoint({'--step', '--equilibration-time', '--proteins', '--cg-dir'}))

    def test_missing_and_malformed_csv(self):
        self.populate()
        with redirect_stdout(io.StringIO()):
            self.assertIsNone(plot.load_conformation(self.root, 'missing_membrane', 'bent'))
        path = self.root / 'plasma_membrane' / plot.CLUSTER_SUBPATH / 'bent/orientation/orientation.csv'
        self.write(path, self.table.drop(columns='tilt_deg'))
        with self.assertRaisesRegex(ValueError, 'orientation columns'):
            plot.load_conformation(self.root, 'plasma_membrane', 'bent')
        bad = self.table.copy()
        bad.loc[0, 'tilt_deg'] = np.inf
        self.write(path, bad)
        with self.assertRaisesRegex(ValueError, 'infinite'):
            plot.load_conformation(self.root, 'plasma_membrane', 'bent')

    def test_run_layouts_and_output_names(self):
        self.populate()
        saved = []

        def inspect_figure(fig, path):
            fig.canvas.draw()
            saved.append(path)
            polar_axes = [ax for ax in fig.axes if ax.name == 'polar']
            if polar_axes:
                self.assertEqual(len(polar_axes), 3)
                self.assertEqual([ax.get_title() for ax in polar_axes], ['All', 'Straight', 'Bent'])
                limits = [ax.collections[0].get_clim() for ax in polar_axes]
                self.assertTrue(all(limit == limits[0] for limit in limits))
            else:
                ax = fig.axes[0]
                self.assertEqual([tick.get_text() for tick in ax.get_xticklabels()], ['All', 'Straight', 'Bent'])
                expected_boxes = 6 if 'membranes' in path.stem else 3
                self.assertEqual(len(ax.patches), expected_boxes)

        for mode, extra in [('clusters', ['--membrane', 'plasma_membrane']),
                            ('membranes', ['--distribution'])]:
            args = plot.parser().parse_args(['--aa-dir', str(self.root), '--compare', mode, *extra])
            with patch.object(plot, 'save_figure', side_effect=inspect_figure), redirect_stdout(io.StringIO()):
                plot.run(args)
        self.assertEqual({path.name for path in saved}, {
            'insertion_pm.png', 'tilt_pm.png', 'azimuth_pm.png', 'azimuth_tilt_pm.png',
            'insertion_membranes.png', 'tilt_membranes.png', 'azimuth_membranes.png'})
        for path in saved:
            expected = self.root / 'comparisons/orientation'
            if not path.stem.endswith('membranes'):
                expected = self.root / 'plasma_membrane/conformation/cluster/comparisons/orientation'
            self.assertEqual(path.parent, expected)


if __name__ == '__main__':
    unittest.main()
