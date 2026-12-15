"""Check neighborhood-only calculation and conformation enrichment comparisons."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
from matplotlib.colors import to_rgba
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/analysis/conformation/clusters'))
import cluster_contacts_helpers
from analysis.conformation.clusters import calc_cluster_contacts as calc
from project_paths import MEMBRANES
from analysis.conformation.clusters import calc_plot_lipid_enrichment as workflow
import plot_orientation_comparison as orientation_plot
from analysis_helpers import read_csv, write_csv
from test_cluster_orientation_calculator import make_universe

spec = importlib.util.spec_from_file_location('original_orientation_comparison',
                                              ROOT / 'scripts/analysis/orientation/plot_comparison.py')
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


class ClusterEnrichmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve() / 'wt_cpx'
        self.system = self.root / 'synaptic_vesicle'
        self.system.mkdir(parents=True)
        self.addCleanup(plt.close, 'all')

    def test_calculation_only_neighborhoods_frames_counts_and_cleanup(self):
        index = self.system / 'clusters.ndx'
        index.write_text('[Cluster_0001]\n1 2 3\n[Cluster_0002]\n4 6\n')
        u = make_universe(self.system / 'combined_replicas.xtc')
        args = calc.parser().parse_args([
            '--input-dir', str(self.system), '--ndx', index.name,
            '--n-clusters', '2', '--straight', '1', '--bent', '2', '--analyses', 'neighborhood'])
        with patch.object(calc, 'require_files'), patch.object(calc.mda, 'Universe', return_value=u), \
             patch.object(u.trajectory, 'close', wraps=u.trajectory.close) as close, \
             redirect_stdout(io.StringIO()):
            calc.run(args)
            close.assert_called_once()
        files = sorted(self.system.glob('conformation/cluster/*/contacts/*'))
        self.assertEqual([f.name for f in files], ['lipid_neighborhood.csv'] * 2)
        for name, frames, counts in [('straight', [0, 1, 2], [4, 4, 4]), ('bent', [3, 5], [4, 4])]:
            meta, table = read_csv(self.system / 'conformation/cluster' / name / 'contacts/lipid_neighborhood.csv')
            self.assertEqual(list(table.frame), frames)
            self.assertEqual([json.loads(cell)['POPC'] for cell in table.cluster], counts)
            self.assertEqual(meta['conformation'], name)
            self.assertEqual(meta['radius_nm'], 1.2)

    def test_within_replica_temporal_spread_excludes_empty_neighborhoods(self):
        def summarize(counts, reference):
            cells = [json.dumps(dict(zip(reference, row))) for row in counts.tolist()]
            data = pd.DataFrame({'time_ns': np.arange(len(cells)), 'cluster': cells})
            rows, _ = workflow.enrichment(data, ['cluster'], reference)
            return [row for row in rows if row['replica'] == 'cluster']

        rows = summarize(np.array([[1., 0], [0, 3], [0, 0]]), {'POPC': .5, 'DOPS': .5})
        np.testing.assert_allclose([row['enrichment'] for row in rows], [1, 1])
        np.testing.assert_allclose([row['enrichment_stdev'] for row in rows], [1, 1])
        self.assertEqual(rows[0]['n_empty_frames'], 1)
        constant = summarize(np.tile([1., 6.], (3, 1)), {'POPC': .35, 'DOPS': .15})
        np.testing.assert_allclose([row['enrichment_stdev'] for row in constant], [0., 0.], atol=1e-14)
        empty = summarize(np.zeros((2, 2)), {'POPC': .5, 'DOPS': .5})
        self.assertTrue(np.isnan(empty[0]['enrichment']))
        with self.assertRaisesRegex(ValueError, 'zero reference'):
            summarize(np.array([[0, 1]]), {'POPC': 1., 'DOPS': 0.})

    def populate(self):
        for membrane in MEMBRANES:
            system = self.root / membrane
            reference = workflow.reference_composition(membrane)
            counts = {lipid: index + 1 for index, lipid in enumerate(reference)}
            empty = {lipid: 0 for lipid in reference}
            for conformation in workflow.CONFORMATIONS:
                meta = {'system_names': ['wt_cpx', membrane], 'resolution': 'AA',
                        'radius_nm': 1.2, 'conformation': conformation,
                        'replica_frame_ranges': [dict(replica='R1', start_frame=0, stop_frame=2),
                                                 dict(replica='R2', start_frame=2, stop_frame=3)]}
                table = pd.DataFrame({'frame': [0, 1, 2], 'time_ns': [0., .1, 0.],
                                      'cluster': [json.dumps(counts), json.dumps(empty), json.dumps(counts)]})
                path = system / 'conformation/cluster' / conformation / 'contacts/lipid_neighborhood.csv'
                if conformation == 'general':
                    path = system / 'contacts/lipid_neighborhood.csv'
                    table = table.rename(columns={'cluster': 'R1'})
                    table['time_ns'] = [0., .1, .2]
                    table['R2'] = [json.dumps(counts), None, None]
                with redirect_stdout(io.StringIO()):
                    write_csv(path, meta, table)

    def test_comparison_paths_labels_shared_scale_and_no_time_plots(self):
        self.populate()
        saved = []
        def save(fig, path):
            fig.canvas.draw()
            axes = [ax for ax in fig.axes if ax.images]
            for ax in axes:
                self.assertEqual([label.get_text() for label in ax.get_yticklabels()],
                                 ['All', 'Straight', 'Bent'])
            self.assertEqual(len({ax.images[0].get_clim() for ax in axes}), 1)
            saved.append(path)
        for extra in [['--membrane', 'synaptic_vesicle'], []]:
            args = workflow.parser(workflow.__doc__).parse_args(['--aa-dir', str(self.root), *extra])
            with patch.object(workflow, 'save_figure', side_effect=save), redirect_stdout(io.StringIO()):
                workflow.run(args)
        self.assertEqual(len(saved), 6)
        self.assertEqual(saved[0].parent, self.system / 'conformation/cluster/comparisons/contacts/plots')
        self.assertEqual(saved[2].parent, self.root / 'plasma_membrane/conformation/cluster/comparisons/contacts/plots')
        self.assertEqual(saved[4].parent, self.system / 'conformation/cluster/comparisons/contacts/plots')
        self.assertFalse(any('time' in path.name for path in saved))
        _, table = read_csv(self.system / 'conformation/cluster/comparisons/contacts/table_summaries/lipid_enrichment.csv')
        self.assertEqual(set(table.membrane), {'synaptic_vesicle'})
        self.assertEqual(table.loc[(table.conformation == 'general') & (table.replica == 'mean'), 'n_frames'].iloc[0], 4)

    def test_mismatched_radius_rejected_before_output(self):
        self.populate()
        path = self.system / 'conformation/cluster/bent/contacts/lipid_neighborhood.csv'
        meta, data = read_csv(path); meta['radius_nm'] = 2.
        with redirect_stdout(io.StringIO()):
            write_csv(path, meta, data)
        args = workflow.parser(workflow.__doc__).parse_args(['--aa-dir', str(self.root), '--membrane', 'synaptic_vesicle'])
        with self.assertRaisesRegex(ValueError, 'different radius_nm'):
            workflow.run(args)
        self.assertFalse((self.system / 'conformation/cluster/comparisons/contacts/table_summaries/lipid_enrichment.csv').exists())

    def test_orientation_membrane_colors_original_and_cluster(self):
        sample = {'values': {'tilt_deg': np.array([70, 80, 90])}}
        for membrane in MEMBRANES:
            color = orientation_plot.COLORS[membrane]
            for group in ['AA', 'CG']:
                fig = original.plot_quantity({('wt_cpx', group): sample}, 'tilt_deg',
                                             ['wt_cpx'], [group], False, membrane=membrane)
                np.testing.assert_allclose(fig.axes[0].patches[0].get_facecolor(), to_rgba(color, .85))
                plt.close(fig)
            fig = orientation_plot.plot_quantity({('general', membrane): sample}, 'tilt_deg',
                                                 ['general'], [membrane], False)
            np.testing.assert_allclose(fig.axes[0].patches[0].get_facecolor(), to_rgba(color, .85))
            plt.close(fig)


if __name__ == '__main__':
    unittest.main()
