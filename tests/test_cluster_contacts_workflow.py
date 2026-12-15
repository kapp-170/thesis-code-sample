"""Check the shared contact schemas and full cluster postprocessing workflow."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import MDAnalysis as mda
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / 'analysis/conformation/clusters'))
from analysis.conformation.clusters import calc_cluster_contacts as calc
from analysis.conformation.clusters import calc_plot_lipid_enrichment as enrichment
from analysis.conformation.clusters import plot_cluster_residue_occupancy as occupancy
from analysis.contacts.contact_occupancy import contact_tables
from analysis.contacts import plot_residue_occupancy as renderer
from analysis_helpers import read_csv, write_csv


def universe():
    indices = np.r_[np.arange(4), np.repeat(np.arange(4, 12), 2)]
    u = mda.Universe.empty(20, n_residues=12, atom_resindex=indices)
    u.add_TopologyAttr('names', ['CA'] * 4 + ['P', 'C21'] * 8)
    u.add_TopologyAttr('resnames', ['ALA'] * 4 + ['POPC'] * 8)
    u.add_TopologyAttr('resids', np.arange(1, 13))
    u.add_TopologyAttr('masses', np.ones(20))
    helix = [[-3, .5, 12], [-1, -.5, 12], [1, -.5, 12], [3, .5, 12]]
    atoms = list(helix)
    for sign in (1, -1):
        for x, y in [(-2, -2), (-2, 2), (2, -2), (2, 2)]:
            atoms.extend([[x, y, sign * 10], [x, y, sign * 8]])
    xyz = np.tile(np.asarray(atoms, dtype=np.float32), (4, 1, 1))
    xyz[1, :4, 1] += 20  # An observed empty-contact frame.
    u.load_new(xyz, dt=100, dimensions=np.tile([50, 50, 50, 90, 90, 90], (4, 1)))
    return u


class ClusterContactsWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve() / 'wt_cpx'
        self.system = self.root / 'synaptic_vesicle'
        self.system.mkdir(parents=True)
        (self.system / 'clusters.ndx').write_text('[Cluster_0001]\n1 3\n[Cluster_0002]\n2 4\n')
        self.args = calc.parser().parse_args([
            '--input-dir', str(self.system), '--ndx', 'clusters.ndx', '--n', '2',
            '--straight', '1', '--bent', '2', '--lower-cutoff', '.45'])
        self.addCleanup(plt.close, 'all')

    def calculate(self):
        u = universe()
        with patch.object(calc, 'require_files'), patch.object(calc.mda, 'Universe', return_value=u), \
             patch.object(u.trajectory, 'close', wraps=u.trajectory.close) as close, \
             patch.object(calc, 'neighborhood_counts', wraps=calc.neighborhood_counts) as counts, \
             redirect_stdout(io.StringIO()):
            calc.run(self.args)
            close.assert_called_once()
            self.assertEqual(counts.call_count, 4)
        return u

    def general_from_clusters(self):
        """Make a standard General replica stream from the same synthetic records."""
        import pandas as pd
        for filename in calc.FILES.values():
            parts = []
            for name in ('straight', 'bent'):
                meta, table = read_csv(self.system / 'conformation/cluster' / name / 'contacts' / filename)
                parts.append(table)
            table = pd.concat(parts).sort_values('frame').rename(columns={'cluster': 'R1'})
            meta.pop('conformation')
            meta['replicas'] = {'R1': meta['replicas']['cluster']}
            with redirect_stdout(io.StringIO()):
                write_csv(self.system / 'contacts' / filename, meta, table)

    def test_csv_schema_frame_unions_and_two_calculations_only(self):
        self.calculate()
        files = list(self.system.glob('conformation/cluster/*/contacts/*.csv'))
        self.assertEqual(len(files), 4)
        for name, frames, fraction in [('straight', [0, 2], 1.), ('bent', [1, 3], .5)]:
            path = self.system / 'conformation/cluster' / name / 'contacts/residue_lipid_contacts.csv'
            meta, table = read_csv(path)
            self.assertEqual(list(table.columns), ['frame', 'time_ns', 'cluster'])
            self.assertEqual(list(table.frame), frames)
            self.assertEqual(meta['cutoff_nm'], .45)
            contacts, _ = contact_tables(meta, table, ['cluster'])
            for region in ('all', 'headgroup', 'acyl_chain'):
                np.testing.assert_allclose(contacts.loc[contacts.region == region, 'frame_fraction'], fraction)
            for events in table.cluster:
                for event in json.loads(events):
                    self.assertLessEqual(event[3], .45 + 1e-7)
        self.assertFalse(any('hydrogen' in str(path) or 'charged' in str(path) for path in files))

    def test_full_pipeline_paths_and_heatmaps_without_chemical_inputs(self):
        self.calculate()
        self.general_from_clusters()
        saved = []
        def inspect(fig, path):
            fig.canvas.draw()
            images = [ax.images[0] for ax in fig.axes if ax.images and ax.get_label().startswith('plot')]
            if path.name == 'contact_map_residues_sv.png':
                self.assertEqual(len(images), 3)
                np.testing.assert_allclose(images[0].get_array(), .75)
                np.testing.assert_allclose(images[1].get_array(), 1.)
                np.testing.assert_allclose(images[2].get_array(), .5)
            saved.append(path)
        args = occupancy.parser(occupancy.__doc__).parse_args(['--aa-dir', str(self.root)])
        with patch.object(renderer, 'save_figure', side_effect=inspect), redirect_stdout(io.StringIO()):
            occupancy.run(args)
        self.assertEqual(len(saved), 4)
        self.assertIn(self.system / 'conformation/cluster/comparisons/contacts/plots/contact_map_residues_sv.png', saved)
        for name in ('straight', 'bent'):
            self.assertIn(self.system / 'conformation/cluster' / name / 'contacts/plots/contact_map_residues_regions_sv.png', saved)
        args = enrichment.parser(enrichment.__doc__).parse_args([
            '--input-dir', str(self.system), '--replica-frame-counts', '4'])
        with patch.object(enrichment, 'reference_composition', return_value={'POPC': 1.}), \
             patch.object(enrichment, 'save_figure', side_effect=inspect), redirect_stdout(io.StringIO()):
            enrichment.run(args)
        _, table = read_csv(self.system / 'conformation/cluster/comparisons/contacts/table_summaries/lipid_enrichment.csv')
        pooled = table[table.replica == 'mean']
        np.testing.assert_allclose(pooled.enrichment, 1.)
        self.assertEqual(pooled.set_index('conformation').loc['bent', 'n_empty_frames'], 1)
        self.assertIn(self.system / 'conformation/cluster/comparisons/contacts/plots/lipid_enrichment_synaptic_vesicle.png', saved)
        self.assertFalse(any('time' in str(path) or 'hbonds' in str(path) or 'charged' in str(path) for path in saved))

    def test_contact_only_does_not_select_leaflets(self):
        self.args.analyses = ['contacts']
        with patch.object(calc, 'require_files'), patch.object(calc.mda, 'Universe', return_value=universe()), \
             patch.object(calc, 'closest_leaflet', side_effect=AssertionError('not needed')), \
             redirect_stdout(io.StringIO()):
            calc.run(self.args)
        self.assertEqual(len(list(self.system.rglob('*.csv'))), 2)

    def test_cutoff_mismatch_rejected_before_plotting(self):
        self.calculate()
        self.general_from_clusters()
        path = self.system / 'contacts/residue_lipid_contacts.csv'
        meta, table = read_csv(path); meta['cutoff_nm'] = .8
        with redirect_stdout(io.StringIO()):
            write_csv(path, meta, table)
        args = occupancy.parser(occupancy.__doc__).parse_args(['--input-dir', str(self.system)])
        with patch.object(occupancy, 'plot_figure') as draw:
            with self.assertRaisesRegex(ValueError, 'different cutoff_nm'):
                occupancy.run(args)
            draw.assert_not_called()

    def test_required_cutoff_and_no_chemical_options(self):
        self.args.lower_cutoff = None
        with self.assertRaisesRegex(ValueError, 'lower-cutoff'):
            calc.validate_args(self.args)
        action = calc.parser()._option_string_actions['--analyses']
        self.assertEqual(set(action.choices), {'contacts', 'neighborhood'})


if __name__ == '__main__':
    unittest.main()
