"""Check frame unions, comparison routing and contact plotting conventions."""
from argparse import Namespace
import json
from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib.colors as colors
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis/contacts'))
import contact_summary_helpers as helpers
import contact_occupancy as occupancy
import calc_attachment_fractions as attachment
import plot_residue_occupancy as logo
import plot_contact_map as contact_map
import calc_plot_lipid_enrichment as lipid
from analysis_helpers import read_csv, write_csv


def args(**kwargs):
    """Build CLI arguments with the new explicit resolution roots."""
    return Namespace(**(dict(input_dir=None, parent_dir=None, aa_dir=None, cg_dir=None, bin_ns=10.) | kwargs))


def make_system(root, protein='wt_cpx', resolution='AA', membrane='plasma_membrane'):
    """Create minimal saved outputs with unequal replica lengths and known frame fractions."""
    system = root.resolve() / protein / membrane
    identities = {'0': [1, 'ALA'], '1': [2, 'LYS'], '2': [3, 'POPC'], '3': [4, 'POPE']}
    meta = {'system_names': [protein, membrane], 'resolution': resolution,
            'step': 1, 'equilibration_time_ns': 100.,
            'replicas': {r: {'residues': identities} for r in ['R1', 'R2', 'R3']}}
    data = pd.DataFrame({'frame': [0, 1, 2], 'time_ns': [100., 101., 102.],
                         'R1': [1, 0, 1], 'R2': [1, 0, np.nan], 'R3': [0, np.nan, np.nan]})
    write_csv(system / 'contacts/membrane_contact.csv', meta, data)
    contact = data.copy()
    for r in ['R1', 'R2', 'R3']:
        contact[r] = contact[r].map(lambda v: np.nan if pd.isna(v) else json.dumps([[0, 2, 'headgroup', .2]] if v else []))
    write_csv(system / 'contacts/residue_lipid_contacts.csv',
              {**meta, 'event_fields': ['peptide_resindex', 'lipid_resindex', 'region', 'min_distance_nm']}, contact)
    if resolution == 'AA':
        events = contact.copy()
        for r in ['R1', 'R2', 'R3']:
            events[r] = events[r].map(lambda v: np.nan if pd.isna(v) else '[]')
        for kind, fields in [('hydrogen_bonds', ['donor_index', 'hydrogen_index', 'acceptor_index',
                                               'peptide_resindex', 'lipid_resindex', 'distance_nm', 'angle_deg']),
                             ('charged_contacts', ['peptide_resindex', 'peptide_group', 'lipid_resindex',
                                                   'lipid_group', 'peptide_atoms', 'lipid_atoms', 'distance_nm'])]:
            write_csv(system / f'contacts/{kind}.csv', {**meta, 'event_fields': fields}, events)
        for r in ['R1', 'R2', 'R3']:
            contact[r] = contact[r].map(lambda v: np.nan if pd.isna(v) else '{"POPC":1,"POPE":3}')
        write_csv(system / 'contacts/lipid_neighborhood.csv', {**meta, 'radius_nm': 1.2}, contact)
    return system


class ContactSummaryTests(unittest.TestCase):
    def test_attachment_averages_replica_fractions(self):
        rows = attachment.attachment_rows(pd.DataFrame({'R1': [1, 0, 1], 'R2': [0, np.nan, np.nan]}), ['R1', 'R2'])
        self.assertEqual(rows[-1]['n_frames'], 4)
        self.assertEqual(rows[-1]['attachment_fraction'], 1 / 3)
        self.assertAlmostEqual(rows[-1]['attachment_fraction_stddev'], np.sqrt(2) / 3)
        with self.assertRaises(ValueError):
            attachment.attachment_rows(pd.DataFrame({'R1': [2]}), ['R1'])

    def test_regional_occupancy_unions_and_legacy_mapping(self):
        ids = {'4': [1, 'ALA'], '5': [2, 'LYS'], '6': [3, 'POPC'], '7': [4, 'POPC']}
        meta = {'event_fields': ['peptide_resindex', 'lipid_resindex', 'region', 'min_distance_nm'],
                'replicas': {r: {'residues': ids} for r in ('R1', 'R2')}}
        events = [[4, 6, 'headgroup', .2], [4, 7, 'headgroup', .2],
                  [4, 6, 'linker', .2], [4, 7, 'sterol_body', .2]]
        data = pd.DataFrame({'R1': [json.dumps(events), '[]'], 'R2': ['[]', np.nan]})
        residues, pairs = occupancy.contact_tables(meta, data, ['R1', 'R2'])
        self.assertEqual(set(pairs.region), {'all', 'headgroup', 'acyl_chain'})
        np.testing.assert_allclose(residues[residues.peptide_resid == 1].frame_fraction, [1/3]*3)
        np.testing.assert_allclose(residues[residues.peptide_resid == 2].frame_fraction, 0)
        self.assertEqual(set(pairs.n_frames), {3})

    def test_enrichment_averages_fractions_not_counts(self):
        data = pd.DataFrame({'time_ns': [100., 101., 102.],
                             'R1': [json.dumps(d) for d in [{'A': 1, 'B': 1}, {'A': 9, 'B': 1}, {'A': 0, 'B': 0}]],
                             'R2': [json.dumps({'A': 0, 'B': 2}), np.nan, np.nan]})
        rows, traces = lipid.enrichment(data, ['R1', 'R2'], {'A': .5, 'B': .5})
        table = pd.DataFrame(rows).set_index(['replica', 'lipid'])
        self.assertAlmostEqual(table.loc[('R1', 'A'), 'enrichment'], 1.4)
        self.assertAlmostEqual(table.loc[('mean', 'A'), 'enrichment'], .7)
        self.assertAlmostEqual(table.loc[('mean', 'A'), 'enrichment_stdev'], 1.4 / np.sqrt(2))
        self.assertEqual(table.loc[('mean', 'A'), 'n_frames'], 4)
        self.assertTrue(np.isnan(traces['R1'][1][-1]).all())
        with self.assertRaisesRegex(ValueError, 'species'):
            lipid.enrichment(data, ['R1'], {'A': 1.})

    def test_empty_replica_and_zero_reference(self):
        data = pd.DataFrame({'time_ns': [100.], 'R1': ['{"A":1,"B":0}'], 'R2': [np.nan]})
        rows, traces = lipid.enrichment(data, ['R1', 'R2'], {'A': 1., 'B': 0.})
        self.assertEqual(len(traces['R2'][0]), 0)
        self.assertTrue(np.isnan(next(r['enrichment'] for r in rows if r['lipid'] == 'B')))
        data.loc[0, 'R1'] = '{"A":1,"B":1}'
        with self.assertRaisesRegex(ValueError, 'zero reference'):
            lipid.enrichment(data, ['R1'], {'A': 1., 'B': 0.})

    def test_composition_and_time_bins(self):
        with patch.object(lipid, 'LEAFLET_COMPOSITIONS', [('pm', {'A': None})]):
            with self.assertRaisesRegex(ValueError, 'Fill LEAFLET'):
                lipid.reference_composition('pm')
        with patch.object(lipid, 'LEAFLET_COMPOSITIONS', [('pm', {'A': 25, 'B': 75})]):
            self.assertEqual(lipid.reference_composition('pm'), {'A': .25, 'B': .75})
        times, values = lipid.time_bins(np.array([100., 101., 130.]), np.array([[1.], [3.], [5.]]), 10.)
        np.testing.assert_array_equal(times, [105., 115., 125., 135.])
        self.assertEqual(values[0, 0], 2.)
        self.assertTrue(np.isnan(values[1:3]).all())

    def test_sampling_and_resolution_checks(self):
        with TemporaryDirectory() as tmp, patch.object(helpers, 'ANALYSIS_ROOT', Path(tmp)):
            system = make_system(Path(tmp))
            with self.assertRaisesRegex(ValueError, 'cg-dir'):
                helpers.discover(args(cg_dir=Path(tmp)), 'membrane_contact.csv')
            with self.assertRaisesRegex(ValueError, 'mixture'):
                helpers.discover(args(input_dir=system, aa_dir=Path(tmp)), 'membrane_contact.csv')
            path = system / 'contacts/membrane_contact.csv'
            meta, data = read_csv(path)
            data.loc[2, 'time_ns'] = 104.
            write_csv(path, meta, data)
            with self.assertRaisesRegex(ValueError, 'evenly spaced'):
                helpers.load(system, path.name)

    def test_single_system_only_pooled_region_outputs(self):
        with TemporaryDirectory() as tmp, patch.object(helpers, 'ANALYSIS_ROOT', Path(tmp)):
            system = make_system(Path(tmp))
            with patch.object(logo, 'plot_figure') as plot:
                logo.run(args(input_dir=system))
            self.assertEqual(plot.call_count, 2)
            self.assertTrue(all(call.kwargs['single'] for call in plot.call_args_list))
            self.assertTrue(any(call.args[1].name == 'logo_regions_pm.png'
                                for call in plot.call_args_list))
            panel = plot.call_args_list[0].args[0][0]
            self.assertEqual(panel[1], 'AK')
            np.testing.assert_allclose(panel[3]['all'], [.5, 0])
            self.assertFalse(list(Path(tmp).rglob('comparisons')))

    def test_logo_routes_aa_cg_and_separate_peptides(self):
        with TemporaryDirectory() as tmp, patch.object(helpers, 'ANALYSIS_ROOT', Path(tmp)):
            aa, cg = Path(tmp).resolve() / 'AA', Path(tmp).resolve() / 'CG/beta_martini3007'
            proteins = ['amphi', 'epsin', 'endo', 'wt_cpx', 'v4e_cpx', 'a8e_cpx']
            for root, resolution in ((aa, 'AA'), (cg, 'CG')):
                for protein in proteins:
                    make_system(root, protein, resolution)
            with patch.object(logo, 'plot_figure') as plot:
                logo.run(args(aa_dir=aa, cg_dir=cg))
            comparisons = {call.args[1]: call.args[0] for call in plot.call_args_list
                           if 'comparisons' in call.args[1].parts}
            self.assertIn(cg / 'comparisons/contacts/plots/contact_logo_cpx_pm.png', comparisons)
            trio = comparisons[aa / 'comparisons/contacts/plots/contact_logo_pm.png']
            self.assertEqual([p[0] for p in trio], [logo.PRETTY_NAMES[p] for p in
                             ['wt_cpx', 'v4e_cpx', 'a8e_cpx', 'amphi', 'endo', 'epsin']])
            for peptide in ('endo', 'epsin'):
                panels = comparisons[Path(tmp).resolve() / f'comparisons/contacts/plots/contact_logo_{peptide}_pm.png']
                self.assertEqual([p[0] for p in panels], ['AA', 'CG'])
            self.assertEqual(len(comparisons), 16)

    def test_attachment_and_enrichment_destinations(self):
        with TemporaryDirectory() as tmp, patch.object(helpers, 'ANALYSIS_ROOT', Path(tmp)):
            root = Path(tmp).resolve()
            aa, cg = root / 'AA', root / 'CG/beta_martini3007'
            make_system(aa)
            make_system(cg, resolution='CG')
            attachment.run(args(cg_dir=cg))
            self.assertTrue((cg / 'comparisons/contacts/table_summaries/attachment_fractions_pm.csv').is_file())
            attachment.run(args(aa_dir=aa, cg_dir=cg))
            _, table = read_csv(root / 'comparisons/contacts/table_summaries/attachment_fractions_pm.csv')
            np.testing.assert_allclose(table[['AA', 'CG']], .39)
            with (patch.object(lipid, 'LEAFLET_COMPOSITIONS', [('plasma_membrane', {'POPC': 1, 'POPE': 1})]),
                  patch.object(lipid, 'plot_traces'), patch.object(lipid, 'plot_comparison') as plot):
                lipid.run(args(aa_dir=aa, cg_dir=cg))
            self.assertEqual(plot.call_args.args[1].parent, aa / 'comparisons/contacts/plots')
            self.assertEqual(helpers.comparison_destination(args(), [root],
                [cg / 'wt_cpx/plasma_membrane'], 'CG'), cg / 'comparisons/contacts')

    def test_logo_axes_lengths_labels_and_terminal_color(self):
        panels = [('Long', 'AKDE', [1, 2, 3, 4], {r: np.ones(4) for r in logo.REGIONS}),
                  ('Short', 'AK', [1, 2], {r: np.ones(2) for r in logo.REGIONS})]
        with patch.object(logo, 'save_figure') as save:
            logo.plot_figure(panels, Path('/tmp/unused.png'))
        fig = save.call_args.args[0]
        self.assertIsNone(fig._suptitle)
        axes = [ax for ax in fig.axes if ax.get_label().startswith('plot')]
        self.assertEqual(len(axes), 2)
        self.assertEqual([len(ax.patches) for ax in axes], [4, 2])
        self.assertEqual(axes[0].get_ylabel(), 'Occupancy')
        self.assertEqual(axes[-1].get_xlabel(), 'Residue')
        np.testing.assert_allclose(axes[0].patches[0].get_facecolor()[:3], colors.to_rgb('#2166ac'))

    def test_heatmap_threshold_colors_alpha_and_sampling(self):
        with TemporaryDirectory() as tmp, patch.object(helpers, 'ANALYSIS_ROOT', Path(tmp)):
            system = make_system(Path(tmp))
            meta, data, replicas, source = helpers.load(system, 'residue_lipid_contacts.csv')
            _, table = occupancy.contact_tables(meta, data, replicas)
            pairs = table[table.region == 'all'].drop(columns=['region']).copy()
            for kind, count in [('hbonds', 1), ('charged', 2)]:
                pairs['contact_frames'] = np.where(pairs.peptide_resid.eq(1) & pairs.lipid_resname.eq('POPC'), count, 0)
                pairs['frame_fraction'] = pairs.contact_frames / pairs.n_frames
                write_csv(system / f'contacts/table_summaries/{kind}_persistence_residue_lipid.csv',
                          {'source_metadata': meta, 'source': source}, pairs)
            flags = contact_map.interaction_flags(system, meta, source, table)
            self.assertEqual(flags[1, 'ALA', 'POPC'], [False, True])
            self.assertEqual(flags[1, 'ALA', 'POPE'], [False, False])
            rgba, interactions, residues, lipids = contact_map.rgba_matrix(table, flags)
            np.testing.assert_allclose(interactions[0, 0, :3], colors.to_rgb(contact_map.COLORS['charged']))
            self.assertEqual(rgba[0, 0, 3], .5)
            self.assertEqual(rgba[1, 0, 3], .5)
            self.assertEqual(rgba[2, 0, 3], 0)
            self.assertEqual(interactions[1, 0, 3], 0)
            with patch.object(contact_map, 'save_figure') as save:
                contact_map.plot_map(table, flags, Path('/tmp/unused.png'), 'AA', mode='regions')
            fig = save.call_args.args[0]
            self.assertEqual([t.get_text() for t in fig.axes[0].get_yticklabels()], ['ALL', 'Head', 'Tail'] * 2)
            bracket = fig.axes[0].lines[0]
            self.assertGreater(bracket.get_xdata()[0], bracket.get_xdata()[1])
            source['replicas']['R1']['n_frames'] += 1
            with self.assertRaisesRegex(ValueError, 'sampling mismatch'):
                contact_map.interaction_flags(system, meta, source, table)

    def test_cli_removes_logo_filters(self):
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            helpers.parser(logo.__doc__).parse_args(['--aa-dir', '.', '--lipid', 'POPC'])


if __name__ == '__main__':
    unittest.main()
