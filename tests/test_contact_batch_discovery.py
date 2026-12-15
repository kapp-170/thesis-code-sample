"""Regression checks for direct contact-system discovery and attachment comparisons."""
from argparse import Namespace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis/contacts'))
import contact_summary_helpers as helpers
import calc_attachment_fractions as attachment
from analysis_helpers import read_csv, write_csv, find_system_dirs


def args(**kwargs):
    return Namespace(**(dict(input_dir=None, parent_dir=None, aa_dir=None, cg_dir=None) | kwargs))


def make_system(root, resolution='AA', protein='wt_cpx', membrane='plasma_membrane'):
    system = root / protein / membrane
    meta = dict(system_names=[protein, membrane], resolution=resolution)
    data = pd.DataFrame(dict(frame=[0, 1], time_ns=[100., 101.], R1=[1, 0]))
    for filename in ('membrane_contact.csv', 'residue_lipid_contacts.csv',
                     'lipid_neighborhood.csv', 'hydrogen_bonds.csv', 'charged_contacts.csv'):
        write_csv(system / 'contacts' / filename, meta, data)
    return system


class ContactBatchDiscoveryTests(unittest.TestCase):
    def test_replica_mean_and_sample_stddev(self):
        data = pd.DataFrame({'R1': [1, 0, 1], 'R2': [0, np.nan, np.nan],
                             'R3': [np.nan] * 3})
        rows = attachment.attachment_rows(data, list(data))
        self.assertEqual(rows[-1]['replica'], 'mean')
        self.assertEqual(rows[-1]['n_replicas'], 2)
        self.assertAlmostEqual(rows[-1]['attachment_fraction'], 1 / 3)
        self.assertAlmostEqual(rows[-1]['attachment_fraction_stddev'], np.sqrt(2) / 3)
        self.assertTrue(np.isnan(rows[2]['attachment_fraction']))
        for replicas in (['R1'], ['R3']):
            self.assertTrue(np.isnan(attachment.attachment_rows(data, replicas)[-1]['attachment_fraction_stddev']))
        with self.assertRaises(ValueError):
            attachment.attachment_rows(pd.DataFrame({'R1': [2]}), ['R1'])

    def test_saved_comparison_uses_replica_statistics(self):
        with TemporaryDirectory() as tmp, patch.object(helpers, 'ANALYSIS_ROOT', Path(tmp)):
            root = Path(tmp).resolve()
            system = make_system(root)
            path = system / 'contacts/membrane_contact.csv'
            meta, _ = read_csv(path)
            write_csv(path, meta, pd.DataFrame(dict(frame=[0, 1, 2], time_ns=[100., 101., 102.],
                                                  R1=[1, 0, 1], R2=[0, np.nan, np.nan])))
            attachment.run(args(aa_dir=root))
            _, table = read_csv(root / 'comparisons/contacts/table_summaries/attachment_fractions_pm.csv')
            self.assertEqual(table.AA.item(), .33)
            self.assertEqual(table.AA_stddev.item(), .47)
            self.assertTrue(pd.isna(table.CG_stddev.item()))

    def test_only_direct_systems_for_all_saved_contact_inputs(self):
        with TemporaryDirectory() as tmp, patch.object(helpers, 'ANALYSIS_ROOT', Path(tmp)):
            root = Path(tmp).resolve()
            direct = make_system(root)
            control = make_system(root / 'orientation_control')
            make_system(root / 'other' / 'nested')
            make_system(direct / 'conformation/cluster/straight')
            for filename in ('membrane_contact.csv', 'residue_lipid_contacts.csv',
                             'lipid_neighborhood.csv', 'hydrogen_bonds.csv', 'charged_contacts.csv'):
                for options in (args(aa_dir=root), args(parent_dir=[root])):
                    with self.subTest(filename=filename, options=options):
                        self.assertEqual(helpers.discover(options, filename)[0], [direct])
                self.assertEqual(helpers.discover(args(input_dir=control), filename)[0], [control])
                self.assertEqual(helpers.discover(args(aa_dir=root / 'orientation_control'), filename)[0], [control])

    def test_nested_only_root_is_not_discovered(self):
        with TemporaryDirectory() as tmp, patch.object(helpers, 'ANALYSIS_ROOT', Path(tmp)):
            make_system(Path(tmp) / 'orientation_control')
            with self.assertRaisesRegex(ValueError, 'No contacts/'):
                helpers.discover(args(aa_dir=Path(tmp)), 'membrane_contact.csv')

    def test_attachment_comparisons_for_every_batch_mode(self):
        with TemporaryDirectory() as tmp, patch.object(helpers, 'ANALYSIS_ROOT', Path(tmp)):
            root = Path(tmp).resolve()
            aa, cg = root / 'AA', root / 'CG'
            systems = [make_system(aa), make_system(cg, 'CG')]
            controls = [make_system(aa / 'orientation_control'),
                        make_system(cg / 'orientation_control', 'CG')]
            attachment.run(args(input_dir=systems[0]))
            self.assertFalse(list(root.rglob('comparisons')))
            for options, destination, present in (
                    (args(aa_dir=aa), aa, ['AA']),
                    (args(cg_dir=cg), cg, ['CG']),
                    (args(parent_dir=[aa]), aa, ['AA']),
                    (args(parent_dir=[cg]), cg, ['CG']),
                    (args(parent_dir=[aa, cg]), root, ['AA', 'CG'])):
                attachment.run(options)
                output = destination / 'comparisons/contacts/table_summaries'
                _, table = read_csv(output / 'attachment_fractions_pm.csv')
                self.assertEqual(table.peptide.tolist(), ['wt_cpx'])
                for resolution in ('AA', 'CG'):
                    if resolution in present:
                        self.assertEqual(table[resolution].item(), .5)
                    else:
                        self.assertTrue(pd.isna(table[resolution].item()))
                self.assertTrue((output / 'attachment_fractions_sv.csv').is_file())
            for system in systems:
                _, table = read_csv(system / 'contacts/table_summaries/attachment_fractions.csv')
                self.assertEqual(table.loc[table.replica == 'mean', 'attachment_fraction'].item(), .5)
            make_system(aa, protein='epsin', membrane='synaptic_vesicle')
            attachment.run(args(aa_dir=aa, cg_dir=cg))
            destination = root / 'comparisons/contacts'
            meta, table = read_csv(destination / 'table_summaries/attachment_fractions_pm.csv')
            self.assertEqual(table.peptide.tolist(), ['wt_cpx'])
            self.assertEqual(table[['AA', 'CG']].values.tolist(), [[.5, .5]])
            self.assertEqual(len(meta['sources']), 2)
            self.assertTrue(all('orientation_control' not in s['source'] for s in meta['sources']))
            _, sv = read_csv(destination / 'table_summaries/attachment_fractions_sv.csv')
            self.assertEqual(sv.AA.item(), .5)
            self.assertTrue(pd.isna(sv.CG.item()))
            for control in controls:
                self.assertFalse((control / 'contacts/table_summaries').exists())

    def test_trajectory_calculator_discovery_is_already_direct(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            direct = make_system(root)
            make_system(root / 'orientation_control')
            with patch('analysis_helpers.PROTEINS', ['wt_cpx']), patch('analysis_helpers.MEMBRANES', ['plasma_membrane']):
                self.assertEqual(find_system_dirs(None, root, ['contacts/membrane_contact.csv'],
                                                 'protein+membrane', replica_files=False), [direct])


if __name__ == '__main__':
    unittest.main()
