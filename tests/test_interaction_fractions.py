"""Numerical and saved-CSV checks for whole-protein interaction fractions."""
from argparse import Namespace
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis/contacts'))
import calc_interaction_fractions as fractions
import contact_summary_helpers as helpers
from analysis_helpers import read_csv, write_csv


def inputs():
    ids = {'0': [1, 'LYS'], '1': [2, 'POPC']}
    meta = dict(resolution='AA', system_names=['wt_cpx', 'plasma_membrane'],
                step=1, equilibration_time_ns=100.,
                event_fields=['peptide_resindex', 'lipid_resindex'],
                replicas={r: {'residues': ids} for r in ('R1', 'R2', 'R3')})
    c = pd.DataFrame(dict(frame=[0, 1, 2, 3], time_ns=[100., 101., 102., 103.],
                         R1=['[[0,1],[0,1]]', '[[0,1]]', '[]', '[]'],
                         R2=['[[0,1]]', None, None, None], R3=[None] * 4))
    h = c.copy()
    h['R1'] = ['[[0,1]]', '[]', '[[0,1]]', '[]']
    h['R2'] = ['[]', None, None, None]
    return (meta, c, ['R1', 'R2', 'R3']), (deepcopy(meta), h, ['R1', 'R2', 'R3'])


class InteractionFractionsTests(unittest.TestCase):
    def test_overlap_duplicates_missing_and_replica_statistics(self):
        rows = pd.DataFrame(fractions.fraction_rows(*inputs())).set_index(['replica', 'interaction'])
        np.testing.assert_allclose(rows.loc['R1'].frame_fraction, [.5, .5, .25, .75])
        np.testing.assert_allclose(rows.loc['mean'].frame_fraction, [.75, .25, .125, .875])
        self.assertAlmostEqual(rows.loc[('mean', 'charged'), 'frame_fraction_stddev'], np.sqrt(.125))
        self.assertEqual(rows.loc[('mean', 'charged'), 'n_frames'], 5)
        self.assertEqual(rows.loc[('mean', 'charged'), 'interaction_frames'], 3)
        self.assertEqual(rows.loc[('mean', 'charged'), 'n_replicas'], 2)
        self.assertTrue(rows.loc['R3'].frame_fraction.isna().all())
        # Union identity holds independently for every replica and for replica means.
        for replica in ('R1', 'R2', 'mean'):
            f = rows.loc[replica].frame_fraction
            self.assertAlmostEqual(f['either'], f['charged'] + f['hbonds'] - f['both'])

    def test_single_replica_sd(self):
        c, h = inputs()
        rows = fractions.fraction_rows((*c[:2], ['R1']), (*h[:2], ['R1']))
        self.assertTrue(all(np.isnan(r['frame_fraction_stddev']) for r in rows))

    def test_reject_mismatches_and_invalid_events(self):
        for change, message in (
                (lambda h: h[1].loc.__setitem__((slice(None), 'time_ns'), [100., 101., 102., 104.]), 'sampling'),
                (lambda h: h[1].loc.__setitem__((0, 'R2'), None), 'sampling'),
                (lambda h: h[0]['replicas']['R1']['residues'].__setitem__('0', [1, 'ARG']), 'identity'),
                (lambda h: h[1].loc.__setitem__((0, 'R1'), '[[999,1]]'), 'indices'),
                (lambda h: h[1].loc.__setitem__((0, 'R1'), '{}'), 'event lists'),
                (lambda h: h[0].__setitem__('step', 2), 'metadata'),
                (lambda h: h[2].pop(), 'replica')):
            with self.subTest(message=message):
                c, h = inputs()
                change(h)
                with self.assertRaisesRegex(ValueError, message):
                    fractions.fraction_rows(c, h)

    def test_saved_batch_routing_and_nested_control_exclusion(self):
        with TemporaryDirectory() as tmp, patch.object(helpers, 'ANALYSIS_ROOT', Path(tmp)):
            root = Path(tmp).resolve()
            for batch in (root, root / 'orientation_control'):
                for membrane in fractions.MEMBRANE_SUFFIXES:
                    for kind, loaded in zip(('charged', 'hbonds'), inputs()):
                        meta, data, _ = loaded
                        meta['system_names'][1] = membrane
                        write_csv(batch / 'wt_cpx' / membrane / 'contacts' / fractions.FILES[kind], meta, data)
            fractions.run(Namespace(aa_dir=root))
            destination = root / 'comparisons/contacts/table_summaries'
            for suffix in ('pm', 'sv'):
                meta, data = read_csv(destination / f'interaction_fractions_{suffix}.csv')
                self.assertEqual(len(data), 4)
                self.assertEqual(list(data.columns),
                                 ['protein', 'interaction', 'frame_fraction', 'frame_fraction_stddev'])
                self.assertEqual(len(meta['sources']), 1)
                self.assertEqual(set(data.protein), {'wt_cpx'})
                self.assertAlmostEqual(data.query("interaction == 'both'").frame_fraction.item(), .125)
                self.assertAlmostEqual(data.query("interaction == 'charged'").frame_fraction_stddev.item(), np.sqrt(.125))
            self.assertFalse((root / 'orientation_control/comparisons').exists())
            fractions.run(Namespace(aa_dir=root / 'orientation_control'))
            self.assertTrue((root / 'orientation_control/comparisons/contacts/table_summaries/interaction_fractions_pm.csv').exists())

    def test_missing_partner_file_prevents_output(self):
        with TemporaryDirectory() as tmp, patch.object(helpers, 'ANALYSIS_ROOT', Path(tmp)):
            root = Path(tmp).resolve()
            for kind, loaded in zip(('charged', 'hbonds'), inputs()):
                meta, data, _ = loaded
                write_csv(root / 'wt_cpx/plasma_membrane/contacts' / fractions.FILES[kind], meta, data)
            meta, data, _ = inputs()[0]
            meta['system_names'][0] = 'epsin'
            write_csv(root / 'epsin/plasma_membrane/contacts/charged_contacts.csv', meta, data)
            with self.assertRaisesRegex(ValueError, 'both interaction CSVs'):
                fractions.run(Namespace(aa_dir=root))
            self.assertFalse((root / 'comparisons').exists())


if __name__ == '__main__':
    unittest.main()
