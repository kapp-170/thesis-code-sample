"""Check enrichment spread and consistent charge ordering using synthetic data."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis/contacts'))
import calc_plot_lipid_enrichment as lipid
import plot_contact_map as contact_map
from analysis_helpers import ordered_lipids


class LipidPlotTests(unittest.TestCase):
    def test_equal_replica_weights_and_sample_sd_exclude_empty(self):
        data = pd.DataFrame({'time_ns': [0., 1., 2.],
                             'R1': [json.dumps(v) for v in [dict(POPC=1, DOPS=1),
                                                            dict(POPC=9, DOPS=1),
                                                            dict(POPC=0, DOPS=0)]],
                             'R2': ['{"POPC":0,"DOPS":2}', np.nan, np.nan]})
        rows, _ = lipid.enrichment(data, ['R1', 'R2'], {'POPC': .5, 'DOPS': .5})
        table = pd.DataFrame(rows).set_index(['replica', 'lipid'])
        self.assertAlmostEqual(table.loc[('R1', 'POPC'), 'enrichment_stdev'], .4)
        self.assertAlmostEqual(table.loc[('mean', 'POPC'), 'enrichment_stdev'], np.std([1.4, 0], ddof=1))
        self.assertEqual(table.loc[('R2', 'POPC'), 'enrichment_stdev'], 0)
        self.assertAlmostEqual(table.loc[('mean', 'POPC'), 'enrichment'], 0.7)

    def test_empty_and_zero_reference_are_undefined(self):
        data = pd.DataFrame({'time_ns': [0.], 'R1': ['{"POPC":1,"DOPS":0}'],
                             'R2': ['{"POPC":0,"DOPS":0}'], 'R3': [np.nan]})
        rows, _ = lipid.enrichment(data, ['R1', 'R2', 'R3'], {'POPC': 1., 'DOPS': 0.})
        for row in rows:
            expected_nan = row['lipid'] == 'DOPS' or row['replica'] in ('R2', 'R3', 'mean')
            self.assertEqual(bool(np.isnan(row['enrichment_stdev'])), expected_nan)

    def test_charge_order_and_contact_matrix_alignment(self):
        names = ['SAPI2', 'SAPI', 'POPE', 'POPC', 'DOPS', 'CHL1']
        expected = ['POPC', 'POPE', 'CHL1', 'DOPS', 'SAPI', 'SAPI2']
        self.assertEqual(ordered_lipids(names), expected)
        self.assertEqual(ordered_lipids(['SAP6', 'CHOL', 'DOPS', 'POPC']), ['POPC', 'CHOL', 'DOPS', 'SAP6'])
        with self.assertRaisesRegex(ValueError, 'net charges'):
            ordered_lipids(['UNKNOWN'])
        table = pd.DataFrame([dict(peptide_resid=1, peptide_resname='ALA', lipid_resname=n,
                                   region=r, frame_fraction=(i + 1) / 10)
                              for i, n in enumerate(names) for r in contact_map.MAP_REGIONS])
        flags = {(1, 'ALA', n): (False, False) for n in names}
        regions, interactions, _, labels = contact_map.rgba_matrix(table, flags)
        self.assertEqual(labels, expected)
        expected_alpha = [(names.index(n) + 1) / 10 for n in expected]
        np.testing.assert_allclose(interactions[:, 0, 3], expected_alpha)
        np.testing.assert_allclose(regions[:, 0, 3], np.repeat(expected_alpha, 3))

    def test_comparison_labels_values_and_grey_scale(self):
        table = pd.DataFrame([dict(protein='wt_cpx', replica='mean', lipid=n,
                                   enrichment=v, enrichment_stdev=v)
                              for n, v in [('SAPI2', 2.), ('POPC', 0.), ('DOPS', np.nan)]])
        for statistic in ['enrichment', 'enrichment_stdev']:
            with patch.object(lipid, 'save_figure') as save:
                lipid.plot_comparison(table, Path('/tmp/unused.png'), statistic)
            fig = save.call_args.args[0]
            ax = fig.axes[0]
            self.assertEqual([t.get_text() for t in ax.get_xticklabels()], ['POPC', 'DOPS', 'SAPI2'])
            image = ax.images[0]
            np.testing.assert_allclose(image.get_array().filled(np.nan), [[0., np.nan, 2.]], equal_nan=True)
            if statistic == 'enrichment_stdev':
                np.testing.assert_allclose(image.cmap(1.)[:3], [.2] * 3)
                self.assertEqual(image.norm.vmin, 0)
            fig.canvas.draw()
        for value in [0., np.nan]:
            table['enrichment_stdev'] = value
            with patch.object(lipid, 'save_figure') as save:
                lipid.plot_comparison(table, Path('/tmp/unused.png'), 'enrichment_stdev')
            self.assertGreater(save.call_args.args[0].axes[0].images[0].norm.vmax, 0)


if __name__ == '__main__':
    unittest.main()
