"""Check pooled residue–lipid interaction fractions and the minimal output schema."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis/contacts'))
import calc_interaction_persistence as c
from analysis_helpers import read_csv


def metadata(kind='hbonds'):
    """Return peptide/lipid labels with replica-local topology indices."""
    identities = {'0': [1, 'LYS'], '1': [2, 'ALA'], '2': [10, 'POPC'], '3': [11, 'POPC']}
    fields = (['donor_index', 'hydrogen_index', 'acceptor_index', 'peptide_resindex',
               'lipid_resindex', 'distance_nm', 'angle_deg'] if kind == 'hbonds' else
              ['peptide_resindex', 'peptide_group', 'lipid_resindex', 'lipid_group', 'distance_nm'])
    return {'event_fields': fields, 'resolution': 'AA',
            'system_names': ['wt_cpx', 'plasma_membrane'],
            'replicas': {r: {'residues': identities} for r in ('R1', 'R2')}}


def event(lipid=2):
    """Return a synthetic hydrogen bond observation."""
    return [0, 1, lipid * 2, 0, lipid, .3, 180.]


class PersistenceTests(unittest.TestCase):
    def test_pooling_unions_missing_and_zeros(self):
        data = pd.DataFrame({'R1': [json.dumps([event(), event(), event(3)]), '[]', '[]'],
                             'R2': [json.dumps([event(3)]), None, None]})
        table = c.summarize(metadata(), data, list(data), 'hbonds')
        self.assertEqual(table.contact_frames.tolist(), [2, 0])
        self.assertEqual(table.n_frames.tolist(), [4, 4])
        self.assertEqual(table.frame_fraction.tolist(), [.5, 0.])

    def test_replica_local_indices_are_not_pooled_as_molecule_ids(self):
        meta = metadata()
        meta['replicas']['R2']['residues'] = {'8': [1, 'LYS'], '9': [2, 'ALA'], '10': [99, 'POPC']}
        data = pd.DataFrame({'R1': [json.dumps([event()])],
                             'R2': [json.dumps([[20, 21, 22, 8, 10, .3, 180.]])]})
        self.assertEqual(c.summarize(meta, data, list(data), 'hbonds').frame_fraction.tolist(), [1., 0.])

    def test_empty_events_produce_zero_map(self):
        table = c.summarize(metadata(), pd.DataFrame({'R1': ['[]']}), ['R1'], 'hbonds')
        self.assertEqual(table.frame_fraction.tolist(), [0., 0.])

    def test_old_ambiguous_charged_groups_are_valid_for_residue_summary(self):
        meta = metadata('charged')
        data = pd.DataFrame({'R1': [json.dumps([[0, 'amine', 2, 'phosphate', .3]]), '[]']})
        table = c.summarize(meta, data, ['R1'], 'charged')
        self.assertEqual(table.frame_fraction.tolist(), [.5, 0.])

    def test_new_charged_schema_also_uses_frame_union(self):
        meta = metadata('charged')
        meta['event_fields'][4:4] = ['peptide_atom_indices', 'lipid_atom_indices']
        data = pd.DataFrame({'R1': [json.dumps([[0, 'amine', 2, 'phosphate', [0], [4], .3],
                                               [0, 'amine', 2, 'phosphate', [0], [5], .3]])]})
        self.assertEqual(c.summarize(meta, data, ['R1'], 'charged').frame_fraction.tolist(), [1., 0.])

    def test_invalid_indices_and_replica_identity(self):
        bad = event()
        bad[4] = 0
        with self.assertRaisesRegex(ValueError, 'indices'):
            c.summarize(metadata(), pd.DataFrame({'R1': [json.dumps([bad])]}), ['R1'], 'hbonds')
        meta = metadata()
        meta['replicas']['R2']['residues'] = {'0': [1, 'ARG'], '2': [10, 'POPC']}
        with self.assertRaisesRegex(ValueError, 'differ'):
            c.summarize(meta, pd.DataFrame({'R1': ['[]'], 'R2': ['[]']}), ['R1', 'R2'], 'hbonds')

    def test_run_writes_only_one_minimal_table_per_type(self):
        data = pd.DataFrame({'R1': [json.dumps([event()]), '[]']})
        with tempfile.TemporaryDirectory() as tmp:
            system = Path(tmp) / 'wt_cpx/plasma_membrane'
            with (patch.object(c, 'discover', return_value=([system], [])),
                  patch.object(c, 'load', return_value=(metadata(), data, ['R1'], {}))):
                c.run(SimpleNamespace(analyses=['hbonds']))
            outputs = list((system / 'contacts').rglob('*.csv'))
            self.assertEqual(outputs, [system / 'contacts' / 'table_summaries' /
                                       'hbonds_persistence_residue_lipid.csv'])
            info, table = read_csv(outputs[0])
            self.assertEqual(list(table), ['peptide_resid', 'peptide_resname', 'lipid_resname',
                                          'contact_frames', 'n_frames', 'frame_fraction'])
            self.assertEqual(info['interaction'], 'hbonds')
            self.assertEqual(info['replica'], 'pooled')


if __name__ == '__main__':
    unittest.main()
