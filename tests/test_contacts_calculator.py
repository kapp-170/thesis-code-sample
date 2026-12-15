"""Numerical and file-level checks for the combined contact calculator."""
import csv
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import MDAnalysis as mda
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis/conformation/clusters'))
from analysis.contacts import calc_contacts as c
from analysis_helpers import read_csv


def universe(distances, offset=0):
    """Build peptide/lipid atoms with known periodic distances and absolute times."""
    u = mda.Universe.empty(2, n_residues=2, atom_resindex=[0, 1])
    u.add_TopologyAttr('names', ['CA', 'P'])
    u.add_TopologyAttr('resnames', ['ALA', 'POPC'])
    u.add_TopologyAttr('resids', [1, 2])
    xyz = np.zeros((len(distances), 2, 3), dtype=np.float32)
    xyz[:, 1, 0] = distances
    u.load_new(xyz, dt=1000, time_offset=offset * 1000,
               dimensions=np.tile([100, 100, 100, 90, 90, 90], (len(distances), 1)))
    return u


def arguments(*extra):
    """Return representative AA options, allowing command-line overrides."""
    return c.parser().parse_args(['--input-dir', '.', '--resolution', 'AA',
                                  '--lower-cutoff', '.4', '--upper-cutoff', '.6',
                                  '--equilibration-time', '0', '--analyses', 'attachment', 'contacts', *extra])


def calculate(u, args):
    """Capture the streamed replica output for assertions."""
    streams = {name: io.StringIO() for name in args.analyses}
    metadata = c.calculate_replica(u, args, {n: csv.writer(s) for n, s in streams.items()})
    data = {n: list(csv.reader(io.StringIO(s.getvalue()))) for n, s in streams.items()}
    return data, metadata


class ContactCalculatorTests(unittest.TestCase):
    def leaflet_universe(self):
        """Build two planar leaflets connected across x boundaries, with explicit lipid hydrogens."""
        u = mda.Universe.empty(24, n_residues=8, atom_resindex=np.repeat(np.arange(8), 3))
        u.add_TopologyAttr('names', ['P', 'C22', 'H22'] * 8)
        u.add_TopologyAttr('resnames', ['POPC'] * 8)
        u.add_TopologyAttr('resids', np.arange(1, 9))
        u.add_TopologyAttr('masses', [31., 12., 1.] * 8)
        markers = np.array([[x, y, z] for z in (40, 70) for x in (1, 99) for y in (20, 30)])
        xyz = np.repeat(markers, 3, axis=0).astype(np.float32)
        xyz[1::3, 2] -= 1
        xyz[2::3, 2] -= 2
        frames = np.stack([xyz, xyz + [0, 0, 2]]).astype(np.float32)
        u.load_new(frames, dimensions=np.tile([100, 100, 150, 90, 90, 90], (2, 1)))
        return u

    def switching_universe(self):
        u = mda.Universe.empty(9, n_residues=9, atom_resindex=np.arange(9))
        u.add_TopologyAttr('names', ['CA'] + ['P'] * 8)
        u.add_TopologyAttr('resnames', ['ALA'] + ['POPC'] * 4 + ['DOPS'] * 4)
        u.add_TopologyAttr('resids', np.arange(1, 10))
        u.add_TopologyAttr('masses', [12.] + [31.] * 8)
        lipids = [[x, y, z] for z in (20, 60) for x in (1, 5) for y in (1, 5)]
        xyz = np.array([[[1, 1, z], *lipids] for z in (22, 62, 62, 62)], dtype=np.float32)
        u.load_new(xyz, dt=1000, dimensions=np.tile([100, 100, 100, 90, 90, 90], (4, 1)))
        return u

    def test_closest_leaflet_raw_z_distance_and_printed_composition(self):
        from analysis.conformation.clusters import calc_cluster_contacts as cluster
        for module in (c, cluster):
            u = self.switching_universe()
            # Raw z=98 selects z=60, even though the periodic image of z=20 is closer.
            u.atoms[0].position = [1, 1, 98]
            output = io.StringIO()
            with redirect_stdout(output):
                selected = module.closest_leaflet(u.atoms[:1], u.atoms[1:])
            self.assertEqual(set(selected.resindices), {5, 6, 7, 8})
            self.assertEqual(output.getvalue().splitlines(), [
                'Number of lipids in the selected leaflet: 4', 'DOPS: 4', 'POPC: 0'])
            u.atoms[0].position = [1, 1, 41]
            u.atoms[5:].positions += [40, 40, 0]
            with redirect_stdout(io.StringIO()):
                selected = module.closest_leaflet(u.atoms[:1], u.atoms[1:])
            self.assertEqual(set(selected.resindices), {5, 6, 7, 8})

    def test_selection_uses_mass_weighted_backbone_com(self):
        from analysis.conformation.clusters import calc_cluster_contacts as cluster
        for module in (c, cluster):
            u = self.switching_universe()
            backbone = mda.Universe.empty(2, n_residues=1, atom_resindex=[0, 0])
            backbone.add_TopologyAttr('masses', [1., 9.])
            backbone.load_new(np.array([[[1, 1, 20], [1, 1, 58]]], dtype=np.float32))
            # Closest individual atom is on POPC; COM z=54.2 selects DOPS instead.
            with redirect_stdout(io.StringIO()):
                selected = module.closest_leaflet(backbone.atoms, u.atoms[1:])
            self.assertEqual(set(selected.resindices), {5, 6, 7, 8})

    def test_neighborhood_reselects_after_empty_counts_not_frame_gaps(self):
        for step, expected, calls in [(1, [4, 0, 4, 4], 2), (2, [4, 0], 1)]:
            u = self.switching_universe()
            args = arguments('--analyses', 'neighborhood', '--step', str(step))
            with patch.object(c, 'closest_leaflet', wraps=c.closest_leaflet) as select, \
                 redirect_stdout(io.StringIO()):
                data, _ = calculate(u, args)
            self.assertEqual(select.call_count, calls)
            self.assertEqual([sum(json.loads(row[2]).values()) for row in data['neighborhood']], expected)

    def test_cluster_reselects_after_empty_counts(self):
        from analysis.conformation.clusters import calc_cluster_contacts as cluster
        u = self.switching_universe()
        with tempfile.TemporaryDirectory() as tmp:
            args = cluster.parser().parse_args(['--input-dir', tmp, '--n', '2',
                                               '--straight', '1', '--bent', '2', '--analyses', 'neighborhood'])
            with patch.object(cluster, 'closest_leaflet', wraps=cluster.closest_leaflet) as select, \
                 redirect_stdout(io.StringIO()):
                records, _, _ = cluster.calculate(u, args, {'straight': [0, 1, 3]})
            self.assertEqual(select.call_count, 2)
            cells = [row[2] for row in records['straight']['neighborhood']]
            self.assertEqual([sum(json.loads(cell).values()) for cell in cells], [4, 0, 4])
            with patch.object(cluster, 'closest_leaflet', wraps=cluster.closest_leaflet) as select, \
                 redirect_stdout(io.StringIO()):
                records, _, _ = cluster.calculate(u, args, {'straight': [0, 3]})
            self.assertEqual(select.call_count, 1)
            cells = [row[2] for row in records['straight']['neighborhood']]
            self.assertEqual([sum(json.loads(cell).values()) for cell in cells], [4, 0])

    def test_leaflet_returns_live_complete_heavy_atom_group(self):
        u = self.leaflet_universe()
        upper = c.closest_leaflet(u.atoms[12:13], u.select_atoms('not name H*'))
        self.assertIsInstance(upper, mda.core.groups.AtomGroup)
        self.assertEqual(set(upper.resindices), {4, 5, 6, 7})
        self.assertEqual(len(upper), 8)
        self.assertEqual(set(upper.names), {'P', 'C22'})
        before = upper.positions.copy()
        u.trajectory[1]
        np.testing.assert_allclose(upper.positions, before + [0, 0, 2])

    def test_leaflet_rejects_missing_duplicate_and_single_surface(self):
        u = self.leaflet_universe()
        for atoms in [u.atoms[:0], u.select_atoms('not name P')]:
            with self.assertRaisesRegex(ValueError, 'exactly one'):
                c.closest_leaflet(u.atoms[12:13], atoms)
        u.atoms[1].name = 'P'
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            c.closest_leaflet(u.atoms[12:13], u.atoms)
        u.atoms[1].name = 'C22'
        with self.assertRaisesRegex(ValueError, 'two substantial'):
            c.closest_leaflet(u.atoms[12:13], u.atoms[:12])

    def test_leaflet_rejects_tilted_plane(self):
        u = self.leaflet_universe()
        markers = u.select_atoms('name P')[:4]
        markers.positions = [[10, 10, 40], [20, 10, 50], [10, 20, 40], [20, 20, 50]]
        with self.assertRaisesRegex(ValueError, 'not aligned'):
            c.check_membrane_xy([markers])

    def test_leaflet_marker_O3_is_specific_to_cholesterol(self):
        u = self.leaflet_universe()
        u.residues[4].resname = 'SAPI'
        u.atoms[13].name = 'O3'
        u.residues[5].resname = 'CHL1'
        u.atoms[15].name = 'O3'
        upper = c.closest_leaflet(u.atoms[12:13], u.select_atoms('not name H*'))
        self.assertEqual(set(upper.resindices), {4, 5, 6, 7})

    def test_periodic_hysteresis_and_lower_only_contacts(self):
        data, metadata = calculate(universe([5, 7, 5, 3, 5, 97]), arguments())
        self.assertEqual([int(r[2]) for r in data['attachment']], [1, 0, 0, 1, 1, 1])
        self.assertEqual([bool(json.loads(r[2])) for r in data['contacts']],
                         [False, False, False, True, False, True])
        self.assertAlmostEqual(json.loads(data['contacts'][-1][2])[0][-1], .3, places=5)
        self.assertEqual(metadata['n_frames'], 6)

    def test_missing_upper_cutoff_uses_lower_for_both_transitions(self):
        args = c.parser().parse_args(['--input-dir', '.', '--resolution', 'AA',
                                     '--lower-cutoff', '.5', '--equilibration-time', '0',
                                     '--analyses', 'attachment'])
        output = io.StringIO()
        with redirect_stdout(output):
            c.validate_args(args)
        self.assertEqual(output.getvalue().strip(), 'No upper cutoff was provided. Lower cutoff will be applied for both attachment and detachment')
        self.assertEqual(args.upper_cutoff, .5)
        data, _ = calculate(universe([6, 4, 6, 4, 96]), args)
        self.assertEqual([int(r[2]) for r in data['attachment']], [0, 1, 0, 1, 1])
        meta = c.output_metadata(args, Path('wt_cpx/plasma_membrane'), {}, 'attachment')
        self.assertEqual(meta['dissociation_cutoff_nm'], .5)

    def test_upper_cutoff_validation(self):
        c.validate_args(arguments('--upper-cutoff', '.4'))
        for value in ('.3', 'nan', 'inf'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'upper-cutoff'):
                c.validate_args(arguments('--upper-cutoff', value))

    def test_hidden_frames_update_state_and_absolute_cutoff(self):
        data, meta = calculate(universe([7, 3, 5, 7, 5]),
                               arguments('--equilibration-time', '2', '--step', '2'))
        self.assertEqual([r[0] for r in data['attachment']], ['2', '4'])
        self.assertEqual([r[2] for r in data['attachment']], ['1', '0'])
        data, meta = calculate(universe([3, 3], offset=10), arguments('--equilibration-time', '10'))
        self.assertEqual(meta['analysed_start_ns'], 10)
        self.assertEqual(meta['n_frames'], 2)

    def test_unequal_lengths_empty_and_distinct_times(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = {'R1': [[0, 0, '[]'], [1, 1, '[]']], 'R2': [[0, 0, '[]'], [1, 1.5, '[]']], 'R3': []}
            paths = {}
            for name, data in rows.items():
                paths[name] = root / name
                with paths[name].open('w') as handle:
                    csv.writer(handle).writerows(data)
            c.merge_spools(paths, root / 'out.csv', {})
            _, data = read_csv(root / 'out.csv')
            self.assertEqual(data.shape, (3, 5))
            self.assertEqual(data.R1.iloc[1], '[]')
            self.assertTrue(pd.isna(data.R2.iloc[1]))
            self.assertTrue(pd.isna(data.R1.iloc[2]))
            self.assertTrue(data.R3.isna().all())

    def test_duplicate_atom_pairs_keep_one_residue_lipid_region(self):
        u = universe([3])
        records = c.residue_contacts(u.atoms[:1], u.atoms[1:], np.array(['headgroup']),
                                    np.array([[0, 0], [0, 0]]), np.array([3., 2.]), 4.)
        self.assertEqual(records, [[0, 1, 'headgroup', .2]])

    def test_neighborhood_3d_periodicity_and_unique_species_counts(self):
        u = mda.Universe.empty(7, n_residues=4, atom_resindex=[0, 1, 1, 2, 2, 3, 3])
        u.add_TopologyAttr('names', ['CA', 'P', 'C22', 'P', 'C22', 'P', 'C22'])
        u.add_TopologyAttr('resnames', ['ALA', 'POPC', 'POPE', 'POPC'])
        u.add_TopologyAttr('resids', [1, 2, 3, 4])
        u.load_new(np.array([[[1, 1, 0], [99, 99, 60], [98, 99, 60],
                             [50, 50, 60], [50, 50, 60], [1, 1, 40], [1, 1, 40]]], dtype=np.float32))
        box = np.array([100, 100, 150, 90, 90, 90])
        upper = u.atoms[1:5]
        self.assertEqual(set(upper.resindices), {1, 2})
        counts = c.neighborhood_counts(u.atoms[:1], upper, .5, box)
        self.assertEqual(counts, {'POPC': 0, 'POPE': 0})
        u.atoms[0].position = [1, 1, 60]
        counts = c.neighborhood_counts(u.atoms[:1], upper, .5, box)
        self.assertEqual(counts, {'POPC': 1, 'POPE': 0})

    def test_hbond_explicit_H_angle_direction_and_pbc(self):
        u = mda.Universe.empty(4, n_residues=2, atom_resindex=[0, 0, 1, 1])
        u.add_TopologyAttr('names', ['NZ', 'HZ1', 'O13', 'P'])
        u.add_TopologyAttr('resnames', ['LYS', 'POPC'])
        u.add_TopologyAttr('resids', [1, 2])
        xyz = np.array([[[99, 0, 0], [0, 0, 0], [2, 0, 0], [3, 0, 0]],
                        [[99, 0, 0], [99, 1, 0], [2, 0, 0], [3, 0, 0]]], dtype=np.float32)
        u.load_new(xyz, dt=1000, dimensions=np.tile([100, 100, 100, 90, 90, 90], (2, 1)))
        args = arguments('--analyses', 'hbonds')
        definitions = {'LYS': {'donors': ['NZ'], 'acceptors': []},
                       'POPC': {'donors': [], 'acceptors': ['O13']}}
        with patch.object(c, 'SIDECHAIN_HBOND_ATOMS', definitions), patch.object(c, 'LIPID_HBOND_ATOMS', definitions), patch.object(c, 'BACKBONE_HBOND_ATOMS', {'donors': [], 'acceptors': []}):
            c.validate_args(args)
            data, _ = calculate(u, args)
        event = json.loads(data['hbonds'][0][2])[0]
        self.assertEqual(event[:5], [0, 1, 2, 0, 1])
        self.assertAlmostEqual(event[5], .3, places=5)
        self.assertAlmostEqual(event[6], 180, places=5)
        self.assertEqual(json.loads(data['hbonds'][1][2]), [])

    def test_placeholder_and_invalid_inputs(self):
        with patch.object(c, 'CHARGED_GROUPS', {'peptide': [], 'lipid': []}), self.assertRaisesRegex(ValueError, 'placeholders'):
            c.validate_args(arguments('--analyses', 'charged', '--charged-cutoff', '.4'))
        with self.assertRaisesRegex(ValueError, 'AA-only'):
            c.validate_args(arguments('--resolution', 'CG', '--analyses', 'neighborhood'))
        with self.assertRaisesRegex(ValueError, 'rectangular'):
            c.validate_box([100, 100, 100, 90, 90, 80])
        with patch.object(c, 'SIDECHAIN_HBOND_ATOMS', {}), self.assertRaisesRegex(ValueError, 'placeholders'):
            c.validate_args(arguments('--analyses', 'hbonds'))

    def test_hbond_dictionary_requires_residues_and_existing_atoms(self):
        u = universe([3])
        definitions = {'ALA': {'donors': [], 'acceptors': []}}
        with patch.object(c, 'LIPID_HBOND_ATOMS', definitions):
            with self.assertRaisesRegex(ValueError, 'definition for POPC'):
                c.hbond_atoms(u.atoms, 'donors')
            definitions['POPC'] = {'donors': [], 'acceptors': ['MISSING']}
            with self.assertRaisesRegex(ValueError, 'Missing acceptors atoms'):
                c.hbond_atoms(u.atoms, 'acceptors')

    def test_charge_sign_dictionary_is_used(self):
        u = universe([97])
        u.atoms[0].name = 'N'
        definitions = {'peptide': [{'resname': 'ALA', 'name': 'test_positive',
                                    'atoms': ['N'], 'charge_sign': 1}],
                       'lipid': [{'resname': 'POPC', 'name': 'test_negative',
                                  'atoms': ['P'], 'charge_sign': -1}]}
        with patch.object(c, 'CHARGED_GROUPS', definitions):
            groups = c.prepare_charged(u.atoms[:1], u.atoms[1:])
            self.assertEqual(groups[0][-1][1:3], ('n_terminus', 1))
            self.assertEqual(groups[0][-1][3].indices.tolist(), [0])
            self.assertAlmostEqual(c.charged_contacts(groups, .4, u.dimensions)[0][-1], .3, places=5)
            definitions['lipid'][0]['charge_sign'] = 0
            with self.assertRaisesRegex(ValueError, 'charge_sign'):
                c.prepare_charged(u.atoms[:1], u.atoms[1:])

    def test_n_terminus_is_residue_one_not_first_atom(self):
        u = mda.Universe.empty(3, n_residues=3, atom_resindex=[0, 1, 2])
        u.add_TopologyAttr('names', ['N', 'N', 'P'])
        u.add_TopologyAttr('resnames', ['ALA', 'GLY', 'POPC'])
        u.add_TopologyAttr('resids', [2, 1, 3])
        with patch.object(c, 'CHARGED_GROUPS', {'peptide': [], 'lipid': []}):
            groups = c.prepare_charged(u.atoms[:2], u.atoms[2:])
            self.assertEqual(groups[0][0][3].indices.tolist(), [1])
            with self.assertRaisesRegex(ValueError, 'residue 1'):
                c.prepare_charged(u.atoms[:1], u.atoms[2:])

    def test_hsd_and_protonated_terminal_backbone(self):
        u = mda.Universe.empty(7, n_residues=1, atom_resindex=[0]*7)
        u.add_TopologyAttr('names', ['N', 'ND1', 'NE2', 'HD1', 'OT1', 'OT2', 'HT2B'])
        u.add_TopologyAttr('resnames', ['HSD'])
        u.add_TopologyAttr('resids', [15])
        self.assertEqual(set(c.hbond_atoms(u.atoms, 'donors', peptide=True).names), {'N', 'ND1'})
        self.assertEqual(set(c.hbond_atoms(u.atoms, 'acceptors', peptide=True).names), {'NE2', 'OT1'})

    def test_charged_group_kernel_uses_signs_and_minimum_image(self):
        u = universe([97])
        groups = [[(0, 'positive', 1, u.atoms[:1])], [(1, 'negative', -1, u.atoms[1:])]]
        result = c.charged_contacts(groups, .4, u.dimensions)
        self.assertAlmostEqual(result[0][-1], .3, places=5)
        self.assertEqual(result[0][4:6], [[0], [1]])
        groups[1][0] = (1, 'positive', 1, u.atoms[1:])
        self.assertEqual(c.charged_contacts(groups, .4, u.dimensions), [])

    def test_single_and_batch_gro_xtc_outputs_and_preservation_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            system = parent / 'wt_cpx' / 'plasma_membrane'
            for name, distances in [('R1', [3, 5, 7]), ('R2', [97])]:
                replica = system / name
                replica.mkdir(parents=True)
                u = universe(distances)
                u.atoms.write(replica / 'no_pbc_solv.gro')
                with mda.Writer(str(replica / 'no_pbc_solv.xtc'), n_atoms=2) as writer:
                    for _ in u.trajectory:
                        writer.write(u.atoms)
            args = arguments('--input-dir', str(system))
            with patch.object(c, 'ANALYSIS_ROOT', parent):
                c.run(args)
            _, single = read_csv(system / 'contacts/membrane_contact.csv')
            self.assertEqual(single.R1.tolist(), [1, 1, 0])
            self.assertTrue(single.R2.iloc[1:].isna().all())
            args.input_dir, args.parent_dir = None, parent
            with patch.object(c, 'ANALYSIS_ROOT', parent), patch('analysis_helpers.PROTEINS', ('wt_cpx',)), patch('analysis_helpers.MEMBRANES', ('plasma_membrane',)):
                c.run(args)
            _, batch = read_csv(system / 'contacts/membrane_contact.csv')
            pd.testing.assert_frame_equal(single, batch)
            saved = (system / 'contacts/membrane_contact.csv').read_bytes()
            args.input_dir, args.parent_dir = system, None
            with patch.object(c, 'ANALYSIS_ROOT', parent), patch.object(c, 'calculate_replica', side_effect=ValueError('synthetic failure')):
                with self.assertRaisesRegex(ValueError, 'synthetic'):
                    c.run(args)
            self.assertEqual((system / 'contacts/membrane_contact.csv').read_bytes(), saved)

    def test_empty_outputs_remain_parseable(self):
        data, meta = calculate(universe([3]), arguments('--equilibration-time', '100'))
        self.assertEqual(meta['n_frames'], 0)
        self.assertEqual(data['contacts'], [])


if __name__ == '__main__':
    unittest.main()
