"""Replica identity, independent-replica statistics, and saved-CSV integration."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import MDAnalysis as mda
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/analysis/conformation/clusters'))
import cluster_contacts_helpers
from filter_clusters import replica_frame_ranges, frame_replicas
from analysis.conformation.clusters import calc_plot_lipid_enrichment as cluster
from analysis.conformation.clusters import calc_cluster_contacts as calculator
from analysis.contacts import calc_plot_lipid_enrichment as ordinary
from analysis_helpers import read_csv, write_csv


class ReplicaEnrichmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.args = SimpleNamespace(replica_frame_counts=[4, 2, 3], replica_trajectories=None)
        self.ranges = replica_frame_ranges(self.args, self.root, 9)

    def test_boundaries_gaps_and_invalid_counts(self):
        np.testing.assert_array_equal(frame_replicas([0, 3, 4, 5, 6, 8], self.ranges),
                                      ['R1', 'R1', 'R2', 'R2', 'R3', 'R3'])
        for frames in [[-1], [9], [.5]]:
            with self.assertRaises(ValueError):
                frame_replicas(frames, self.ranges)
        with self.assertRaisesRegex(ValueError, 'sum'):
            replica_frame_ranges(self.args, self.root, 8)
        self.args.replica_frame_counts = [4, 0, 3]
        with self.assertRaisesRegex(ValueError, 'positive'):
            replica_frame_ranges(self.args, self.root)

    def test_temporal_fluctuations_do_not_enter_replica_sd(self):
        data = pd.DataFrame({'time_ns': [0., 1., 2.],
                             'R1': ['{"POPC":1,"DOPS":0}', '{"POPC":0,"DOPS":1}', None],
                             'R2': ['{"POPC":1,"DOPS":1}'] * 3})
        rows, _ = ordinary.enrichment(data, ['R1', 'R2'], {'POPC': .5, 'DOPS': .5})
        mean = [r for r in rows if r['replica'] == 'mean']
        np.testing.assert_allclose([r['enrichment'] for r in mean], [1., 1.])
        np.testing.assert_allclose([r['enrichment_stdev'] for r in mean], [0., 0.])

    def test_xtc_counts_read_only_without_sidecars(self):
        u = mda.Universe.empty(1, trajectory=True)
        paths = []
        for i, count in enumerate([4, 2, 3], 1):
            path = self.root / f'R{i}.xtc'
            with mda.Writer(str(path), n_atoms=1) as writer:
                for frame in range(count):
                    u.trajectory.ts.time = frame
                    writer.write(u.atoms)
            paths.append(path)
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        args = SimpleNamespace(replica_frame_counts=None, replica_trajectories=paths,
                               replica_start=0.)
        ranges = replica_frame_ranges(args, self.root, 9)
        self.assertEqual([r['stop_frame'] for r in ranges], [4, 6, 9])
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_replica_start_filters_timestamps_in_ns_inclusively(self):
        u = mda.Universe.empty(1, trajectory=True)
        path = self.root / 'source.xtc'
        with mda.Writer(str(path), n_atoms=1) as writer:
            for time_ps in [0., 99900., 100000., 100100., 200000.]:
                u.trajectory.ts.time = time_ps
                writer.write(u.atoms)
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        args = SimpleNamespace(replica_frame_counts=None, replica_trajectories=[path])
        ranges = replica_frame_ranges(args, self.root, 3)
        self.assertEqual(ranges[0]['stop_frame'], 3)
        self.assertEqual(ranges[0]['source_start_ns'], 100.)
        for start, count in [(0., 5), (100.1, 2), (200., 1)]:
            args.replica_start = start
            self.assertEqual(replica_frame_ranges(args, self.root, count)[0]['stop_frame'], count)
        args.replica_start = 201.
        with self.assertRaisesRegex(ValueError, 'No frames'):
            replica_frame_ranges(args, self.root)
        for start in [-1., float('nan'), float('inf')]:
            args.replica_start = start
            with self.assertRaisesRegex(ValueError, 'finite and nonnegative'):
                replica_frame_ranges(args, self.root)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_replica_start_cli_and_explicit_counts(self):
        argv = ['--input-dir', str(self.root), '--n', '2', '--straight', '1', '--bent', '2']
        self.assertEqual(calculator.parser().parse_args(argv).replica_start, 100.)
        self.assertEqual(cluster.parser().parse_args(['--input-dir', str(self.root)]).replica_start, 100.)
        args = calculator.parser().parse_args(argv + ['--replica-start', '200',
                                                     '--replica-frame-counts', '4', '2', '3'])
        self.assertEqual(replica_frame_ranges(args, self.root, 9), self.ranges)

    def test_cluster_identity_not_inferred_from_times(self):
        cells = [json.dumps(v) for v in [{'POPC': 1, 'DOPS': 0}, {'POPC': 1, 'DOPS': 0},
                                         {'POPC': 0, 'DOPS': 1}, {'POPC': 0, 'DOPS': 0}]]
        data = pd.DataFrame({'frame': [0, 3, 5, 8], 'time_ns': [2., 5., 8., 10.], 'cluster': cells})
        split, streams, _ = cluster.replica_streams(data, {}, self.ranges)
        rows, _ = ordinary.enrichment(split, streams, {'POPC': .5, 'DOPS': .5})
        mean = next(r for r in rows if r['replica'] == 'mean' and r['lipid'] == 'POPC')
        self.assertEqual(mean['enrichment'], 1.)
        self.assertAlmostEqual(mean['enrichment_stdev'], np.sqrt(2))
        self.assertEqual(mean['n_replicas'], 2)
        self.assertEqual(mean['n_empty_frames'], 1)
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            cluster.replica_streams(data, {})
        data['replica'] = ['R1'] * len(data)
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            cluster.replica_streams(data, {}, self.ranges)

    def test_calculator_saves_mapping_and_rejects_wrong_total(self):
        system = self.root / 'wt_cpx/synaptic_vesicle'
        system.mkdir(parents=True)
        args = calculator.parser().parse_args([
            '--input-dir', str(system), '--n-clusters', '2', '--straight', '1', '--bent', '2',
            '--analyses', 'neighborhood', '--replica-frame-counts', '4', '2', '3'])
        u = mda.Universe.empty(1)
        u.load_new(np.zeros((9, 1, 3), dtype=np.float32))
        records = {name: {'neighborhood': [(frame, 0., '{"POPC":1}') for frame in frames]}
                   for name, frames in [('straight', [0, 4]), ('bent', [3, 8])]}
        states = {name: {'segments': []} for name in records}
        with patch.object(calculator, 'require_files'), \
             patch.object(calculator, 'filter_clusters', return_value=([0, 4], [3, 8])), \
             patch.object(calculator.mda, 'Universe', return_value=u), \
             patch.object(calculator, 'calculate', return_value=(records, states, {})), \
             redirect_stdout(io.StringIO()):
            calculator.run(args)
            args.replica_frame_counts = [4, 2, 2]
            with self.assertRaisesRegex(ValueError, 'sum'):
                calculator.run(args)
        meta, data = read_csv(system / 'conformation/cluster/bent/contacts/lipid_neighborhood.csv')
        self.assertEqual(meta['replica_frame_ranges'], self.ranges)
        self.assertEqual(data.replica.tolist(), ['R1', 'R3'])

    def test_csv_workflow_plots_replica_means_and_persists_mapping(self):
        system = self.root / 'wt_cpx/synaptic_vesicle'
        reference = ordinary.reference_composition(system.name)
        first = dict.fromkeys(reference, 0); first['POPC'] = 1
        second = dict.fromkeys(reference, 0); second['DOPS'] = 1
        meta = {'system_names': ['wt_cpx', system.name], 'resolution': 'AA', 'radius_nm': 1.2}
        table = pd.DataFrame({'frame': [0, 3, 4, 8], 'time_ns': [0., 3., 0., 2.],
                              'cluster': list(map(json.dumps, [first, first, second, second]))})
        for name in ['straight', 'bent']:
            path = system / 'conformation/cluster' / name / 'contacts/lipid_neighborhood.csv'
            with redirect_stdout(io.StringIO()):
                write_csv(path, {**meta, 'conformation': name, 'replica_frame_ranges': self.ranges}, table)
        args = cluster.parser().parse_args(['--input-dir', str(system)])
        with patch.object(cluster, 'save_figure') as save, redirect_stdout(io.StringIO()):
            cluster.run(args)
        self.assertEqual(save.call_count, 2)
        for call in save.call_args_list:
            call.args[0].canvas.draw()
        out = system / 'conformation/cluster/comparisons/contacts/table_summaries/lipid_enrichment.csv'
        metadata, summary = read_csv(out)
        mean = summary.query("replica == 'mean' and lipid == 'POPC'")
        np.testing.assert_allclose(mean.enrichment, (1 / reference['POPC']) / 3)
        np.testing.assert_allclose(mean.enrichment_stdev, np.std([1 / reference['POPC'], 0, 0], ddof=1))
        self.assertTrue(metadata['replica_frame_ranges'])


if __name__ == '__main__':
    unittest.main()
