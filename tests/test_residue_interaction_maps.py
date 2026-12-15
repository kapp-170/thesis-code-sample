"""Check residue interaction frame unions and comparison filenames."""
from argparse import Namespace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis/contacts'))
import plot_residue_occupancy as plot


class ResidueInteractionTests(unittest.TestCase):
    def setUp(self):
        self.meta = dict(resolution='AA', system_names=['wt_cpx', 'plasma_membrane'],
                         event_fields=['peptide_resindex', 'lipid_resindex'],
                         replicas={r: {'residues': {'0': [1, 'ALA'], '1': [2, 'LYS'],
                                                   '2': [3, 'POPC'], '3': [4, 'POPE']}}
                                   for r in ('R1', 'R2')})
        self.data = pd.DataFrame(dict(frame=[0, 1, 2], time_ns=[0., 1., 2.],
                                     R1=[json.dumps([[1, 2], [1, 3], [1, 2]]), '[]', '[]'],
                                     R2=[json.dumps([[1, 2]]), np.nan, np.nan]))

    def test_union_and_sampling(self):
        for kind in plot.FILES:
            with patch.object(plot, 'load', return_value=(self.meta, self.data, ['R1', 'R2'], {})):
                values = plot.interaction_occupancy(Path('/tmp'), kind, self.meta, self.data,
                                                    ['R1', 'R2'], [(1, 'ALA'), (2, 'LYS')])
                np.testing.assert_allclose(values, [0., .5])
                different = self.data.copy()
                different.loc[2, 'time_ns'] = 3.
                with self.assertRaisesRegex(ValueError, 'sampling mismatch'):
                    plot.interaction_occupancy(Path('/tmp'), kind, self.meta, different,
                                              ['R1', 'R2'], [(1, 'ALA'), (2, 'LYS')])

    def test_batch_names_and_cg_exclusion(self):
        for resolution in ('AA', 'CG'):
            systems = [Path('/tmp') / p for p in ('wt_cpx', 'v4e_cpx', 'a8e_cpx')]
            meta = {**self.meta, 'resolution': resolution}
            table = pd.DataFrame([dict(region=r, peptide_resid=i, peptide_resname=n,
                                       frame_fraction=.25)
                                  for r in plot.REGIONS for i, n in [(1, 'ALA'), (2, 'LYS')]])
            with (patch.object(plot, 'discover', return_value=(systems, [Path('/tmp')])),
                  patch.object(plot, 'load', return_value=(meta, self.data, ['R1', 'R2'], {})),
                  patch.object(plot, 'labels', side_effect=lambda s, m: dict(
                      protein=s.name, membrane='plasma_membrane', resolution=resolution)),
                  patch.object(plot, 'contact_tables', return_value=(table, None)),
                  patch.object(plot, 'comparison_destination', return_value=Path('/tmp/comparisons')),
                  patch.object(plot, 'plot_figure') as draw):
                plot.run(Namespace(input_dir=None))
            calls = {c.args[1].name: c for c in draw.call_args_list}
            for stem in ('', '_cpx'):
                self.assertIn(f'contact_map_residues{stem}_pm.png', calls)
                for kind in plot.FILES:
                    name = f'contact_map_residues{stem}_{kind}_pm.png'
                    self.assertEqual(name in calls, resolution == 'AA')
                    if resolution == 'AA':
                        np.testing.assert_allclose(calls[name].args[0][0][3]['all'], [0., .5])
                        self.assertEqual(calls[name].kwargs['mode'], 'heatmap')
                        self.assertEqual(calls[name].kwargs['color'], plot.COLORS[kind])

    def test_render(self):
        with TemporaryDirectory() as tmp:
            for kind, color in [('all', None), ('hbonds', plot.COLORS['hbonds']),
                                ('charged', plot.COLORS['charged'])]:
                path = Path(tmp) / f'contact_map_residues_{kind}_pm.png'
                expected = plot.to_rgb(color or plot.REGION_COLORS['all'])
                save = plot.save_figure

                def check_and_save(fig, path):
                    image = next(ax.images[0] for ax in fig.axes if ax.images)
                    np.testing.assert_allclose(image.cmap(0.)[:3], [1., 1., 1.])
                    np.testing.assert_allclose(image.cmap(1.)[:3], expected)
                    np.testing.assert_allclose(image.get_clim(), [0., 1.])
                    self.assertIs(image.colorbar.mappable, image)
                    save(fig, path)

                with patch.object(plot, 'save_figure', side_effect=check_and_save):
                    plot.plot_figure([('WT', 'AK', [1, 2], {'all': np.array([0., .5])})],
                                     path, mode='heatmap', color=color)
                self.assertGreater(path.stat().st_size, 1000)


if __name__ == '__main__':
    unittest.main()
