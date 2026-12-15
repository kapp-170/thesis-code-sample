"""Visualize pooled residue–lipid contacts by lipid region and chemical interaction class.
Write contact-map PNGs and a residue_lipid_occupancy.csv summary."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np

from contact_summary_helpers import parser, discover, load, finish
from contact_occupancy import contact_tables, AMINO_ACIDS, MEMBRANE_SUFFIXES
from analysis_helpers import read_csv, write_csv, save_figure, ordered_lipids

COLORS = {'other': '#333333', 'hbonds': '#2166ac', 'charged': '#c62828', 'both': '#ef8615'}
MAP_REGIONS = ('all', 'headgroup', 'acyl_chain')
REGION_COLORS = {'headgroup': '#029386', 'all': '#C20078', 'acyl_chain': '#333333'}


# Geometry and calculations
def interaction_flags(system, meta, source, table):
    """Load both AA persistence tables, rejecting mismatched identity or sampling."""

    keys = ['peptide_resid', 'peptide_resname', 'lipid_resname']
    expected = set(map(tuple, table[keys].drop_duplicates().to_numpy()))
    flags = {key: [False, False] for key in expected}

    if meta['resolution'] == 'CG':
        return flags

    # from the Dataframe with unspecified contacts, select only the rows which count the contacts with whole lipids (region == 'all')
    is_all = table["region"] == "all"
    all_rows = table.loc[is_all]
    indexed_rows = all_rows.set_index(keys, verify_integrity=True)  # rows are now identifiable by peptide_resid, peptide_resname, lipid_resname
    all_contacts = indexed_rows["contact_frames"]   # select only the contact frames column, can be indexed by keys

    for column, kind in enumerate(('hbonds', 'charged')):
        path = system / 'contacts' / 'table_summaries' / f'{kind}_persistence_residue_lipid.csv'

        if not path.is_file():
            raise ValueError(f'Missing {path}; run calc_interaction_persistence.py first')

        info, persistence = read_csv(path)
        saved = info.get('source_metadata', {})

        if saved.get('system_names') != meta['system_names'] or saved.get('resolution') != 'AA':
            raise ValueError(f'Persistence identity mismatch: {path}')
        for field in ('step', 'equilibration_time_ns'):
            if saved.get(field) != meta.get(field):
                raise ValueError(f'Persistence sampling mismatch ({field}): {path}')

        saved_source = info.get('source', {})

        if saved_source.get('replicas') != source['replicas']:
            raise ValueError(f'Persistence replica sampling mismatch: {path}')

        if persistence.duplicated(keys).any() or set(map(tuple, persistence[keys].to_numpy())) != expected:
            raise ValueError(f'Persistence residue/lipid coverage mismatch: {path}')
        if (not np.isfinite(persistence.frame_fraction).all()
                or not persistence.frame_fraction.between(0, 1).all()
                or not (persistence.n_frames == table.n_frames.iloc[0]).all()):
            raise ValueError(f'Invalid persistence fractions or denominators: {path}')

        for row in persistence.itertuples(index=False):
            key = (row.peptide_resid, row.peptide_resname, row.lipid_resname)
            total = all_contacts.at[key]
            flags[key][column] = bool(total > 0 and (row.contact_frames / total) > 0.50)

    return flags


# Plotting and figure formatting
def rgba_matrix(table, flags, region='all'):
    """Return region and interaction RGBA maps plus residue and lipid labels."""
    residues = sorted(set(zip(table.peptide_resid, table.peptide_resname)))
    lipids = ordered_lipids(table.lipid_resname.unique())

    indexed = table.set_index(['peptide_resid', 'peptide_resname', 'lipid_resname', 'region'])
    region_rgba = np.zeros((3 * len(lipids), len(residues), 4))
    interaction_rgba = np.zeros((len(lipids), len(residues), 4))

    for j, lipid in enumerate(lipids):

        for i, (resid, resname) in enumerate(residues):

            hb, charged = flags[resid, resname, lipid]

            category = 'both' if hb and charged \
                else 'hbonds' if hb \
                else 'charged' if charged \
                else 'other'

            for k, map_region in enumerate(MAP_REGIONS):
                region_rgba[j * 3 + k, i, :3] = to_rgb(REGION_COLORS[map_region])
                region_rgba[j * 3 + k, i, 3] = indexed.loc[(resid, resname, lipid, map_region), 'frame_fraction']

            interaction_rgba[j, i, :3] = to_rgb(COLORS[category])
            interaction_rgba[j, i, 3] = indexed.loc[(resid, resname, lipid, region), 'frame_fraction']

    return region_rgba, interaction_rgba, residues, lipids


def plot_map(table, flags, path, resolution, mode, region='all'):
    """Save either a region-color map or an interaction map for one region."""
    region_rgba, interaction_rgba, residues, lipids = rgba_matrix(table, flags, region)
    is_regions = mode == 'regions'
    rgba = region_rgba if is_regions else interaction_rgba
    n_rows = rgba.shape[0]

    # Match figure height to row count and reserve balanced margins for each map.
    height = (n_rows * .3) + 1 if is_regions else n_rows * .3 + 1.75
    width = (len(residues) * .3 + 1) if is_regions else len(residues) * .3
    fig, ax = plt.subplots(figsize=(width, height))
    if is_regions:
        fig.subplots_adjust(left=.125, right=.97, top=.95, bottom=.2)
    elif resolution=='AA':
        fig.subplots_adjust(left=.1, right=.97, top=.95, bottom=.5)

    # Equal data aspect keeps every residue/lipid bin square.
    ax.imshow(rgba, aspect='equal', interpolation='nearest')
    ax.set_xticks(range(len(residues)), [f'{r}\n{AMINO_ACIDS[n]}' for r, n in residues], fontsize=8)
    ax.set_xlabel('Residue')
    ax.tick_params(axis='both', length=0, pad=5)
    ax.tick_params(axis='y', pad=9)

    # Frame the heatmap grid in dark grey.
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('#555555')
        spine.set_linewidth(1.0)
        spine.set_zorder(3)

    if is_regions:

        # Repeat each lipid across headgroup, chain and all-region rows.
        ax.set_yticks(range(3 * len(lipids)), ['ALL', 'Head', 'Tail'] * len(lipids), fontsize=9)
        transform = ax.get_yaxis_transform()

        for j, lipid in enumerate(lipids):
            low, high = j * 3 - .42, j * 3 + 2.42
            ax.plot([-.065, -.085, -.085, -.065], [low, low, high, high],
                    transform=transform, color='#555555', lw=1., clip_on=False)
            ax.text(-.105, j * 3 + 1, lipid, transform=transform,
                    ha='right', va='center', fontsize=10)

            if j:
                ax.axhline(j * 3 - .5, color='#555555', lw=.7)

    elif resolution=='AA':

        # Each row is one lipid's selected-region contact occupancy.
        ax.set_yticks(range(len(lipids)), lipids, fontsize=9)

    ax.set_xticks(np.arange(-.5, len(residues), 1), minor=True)
    ax.set_yticks(np.arange(-.5, n_rows, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=.6)
    ax.tick_params(which='minor', length=0)

    if not is_regions and resolution == 'AA':

        # All region choices retain the existing interaction classification.
        handles = [Patch(color=COLORS[k], label=v) for k, v in [
            ('hbonds', 'H-bond'), ('charged', 'Coulomb'),
            ('both', 'Both'), ('other', 'Neither')]]

        legend_anchor = (.54, .2)
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=legend_anchor,
                   ncol=len(handles), frameon=False, fontsize=9)

    # Alpha indicates pooled occupancy; move the regions bar up after removing its legend.
    colorbar_bounds = [.3, .07, .5, .011] if is_regions else  [.27, .15, .53, .022]
    bar = fig.add_axes(colorbar_bounds)
    gradient = np.zeros((1, 256, 4))
    gradient[:, :, :3] = to_rgb(COLORS['other'])
    gradient[:, :, 3] = np.linspace(0, 1, 256)
    bar.imshow(gradient, aspect='auto', extent=[0, 1, 0, 1])
    bar.set_yticks([])
    bar.set_xticks([0, .25, .5, .75, 1])
    bar.xaxis.set_major_formatter(PercentFormatter(1))
    bar.set_xlabel('Frequency (opacity)', fontsize=9, labelpad=3)
    bar.tick_params(labelsize=8, length=2)
    save_figure(fig, path)
    plt.close(fig)


# Workflow and output
def run(args):
    """Write per-system contact matrices and figures from saved frame-level contacts."""
    systems, _ = discover(args, 'residue_lipid_contacts.csv')

    for system in systems:

        meta, data, replicas, source = load(system, 'residue_lipid_contacts.csv')
        _, table = contact_tables(meta, data, replicas)
        flags = interaction_flags(system, meta, source, table)
        table['interaction_class'] = [
            'both' if h and c else 'hbonds' if h else 'charged' if c else 'other'
            for h, c in (flags[r.peptide_resid, r.peptide_resname, r.lipid_resname]
                         for r in table.itertuples())]

        info = dict(source=source, source_metadata=meta, interaction_threshold=.50,
                    color_scope='Residue/lipid species overall, same classification on H/C/A rows',
                    opacity='Pooled contact frame fraction; all is a frame union, not H+C',
                    chemistry_evaluated=meta['resolution'] == 'AA',
                    region_mapping='Legacy linker and sterol_body folded into acyl_chain')
        write_csv(system / 'contacts/table_summaries/residue_lipid_occupancy.csv', info, table)

        # Save the fixed-region overview and three interaction-colored maps.
        suffix = MEMBRANE_SUFFIXES[meta['system_names'][1]]

        plot_map(table, flags,
                 system / f'contacts/plots/contact_map_regions_{suffix}.png',
                 meta['resolution'], 'regions')

        if meta['resolution'] == 'AA':
            for region, region_suffix in [('all', ''), ('headgroup', '_head'),
                                          ('acyl_chain', '_chain')]:
                plot_map(table, flags,
                         system / f'contacts/plots/contact_map_interactions{region_suffix}_{suffix}.png',
                         meta['resolution'], 'interactions', region)


if __name__ == '__main__':
    finish(parser(__doc__), run)
