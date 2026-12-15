"""Visualize pooled residue contact occupancies as sequence logos and heatmaps. Write per-
system PNGs and batch comparison PNGs, including atomistic interaction-specific
heatmaps."""

from collections import Counter
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from contact_summary_helpers import (parser, discover, load, labels,
                                     comparison_destination, finish, PRETTY_NAMES)
from contact_occupancy import (contact_tables, REGIONS, REGION_LABELS,
                               AMINO_ACIDS, MEMBRANE_SUFFIXES, identities)
from calc_interaction_persistence import FILES

from plot_contact_map import REGION_COLORS, COLORS

from analysis_helpers import save_figure


# Plotting and figure formatting
def draw_logo(ax, sequence, residue_ids, values, maximum, single, bottom_logo=False):
    """Draw absolute occupancy letters with the N-terminus and K/R colored blue."""
    font = FontProperties(family='DejaVu Sans', weight='bold')
    for i, (aa, value) in enumerate(zip(sequence, values)):
        if not np.isfinite(value) or value <= 0:
            continue
        glyph = TextPath((0, 0), aa, size=1, prop=font)
        box = glyph.get_extents()
        transform = (Affine2D().translate(-box.x0, -box.y0)
                     .scale(.82 / box.width, value / box.height).translate(i - .41, 0))
        color = '#2166ac' if i == 0 or aa in 'KR' else '#b2182b' if aa in 'DE' else '#333333'
        ax.add_patch(PathPatch(glyph, transform=transform + ax.transData, color=color, lw=0))

    ax.set(ylim=(0, 1), ylabel='Occupancy', xlabel='Residue' if bottom_logo else None)
    ax.yaxis.label.set_size(12)
    ax.xaxis.label.set_size(12)
    ax.set(xlim=(-.6, maximum - .4))

    if bottom_logo or not single:
        ax.set_xticks(range(len(sequence)), [f'{resid}\n{aa}' for resid, aa in zip(residue_ids, sequence)])
        ax.tick_params(axis='x', labelsize=8, length=3, width=.6, pad=5)

    else:
        ax.tick_params(axis='x', left=False, labelleft=False)
        ax.set_xticks([])


    ax.set_yticks([0, .5, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.tick_params(axis='y', labelsize=8, length=3, width=.6)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_linewidth(.7)


def draw_heatmap(ax, sequence, residue_ids, values, maximum, region, single, bottom_heatmap=False,
                 color=None):
    """Draw one-row residue occupancy heatmap with a shared sequence-axis width."""
    # imshow expects (rows, residues, RGBA channels), with one region per panel.
    occupancy = np.asarray(values, dtype=float)

    if occupancy.shape != (len(sequence),):
        raise ValueError('Expected one occupancy value per sequence residue')

    if single:
        rgba = np.zeros((1, len(sequence), 4))
        rgba[0, :, :3] = to_rgb(REGION_COLORS[region])
        rgba[0, :, 3] = np.where(np.isfinite(occupancy), occupancy, 0.)

        image = ax.imshow(rgba, aspect='auto', interpolation='nearest',
                extent=(-.5, len(sequence) - .5, .5, -.5))

    else:
        cmap = LinearSegmentedColormap.from_list(
            'occupancy', ['white', color or REGION_COLORS['all']]).with_extremes(bad='#dddddd')
        image = ax.imshow(occupancy[None, :], aspect='auto', interpolation='nearest',
                          cmap=cmap, vmin=0, vmax=1, extent=(-.5, len(sequence) - .5, .5, -.5))

    ax.set_xlim(-.5, maximum - .5)
    ax.set_yticks([])

    if bottom_heatmap or not single:
        ax.set_xticks(range(len(sequence)), [f'{resid}\n{aa}' for resid, aa in zip(residue_ids, sequence)])
        ax.tick_params(axis='x', labelsize=8, length=3, width=.6, pad=5)

    else:
        ax.tick_params(axis='x', left=False, labelleft=False)
        ax.set_xticks([])

    ax.set_xlabel('Residue' if bottom_heatmap else None, fontsize=12)

    ax.tick_params(axis='y', left=False, labelleft=False)
    ax.spines[['top', 'bottom', 'right', 'left']].set_linewidth(.7)

    return image


def plot_figure(panels, path, single=False, mode='logo', mutations=None, color=None):
    """Arrange region or sequence panels in a mosaic with automatic spacing."""
    # Panels contain (label, sequence, residue IDs, region occupancy arrays).
    # Adjust the per-mode settings below to resize the whole figure; constrained
    # layout positions labels, ticks and the heatmap colorbar automatically.
    if mode not in ('logo', 'heatmap'):
        raise ValueError("mode must be 'logo' or 'heatmap'")
    if not panels:
        raise ValueError('At least one panel is required')

    rows = len(REGIONS) if single else len(panels)
    maximum = max(len(panel[1]) for panel in panels)
    plot_width = max(5, maximum * .19)

    if mode == 'logo':
        row_height = 1.4
        label_width = .03
        label_rotation = 90
        colorbar_height = 0

    if mode == 'heatmap':
        row_height = .85
        label_width = 0.05 if single else 0.1
        label_rotation = 0
        colorbar_height = 1

    mosaic = [[f'label{i}', f'plot{i}'] for i in range(rows)]
    height_ratios = [5] * rows
    if mode == 'heatmap':
        mosaic.extend([['.', '.'], ['.', 'colorbar']])
        height_ratios.extend([.6, .85])

    fig, axes = plt.subplot_mosaic(
        mosaic,
        figsize=(plot_width + label_width + 2.4,
                 .65 + rows * row_height + colorbar_height),
        width_ratios=[label_width, plot_width],
        height_ratios=height_ratios,
        layout='constrained',
    )
    fig.get_layout_engine().set(w_pad=.1, h_pad=.14)

    for i in range(rows):
        label, sequence, ids, values = panels[0 if single else i]
        regions = REGIONS[i if single else 0]

        ax = axes[f'plot{i}']
        if mode == 'logo':
            draw_logo(ax, sequence, ids, values[regions], len(sequence),
                      single, bottom_logo=(i == rows - 1))
        if mode == 'heatmap':
            image = draw_heatmap(ax, sequence, ids, values[regions], len(sequence),
                                 regions, single, bottom_heatmap=(i == rows - 1), color=color)

        # A tick contains both the residue number and its one-letter code.
        mutation = (mutations or {}).get(label)
        if mutation is not None:
            for resid, tick in zip(ids, ax.get_xticklabels()):
                if resid == mutation:
                    tick.set_color('#b2182b')
                else:
                    tick.set_label('')


        label_ax = axes[f'label{i}']
        label_ax.set_axis_off()
        label_ax.text(.5, .5, REGION_LABELS[regions] if single else label,
                      transform=label_ax.transAxes, rotation=label_rotation,
                      ha='right', va='center', fontsize=12 if single else 8)

    fig.align_ylabels([axes[f'plot{i}'] for i in range(rows)])
    if mode == 'heatmap':
        if single:
            # RGBA images already encode color: use the contact-map opacity key.
            bar = axes['colorbar']
            gradient = np.zeros((1, 256, 4))
            gradient[:, :, :3] = to_rgb(COLORS['other'])
            gradient[:, :, 3] = np.linspace(0, 1, 256)
            bar.imshow(gradient, aspect='auto', extent=[0, 1, 0, 1])
            bar.set_yticks([])
            bar.set_xticks([0, .25, .5, .75, 1])
            bar.xaxis.set_major_formatter(PercentFormatter(1))
            bar.set_xlabel('Frequency (opacity)', fontsize=9, labelpad=3)
            bar.tick_params(labelsize=8, length=2)
        else:
            colorbar = fig.colorbar(image, cax=axes['colorbar'],
                                   orientation='horizontal',
                                   ticks=[0, .25, .5, .75, 1],
                                   format=PercentFormatter(1))
            colorbar.set_label('Occupancy', fontsize=9, labelpad=3)
            colorbar.ax.tick_params(labelsize=8, length=2)

    save_figure(fig, path)
    plt.close(fig)


# Geometry and calculations
def interaction_occupancy(system, kind, meta, data, replicas, residues):
    """Pool residue frame unions across all lipids; include empty, exclude missing cells."""
    saved, events, observed, _ = load(system, FILES[kind])
    for field in ('resolution', 'system_names', 'step', 'equilibration_time_ns'):
        if saved.get(field) != meta.get(field):
            raise ValueError(f'{kind} metadata mismatch ({field}): {system}')
    if saved['resolution'] != 'AA' or observed != replicas:
        raise ValueError(f'{kind} requires matching AA replicas: {system}')
    fields = saved.get('event_fields', [])
    if not {'peptide_resindex', 'lipid_resindex'} <= set(fields) or len(set(fields)) != len(fields):
        raise ValueError(f'Unrecognized {kind} event schema')
    pi, li = fields.index('peptide_resindex'), fields.index('lipid_resindex')
    counts, total = Counter(), 0
    for replica in replicas:
        expected_axis = data.loc[data[replica].notna(), ['frame', 'time_ns']].to_numpy()
        actual_axis = events.loc[events[replica].notna(), ['frame', 'time_ns']].to_numpy()
        if not np.array_equal(expected_axis, actual_axis):
            raise ValueError(f'{kind} frame/time sampling mismatch: {system}, {replica}')
        peptide, lipids = identities(saved, replica)
        if (peptide, lipids) != identities(meta, replica):
            raise ValueError(f'{kind} residue identity mismatch: {system}, {replica}')
        for cell in events[replica].dropna():
            frame_events = json.loads(cell)
            if not isinstance(frame_events, list):
                raise ValueError(f'Expected JSON {kind} event lists')
            total += 1
            seen = set()
            for event in frame_events:
                if not isinstance(event, list) or len(event) != len(fields):
                    raise ValueError(f'Invalid {kind} event')
                pr, lr = event[pi], event[li]
                if type(pr) is not int or type(lr) is not int or pr not in peptide or lr not in lipids:
                    raise ValueError(f'Invalid {kind} peptide/lipid residue indices')
                seen.add(peptide[pr])
            counts.update(seen)
    if not total:
        raise ValueError(f'No observed {kind} frames')
    return np.array([counts[residue] / total for residue in residues])


# Workflow and output
def run(args):
    """Write only pooled region figures and route comparisons by their source resolution."""
    systems, roots = discover(args, 'residue_lipid_contacts.csv')

    comparisons, system_groups, interactions = {}, {}, {}

    for system in systems:
        meta, data, replicas, source = load(system, 'residue_lipid_contacts.csv')
        names = labels(system, meta)
        table, _ = contact_tables(meta, data, replicas)
        residue_rows = table[table.region == 'all']
        sequence = ''.join(AMINO_ACIDS[n] for n in residue_rows.peptide_resname)

        ids = residue_rows.peptide_resid.tolist()
        values = {region: table[table.region == region].frame_fraction.to_numpy() for region in REGIONS}

        suffix = MEMBRANE_SUFFIXES[names['membrane']]
        label = PRETTY_NAMES.get(names['protein'], names['protein'])
        plot_figure([(label, sequence, ids, values)],
                     system / f'contacts/plots/logo_regions_{suffix}.png', single=True)
        plot_figure([(label, sequence, ids, values)],
                     system / f'contacts/plots/contact_map_residues_regions_{suffix}.png',
                     single=True, mode='heatmap')

        key = (names['resolution'], names['membrane'])
        group = comparisons.setdefault(key, {})

        if names['protein'] in group:
            raise ValueError(f'Duplicate system for comparison: {names}; select a narrower root')

        group[names['protein']] = (sequence, ids, values)
        system_groups.setdefault(names['resolution'], []).append(system)
        if not args.input_dir and names['resolution'] == 'AA':
            residues = list(zip(ids, residue_rows.peptide_resname))
            for kind in FILES:
                occupancy = interaction_occupancy(system, kind, meta, data, replicas, residues)
                interactions.setdefault((key, kind), {})[names['protein']] = (
                    sequence, ids, {'all': occupancy})

    if args.input_dir:
        return

    for (resolution, membrane), group in comparisons.items():

        destination = comparison_destination(args, roots, system_groups[resolution], resolution)

        suffix = MEMBRANE_SUFFIXES[membrane]

        protein_order = ('wt_cpx', 'v4e_cpx', 'a8e_cpx', 'amphi', 'endo', 'epsin')
        all_proteins = [p for p in protein_order if p in group]
        all_proteins.extend(p for p in group if p not in all_proteins)

        sets = [('cpx', ['wt_cpx', 'v4e_cpx', 'a8e_cpx']), ('', all_proteins)]

        for stem, proteins in sets:
            if not all(p in group for p in proteins):
                continue

            panels = [(PRETTY_NAMES.get(p, p), *group[p]) for p in proteins]

            logo_name = 'contact_logo'  + (f'_{stem}' if stem else '') + f'_{suffix}' + '.png'
            heatmap_name = 'contact_map_residues' + (f'_{stem}' if stem else '') + f'_{suffix}' + '.png'

            mutations = {PRETTY_NAMES['v4e_cpx']: 4, PRETTY_NAMES['a8e_cpx']: 8}

            plot_figure(panels, destination / 'plots' / logo_name, mode='logo', mutations=mutations)
            plot_figure(panels, destination / 'plots' / heatmap_name, mode='heatmap', mutations=mutations)
            if resolution == 'AA':
                for kind in FILES:
                    interaction_group = interactions[((resolution, membrane), kind)]
                    panels = [(PRETTY_NAMES.get(p, p), *interaction_group[p]) for p in proteins]
                    name = 'contact_map_residues' + (f'_{stem}' if stem else '') + f'_{kind}_{suffix}.png'
                    plot_figure(panels, destination / 'plots' / name,
                                mode='heatmap', mutations=mutations, color=COLORS[kind])

    if set(system_groups) == {'AA', 'CG'}:
        destination = comparison_destination(args, roots, systems)

        for membrane, suffix in MEMBRANE_SUFFIXES.items():

            for protein in ('endo', 'epsin'):

                if all(protein in comparisons.get((resolution, membrane), {})
                       for resolution in ('AA', 'CG')):
                    panels = [(resolution, *comparisons[resolution, membrane][protein])
                              for resolution in ('AA', 'CG')]
                    logo_stem = f'contact_logo_{protein}_{suffix}.png'
                    heatmap_stem = f'contact_map_residues_{protein}_{suffix}.png'
                    plot_figure(panels, destination / 'plots' / logo_stem)
                    plot_figure(panels, destination / 'plots' / heatmap_stem,
                                 mode='heatmap')

if __name__ == '__main__':
    finish(parser(__doc__), run)
