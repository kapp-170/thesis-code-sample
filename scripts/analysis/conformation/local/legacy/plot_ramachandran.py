"""Plot saved backbone phi and psi pairs pooled across replicas, with optional residue
highlights. Write Ramachandran scatter PNGs."""

# Imports
import re
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from analysis.conformation.conformation_plotting import (plotting_parser, system_directories, load_angles,
    wrap_degrees, caption, title, finish, main)


# Command-line configuration
def parser():
    """Build and return the command-line argument parser."""
    p = plotting_parser(__doc__, histograms=False)
    p.add_argument('--highlight-residues', type=int, nargs='+', default=[], help='Residue IDs to highlight')
    return p


# Geometry and calculations
def residue_pairs(records):
    """Return finite phi/psi pairs grouped by replica and residue."""
    result = {}
    for replica, table in records.items():
        result[replica] = {}
        for column in table:
            match = re.fullmatch(r'res(-?\d+)_phi_deg', column)
            if not match:
                continue
            resid = int(match[1])
            phi = table[column].to_numpy(dtype=float)
            psi = table[f'res{resid}_psi_deg'].to_numpy(dtype=float)
            # Finite pairs
            mask = np.isfinite(phi) & np.isfinite(psi)
            result[replica][resid] = np.column_stack((wrap_degrees(phi[mask]), wrap_degrees(psi[mask])))
    return result


# Plotting and figure formatting
def format_axes(ax):
    """Set Ramachandran limits, labels, ticks and aspect ratio. Returns None."""
    ax.set(xlim=(-180, 180), ylim=(-180, 180), xlabel='φ [°]', ylabel='ψ [°]')
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_yticks([-180, -90, 0, 90, 180])
    ax.set_aspect('equal')
    ax.grid(alpha=.15)


def plot_system(path, highlights):
    """Save a pooled phi/psi scatter figure with selected residue highlights. Returns None."""
    metadata, records = load_angles(path)
    pairs = residue_pairs(records)
    highlights = list(dict.fromkeys(highlights))
    for replica, residues in pairs.items():
        missing = set(highlights) - set(residues)
        if missing:
            raise ValueError(f'{replica}: highlighted residues absent: {sorted(missing)}')
    arrays = [points for residues in pairs.values() for points in residues.values() if len(points)]
    if not arrays:
        raise ValueError(f'{path}: no finite phi/psi pairs')
    # Plot colors
    colors = dict(zip(highlights, plt.get_cmap('tab10').colors * (1+len(highlights)//10)))
    fig, ax = plt.subplots(figsize=(9, 8), layout='constrained')
    # Background residues
    for residues in pairs.values():
        for resid, points in residues.items():
            if resid not in highlights:
                ax.scatter(points[:, 0], points[:, 1], s=8, alpha=.05, color='grey',
                           marker='o', linewidths=0, rasterized=True)
    handles = [
        Line2D([], [], color="grey", marker='o', linestyle='None', label="All")
    ]
    # Residue processing
    for residues in pairs.values():
        for resid in highlights:
            points = residues[resid]
            ax.scatter(points[:, 0], points[:, 1], s=10, alpha=.5, color=colors[resid],
                       marker='o', linewidths=0, rasterized=True)
    handles += [
        Line2D([], [], color=colors[resid], marker='o', linestyle='None', label=f"Residue {resid}")
        for resid in highlights
    ]
    # Legend
    ax.legend(handles=handles, loc='upper right', fontsize=12)
    format_axes(ax)
    ax.set_title(f'{title(metadata)} — Ramachandran plot')
    note = (f'{caption(metadata)}; replicas: {", ".join(pairs)}. '
            'Grey: non-selected residues (α=0.1); colours: selected residues (α=0.7). '
            'Same circular marker for all replicas; undefined pairs omitted.')
    suffix = '_res' + '_'.join(map(str, highlights)) if highlights else ''
    finish(fig, path.with_name('ramachandran' + suffix + '.png'), note)


# Workflow and output
def run(args):
    """Discover backbone-dihedral CSVs and save Ramachandran plots. Returns None."""
    paths = [system / 'conformation/backbone_dihedrals.csv' for system in system_directories(args)]
    for path in paths:
        if not path.is_file():
            raise ValueError(f'Missing calculation CSV: {path}')
    for path in paths:
        plot_system(path, args.highlight_residues)


# Command-line entry point
if __name__ == '__main__':
    main(parser, run)
