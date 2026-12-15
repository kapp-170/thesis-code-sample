"""Compare pooled residue contact occupancy across all, straight and bent conformations.
Write per-conformation region heatmaps and comparison PNGs."""
import numpy as np

from cluster_contacts_helpers import (parser, discover, load, check_cutoffs, finish,
                                      conformation_directory, CONFORMATIONS, LABELS)
from analysis.contacts.contact_occupancy import contact_tables, REGIONS, AMINO_ACIDS, MEMBRANE_SUFFIXES
from analysis.contacts.plot_residue_occupancy import plot_figure


# Workflow and output
def run(args):
    """Draw only residue heatmaps, keeping standard contact plot filenames."""
    root, systems = discover(args)
    for system in systems:
        loaded = {}
        for name in CONFORMATIONS:
            result = load(system, name, 'residue_lipid_contacts.csv')
            if result is not None:
                loaded[name] = result
        if not loaded:
            raise ValueError(f'No residue contact CSVs found: {system}')
        check_cutoffs(list(loaded.values()), 'cutoff_nm')
        panels = {}
        reference = None
        for name, (metadata, data, streams, path) in loaded.items():
            table, _ = contact_tables(metadata, data, streams)
            residues = table[table.region == 'all']
            sequence = ''.join(AMINO_ACIDS[value] for value in residues.peptide_resname)
            ids = residues.peptide_resid.tolist()
            identity = (sequence, ids)
            if reference is not None and identity != reference:
                raise ValueError(f'Residue identities differ between conformations: {path}')
            reference = identity
            values = {}
            for region in REGIONS:
                values[region] = table.loc[table.region == region, 'frame_fraction'].to_numpy()
            panels[name] = (LABELS[name], sequence, ids, values)

        suffix = MEMBRANE_SUFFIXES[system.name]
        for name, panel in panels.items():
            destination = conformation_directory(system, name) / 'contacts/plots'
            plot_figure([panel], destination / f'contact_map_residues_regions_{suffix}.png',
                        single=True, mode='heatmap')

        # Keep all three comparison rows even when an input is missing.
        sequence, ids = reference
        comparison = []
        for name in CONFORMATIONS:
            if name in panels:
                comparison.append(panels[name])
            else:
                values = {'all': np.full(len(ids), np.nan)}
                comparison.append((LABELS[name] + ' (no data)', sequence, ids, values))
        destination = system / 'conformation/cluster/comparisons/contacts/plots'
        plot_figure(comparison, destination / f'contact_map_residues_{suffix}.png', mode='heatmap')


if __name__ == '__main__':
    finish(parser(__doc__), run)
