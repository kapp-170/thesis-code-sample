"""Calculate pooled residue–lipid species occupancies from saved hydrogen-bond and charged-
contact events. Write persistence CSV tables containing frame counts and fractions."""

from collections import Counter
import json

import pandas as pd

from contact_summary_helpers import parser, discover, load, finish
from contact_occupancy import identities
from analysis_helpers import write_csv

FILES = {'hbonds': 'hydrogen_bonds.csv', 'charged': 'charged_contacts.csv'}
KEY_COLUMNS = ['peptide_resid', 'peptide_resname', 'lipid_resname']


# Mean calculation and statistics
def summarize(meta, data, replicas, kind):
    """Return a complete zero-filled residue–lipid table in decreasing occupancy order."""
    fields = meta.get('event_fields', [])
    if not {'peptide_resindex', 'lipid_resindex'} <= set(fields) or len(set(fields)) != len(fields):
        raise ValueError(f'Unrecognized {kind} event schema')
    pi, li = fields.index('peptide_resindex'), fields.index('lipid_resindex')
    counts, total, reference = Counter(), 0, None
    for replica in replicas:
        peptide, lipids = identities(meta, replica)
        inventory = (sorted(peptide.values()), sorted(set(lipids.values())))
        if reference is not None and reference != inventory:
            raise ValueError('Peptide identities or lipid species differ across replicas')
        reference = inventory
        for cell in data[replica].dropna():
            events = json.loads(cell)
            if not isinstance(events, list):
                raise ValueError('Expected JSON event lists')
            total += 1
            seen = set()
            for event in events:
                if not isinstance(event, list) or len(event) != len(fields):
                    raise ValueError(f'Invalid {kind} event')
                pr, lr = event[pi], event[li]
                if type(pr) is not int or type(lr) is not int or pr not in peptide or lr not in lipids:
                    raise ValueError('Invalid peptide/lipid residue indices')
                seen.add((*peptide[pr], lipids[lr]))
            counts.update(seen)
    if not total:
        raise ValueError('No observed frames to pool')
    residues, species = reference
    rows = [dict(peptide_resid=r, peptide_resname=n, lipid_resname=l,
                 contact_frames=counts[r, n, l], n_frames=total,
                 frame_fraction=counts[r, n, l] / total)
            for r, n in residues for l in species]
    return pd.DataFrame(rows).sort_values(
        ['frame_fraction', *KEY_COLUMNS], ascending=[False, True, True, True],
        kind='stable').reset_index(drop=True)


# Workflow and output
def run(args):
    """Write the two map-ready persistence tables per AA system."""
    for kind in args.analyses:
        systems, _ = discover(args, FILES[kind])
        for system in systems:
            meta, data, replicas, source = load(system, FILES[kind])
            if meta['resolution'] != 'AA':
                raise ValueError('Hydrogen bonds and charged contacts require AA inputs')
            table = summarize(meta, data, replicas, kind)
            info = dict(source=source, source_metadata=meta, interaction=kind, replica='pooled',
                        pooling='Equal weight per observed replica frame; missing cells excluded; empty lists included',
                        identity='Peptide resid/resname; lipid species pooled across molecules',
                        persistence='Frame occupancy, not continuous lifetime; unconditioned on attachment')
            write_csv(system / 'contacts' / 'table_summaries' / f'{kind}_persistence_residue_lipid.csv', info, table)


if __name__ == '__main__':
    p = parser(__doc__)
    p.add_argument('--analyses', nargs='+', choices=list(FILES), default=list(FILES))
    finish(p, run)
