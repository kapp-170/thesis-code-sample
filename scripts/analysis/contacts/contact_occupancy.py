"""Calculate pooled residue and residue–lipid frame occupancies for contact figures. Return
summary tables without writing files."""

from collections import Counter
import json

import numpy as np
import pandas as pd

AMINO_ACIDS = dict(zip(
    'ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),
    'ARNDCQEGHILKMFPSTWYV'))
AMINO_ACIDS.update(HSD='H', HSE='H', HSP='H')
REGIONS = ('all', 'headgroup', 'acyl_chain')
REGION_LABELS = {'all': 'ALL', 'headgroup': 'Heads', 'acyl_chain': 'Chains'}
MEMBRANE_SUFFIXES = {'plasma_membrane': 'pm', 'synaptic_vesicle': 'sv'}


# Selections and data preparation
def identities(meta, replica):
    """Return topology-index lookups for uniquely labelled peptide residues and lipids."""
    saved = meta['replicas'][replica]['residues']
    peptide = {int(i): (int(v[0]), v[1]) for i, v in saved.items() if v[1] in AMINO_ACIDS}
    lipids = {int(i): v[1] for i, v in saved.items() if int(i) not in peptide}
    if not peptide or not lipids or len(set(peptide.values())) != len(peptide):
        raise ValueError('Require unique peptide residue identities and nonempty lipid identities')
    return peptide, lipids


def normalized_region(region):
    """Fold legacy labels into the user's current chain assignment; reject unknown labels."""
    if region in ('linker', 'sterol_body'):
        return 'acyl_chain'
    if region not in REGIONS[1:]:
        raise ValueError(f'Unknown contact region: {region}')
    return region


# Frame-union occupancy calculation
def contact_tables(meta, data, replicas):
    """Return pooled per-residue and per-residue/species regional occupancy tables."""
    expected = ['peptide_resindex', 'lipid_resindex', 'region', 'min_distance_nm']
    if meta.get('event_fields') != expected:
        raise ValueError('Unrecognized residue contact schema')
    residue_counts, pair_counts = Counter(), Counter()
    reference = None
    n_frames = 0

    for replica in replicas:
        peptide, lipids = identities(meta, replica)
        inventory = (sorted(peptide.values()), sorted(set(lipids.values())))
        if reference is not None and inventory != reference:
            raise ValueError('Residue identities or lipid species differ across replicas')
        reference = inventory

        for cell in data[replica].dropna(): # iterate replica column row by row
            events = json.loads(cell)           # load json events from replica column into a Python object
            if not isinstance(events, list):
                raise ValueError('Expected JSON contact event lists')
            n_frames += 1
            seen = set()

            for event in events:    # iterate through json events contact by contact
                if not isinstance(event, list) or len(event) != 4:
                    raise ValueError('Invalid residue contact event')
                pr, lr, region, distance = event
                if pr not in peptide or lr not in lipids:
                    raise ValueError('Unknown peptide/lipid residue index')
                if not np.isfinite(distance) or distance < 0:
                    raise ValueError('Invalid contact distance')

                region = normalized_region(region) # unnecessary when all files are calculated with the new calc_contacts.py version

                seen.add((*peptide[pr], lipids[lr], region))    # append peptide resid and resname and lipid resname
                seen.add((*peptide[pr], lipids[lr], 'all'))     # to seen (once with region, once with all)

            # count every contact once per frame
            pair_counts.update(seen)    # increase count for every recurring contact pair and region (counts region and 'all' entry seperately)
            residue_counts.update({(r, n, region) for r, n, _, region in seen}) # increase count for every recurring peptide residue and region

    if not n_frames:
        raise ValueError('No observed contact frames')

    residues, species = reference
    residue_rows, pair_rows = [], []

    for resid, resname in residues:

        for region in REGIONS:

            count = residue_counts[resid, resname, region]
            residue_rows.append(dict(peptide_resid=resid, peptide_resname=resname,              # enter residue counts
                                     region=region, contact_frames=count, n_frames=n_frames,    # per region / 'all'
                                     frame_fraction=count / n_frames))                          # and l/p resname (+ p resid)

            for lipid in species:

                count = pair_counts[resid, resname, lipid, region]
                pair_rows.append(dict(peptide_resid=resid, peptide_resname=resname,                 # enter contact counts
                                      lipid_resname=lipid, region=region, contact_frames=count,     # per region / 'all'
                                      n_frames=n_frames, frame_fraction=count / n_frames))          # and l/p resname (+ p resid)

    return pd.DataFrame(residue_rows), pd.DataFrame(pair_rows)
