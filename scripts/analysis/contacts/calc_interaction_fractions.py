"""Calculate whole-protein atomistic interaction frame fractions from saved hydrogen-bond
and charged-contact events. Write membrane-specific comparison CSVs with replica means
and sample standard deviations."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from contact_summary_helpers import discover, load, labels, comparison_destination, finish
from contact_occupancy import identities, MEMBRANE_SUFFIXES
from analysis_helpers import write_csv

FILES = {'charged': 'charged_contacts.csv', 'hbonds': 'hydrogen_bonds.csv'}


# Geometry and calculations
def event_presence(meta, data, replica):
    """Validate saved events and return one boolean per observed frame."""
    fields = meta.get('event_fields', [])
    if (len(set(fields)) != len(fields)
            or not {'peptide_resindex', 'lipid_resindex'} <= set(fields)):
        raise ValueError('Unrecognized interaction event schema')
    pi, li = fields.index('peptide_resindex'), fields.index('lipid_resindex')
    peptide, lipids = identities(meta, replica)
    present = []
    for cell in data[replica].dropna():
        events = json.loads(cell)
        if not isinstance(events, list):
            raise ValueError('Expected JSON interaction event lists')
        for event in events:
            if not isinstance(event, list) or len(event) != len(fields):
                raise ValueError('Invalid interaction event')
            pr, lr = event[pi], event[li]
            if type(pr) is not int or type(lr) is not int or pr not in peptide or lr not in lipids:
                raise ValueError('Invalid peptide/lipid residue indices')
        present.append(bool(events))
    return np.asarray(present, dtype=bool)


# Mean calculation and statistics
def fraction_rows(charged, hbonds):
    """Require matching samples, then calculate per-replica fractions and mean/SD."""
    # Validate that both interaction types describe the same samples.
    cm, cd, cr = charged[:3]
    hm, hd, hr = hbonds[:3]
    if cm.get('resolution') != 'AA' or hm.get('resolution') != 'AA':
        raise ValueError('Interaction fractions require AA inputs')
    for field in ('system_names', 'step', 'equilibration_time_ns'):
        if cm.get(field) != hm.get(field):
            raise ValueError(f'Interaction metadata mismatch: {field}')
    if cr != hr:
        raise ValueError('Interaction replica mismatch')
    # Count charged, hydrogen-bond, simultaneous and either-event frames.
    rows = []
    for replica in cr:
        ca = cd.loc[cd[replica].notna(), ['frame', 'time_ns']].to_numpy()
        ha = hd.loc[hd[replica].notna(), ['frame', 'time_ns']].to_numpy()
        if not np.array_equal(ca, ha):
            raise ValueError(f'Interaction frame/time sampling mismatch: {replica}')
        if identities(cm, replica) != identities(hm, replica):
            raise ValueError(f'Interaction residue identity mismatch: {replica}')
        c, h = event_presence(cm, cd, replica), event_presence(hm, hd, replica)
        for kind, values in [('charged', c), ('hbonds', h), ('both', c & h), ('either', c | h)]:
            n, count = len(values), int(values.sum())
            rows.append(dict(interaction=kind, replica=replica, n_frames=n,
                             interaction_frames=count, n_replicas=int(n > 0),
                             frame_fraction=count / n if n else np.nan,
                             frame_fraction_stddev=np.nan))
    # Summarize nonempty replicas with equal weights.
    for kind in ('charged', 'hbonds', 'both', 'either'):
        selected = [r for r in rows if r['interaction'] == kind and r['n_frames']]
        fractions = [r['frame_fraction'] for r in selected]
        rows.append(dict(interaction=kind, replica='mean',
                         n_frames=sum(r['n_frames'] for r in selected),
                         interaction_frames=sum(r['interaction_frames'] for r in selected),
                         n_replicas=len(selected),
                         frame_fraction=float(np.mean(fractions)) if fractions else np.nan,
                         frame_fraction_stddev=float(np.std(fractions, ddof=1))
                         if len(fractions) > 1 else np.nan))
    return rows


# Workflow and output
def run(args):
    """Validate the entire selected batch before writing membrane comparisons."""
    # Populate the shared discovery interface; only explicit AA batches are offered.
    options = argparse.Namespace(aa_dir=args.aa_dir, cg_dir=None, input_dir=None, parent_dir=None)
    systems, roots = discover(options, FILES['charged'])
    other, _ = discover(options, FILES['hbonds'])
    if set(systems) != set(other):
        raise ValueError('Every discovered system must contain both interaction CSVs')
    rows, sources = [], {membrane: [] for membrane in MEMBRANE_SUFFIXES}
    for system in systems:
        charged = load(system, FILES['charged'])
        hbonds = load(system, FILES['hbonds'])
        identity = labels(system, charged[0])
        membrane = identity['membrane']
        if membrane not in MEMBRANE_SUFFIXES:
            raise ValueError(f'Unsupported membrane: {membrane}')
        rows.extend({**identity, **row} for row in fraction_rows(charged, hbonds))
        sources[membrane].append(dict(system=identity, inputs={
            kind: dict(source=loaded[3], source_metadata=loaded[0])
            for kind, loaded in [('charged', charged), ('hbonds', hbonds)]}))
    table = pd.DataFrame(rows)
    destination = comparison_destination(options, roots, systems, 'AA') / 'table_summaries'
    for membrane, suffix in MEMBRANE_SUFFIXES.items():
        subset = table.loc[(table.membrane == membrane) & (table.replica == 'mean'),
                           ['protein', 'interaction', 'frame_fraction', 'frame_fraction_stddev']]
        info = dict(
            membrane=membrane, sources=sources[membrane],
            scope='Whole protein; simultaneous events may involve different residues and lipid molecules',
            definitions={'charged': 'At least one charged event', 'hbonds': 'At least one H-bond event',
                         'both': 'Charged AND H-bond in the same frame',
                         'either': 'Charged OR H-bond in the same frame'},
            denominator='All observed retained frames; [] included; missing cells excluded; unconditioned on attachment',
            aggregation='frame_fraction is the equal-weight mean across nonempty replicas',
            stddev='Sample SD across replica fractions (ddof=1); blank for fewer than two replicas')
        write_csv(destination / f'interaction_fractions_{suffix}.csv', info, subset)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--aa-dir', type=Path, required=True,
                   help='AA root containing protein/membrane/contacts directly')
    finish(p, run)
