"""Extract, validate and summarize atomistic interaction counts for contact analyses. The
conversion helper writes compact count CSVs from saved event tables."""

import json
import re

import numpy as np
import pandas as pd

if __package__:
    from .contact_summary_helpers import system_names
    from .contact_occupancy import identities
else:
    from contact_summary_helpers import system_names
    from contact_occupancy import identities
from analysis_helpers import read_csv, read_csv_metadata, write_csv

EVENT_FILES = {'hbonds': 'hydrogen_bonds.csv', 'charged': 'charged_contacts.csv'}
COUNT_FILES = {'hbonds': 'hbond_counts.csv', 'charged': 'charged_contact_counts.csv'}
DEFINITIONS = {'hbonds': 'Number of donor-hydrogen-acceptor triplets per frame',
               'charged': 'Number of opposite-charge protein-group/lipid-group pairs per frame'}


# Output paths and provenance
def signature(path):
    """Detect normal replacement/editing of source files without rereading their data."""
    stat = path.stat()
    return {'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def count_metadata(meta, kind, source):
    """Return interaction-count definitions and the source-file signature with saved metadata."""
    return {**meta, 'interaction': kind, 'count_definition': DEFINITIONS[kind],
            'cell_encoding': 'Integer event count; zero = no events; blank = missing sample',
            'source_file': source.name, 'source_signature': signature(source),
            'count_schema_version': 1}


# Data reading and input discovery
def replica_columns(data):
    """Validate frame/time columns and return replica names in numerical order."""
    replicas = sorted((c for c in data if re.fullmatch(r'R[1-9][0-9]*', c)), key=lambda r: int(r[1:]))
    if not replicas or not {'frame', 'time_ns'} <= set(data):
        raise ValueError('Require frame, time_ns and replica columns')
    return replicas


# Event count calculation
def extract_counts(meta, data):
    """Count event records, preserving distinct hydrogen/group events and missing cells."""
    fields = meta.get('event_fields', [])
    if len(set(fields)) != len(fields) or not {'peptide_resindex', 'lipid_resindex'} <= set(fields):
        raise ValueError('Unrecognized interaction event schema')
    pi, li = fields.index('peptide_resindex'), fields.index('lipid_resindex')
    result = data[['frame', 'time_ns']].copy()
    for replica in replica_columns(data):
        peptide, lipids = identities(meta, replica)
        values = []
        for cell in data[replica]:
            if pd.isna(cell):
                values.append(np.nan)
                continue
            events = json.loads(cell)
            if not isinstance(events, list):
                raise ValueError('Expected JSON event lists')
            for event in events:
                if not isinstance(event, list) or len(event) != len(fields):
                    raise ValueError('Invalid interaction event')
                pr, lr = event[pi], event[li]
                if type(pr) is not int or type(lr) is not int or pr not in peptide or lr not in lipids:
                    raise ValueError('Invalid peptide/lipid residue indices')
            values.append(len(events))
        result[replica] = values
    return result


# Input validation
def validate_counts(meta, data, system, kind):
    """Validate count metadata, sampling and nonnegative integer values; return replica names."""
    if meta.get('resolution') != 'AA' or meta.get('interaction') != kind:
        raise ValueError('Require matching AA interaction counts')
    if meta.get('system_names') != list(system_names(system, 'protein+membrane')):
        raise ValueError('Count system metadata disagrees with path')
    if meta.get('count_schema_version') != 1:
        raise ValueError('Unsupported count schema version')
    replicas = replica_columns(data)
    if data.duplicated(['frame', 'time_ns']).any():
        raise ValueError('Duplicate frame/time rows')
    axis = data[['frame', 'time_ns']].to_numpy(dtype=float)
    if (not np.isfinite(axis).all() or np.any(axis[:, 0] < 0)
            or np.any(axis[:, 0] != np.floor(axis[:, 0]))):
        raise ValueError('Invalid frame/time axis')
    step = meta.get('step')
    if type(step) is not int or step < 1:
        raise ValueError('Require positive integer sampling step')
    observed = 0
    for replica in replicas:
        part = data.loc[data[replica].notna()]
        counts = part[replica].to_numpy(dtype=float)
        if (not np.isfinite(counts).all() or np.any(counts < 0)
                or np.any(counts != np.floor(counts))):
            raise ValueError('Counts must be nonnegative integers or missing')
        if np.any(np.diff(part.frame) <= 0) or np.any(np.diff(part.time_ns) <= 0):
            raise ValueError('Replica frame/time samples must increase')
        observed += len(part)
    if not observed:
        raise ValueError('No observed count samples')
    return replicas


# Data reading and count-file output
def convert_events(system, kind):
    """Read an existing event CSV once in chunks; save a compact numeric count CSV."""
    source = system / 'contacts' / EVENT_FILES[kind]
    before = signature(source)
    parts = []
    with source.open() as handle:
        meta = read_csv_metadata(handle)
        for chunk in pd.read_csv(handle, chunksize=2000):
            parts.append(extract_counts(meta, chunk))
    if not parts:
        raise ValueError(f'No event data: {source}')
    data = pd.concat(parts, ignore_index=True)
    if signature(source) != before:
        raise ValueError(f'Source changed during count extraction: {source}')
    info = count_metadata(meta, kind, source)
    validate_counts(info, data, system, kind)
    write_csv(system / 'contacts' / COUNT_FILES[kind], info, data)
    return info, data


# Data reading and input discovery
def load_counts(system, kind):
    """Read and validate saved counts, checking source freshness, and return metadata, data and replicas."""
    path = system / 'contacts' / COUNT_FILES[kind]
    meta, data = read_csv(path)
    replicas = validate_counts(meta, data, system, kind)
    source = system / 'contacts' / EVENT_FILES[kind]
    if source.exists() and meta.get('source_signature') != signature(source):
        raise ValueError(f'Stale counts: {path}; rerun calc_interaction_counts.py --refresh')
    return meta, data, replicas


# Mean calculation and statistics
def summary(data, replicas):
    """Equal-weight mean and sample SD of unsmoothed replica means."""
    means = [float(data[r].dropna().mean()) for r in replicas if data[r].notna().any()]
    return dict(mean_count=float(np.mean(means)) if means else np.nan,
                stddev_count=float(np.std(means, ddof=1)) if len(means) > 1 else np.nan)
