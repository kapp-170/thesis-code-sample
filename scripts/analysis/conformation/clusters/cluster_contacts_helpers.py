"""Provide paths, input discovery and saved-contact validation for conformation
comparisons. This helper module does not write result files."""
import argparse
from pathlib import Path
import re
import sys

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[3]
for directory in (SCRIPTS, SCRIPTS / 'analysis/contacts'):
    if str(directory) not in sys.path:
        sys.path.append(str(directory))

from analysis_helpers import read_csv, resolve_input, uniform_spacing
from project_paths import MEMBRANES, PRETTY_NAMES

CONFORMATIONS = ('general', 'straight', 'bent')
LABELS = {'general': 'All', 'straight': 'Straight', 'bent': 'Bent'}


# Output paths and provenance
def conformation_directory(system, conformation):
    """General uses the system itself; clusters each act as an analysis system."""
    if conformation == 'general':
        return system
    return system / 'conformation/cluster' / conformation


# Command-line configuration
def parser(description):
    """Use the familiar single-system or AA-root input convention."""
    p = argparse.ArgumentParser(description=description)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--input-dir', type=Path, help='One protein/membrane directory')
    group.add_argument('--aa-dir', type=Path, help='One protein directory containing membranes')
    p.add_argument('--membrane', choices=MEMBRANES, help='Optional membrane restriction with --aa-dir')
    return p


# Data reading and input discovery
def discover(args):
    """Return the protein root and selected existing membrane directories."""
    if args.input_dir:
        if args.membrane:
            raise ValueError('Use --membrane only with --aa-dir')
        system = resolve_input(args.input_dir)
        root, systems = system.parent, [system]
    else:
        root = resolve_input(args.aa_dir)
        membranes = [args.membrane] if args.membrane else MEMBRANES
        systems = [root / membrane for membrane in membranes if (root / membrane).is_dir()]
    if not root.is_dir() or not systems:
        raise ValueError(f'No membrane directories found: {root}')
    for system in systems:
        if not system.is_dir() or system.name not in MEMBRANES:
            raise ValueError(f'Expected a protein/membrane directory: {system}')
    return root, systems


def load(system, conformation, filename):
    """Load replica streams or the combined cluster stream, without resampling."""
    directory = conformation_directory(system, conformation)
    path = directory / 'contacts' / filename
    if not path.is_file():
        print(f'Missing CSV: {path}')
        return None
    metadata, table = read_csv(path)
    if metadata.get('system_names') != [system.parent.name, system.name]:
        raise ValueError(f'{path}: system_names disagree with the input directory')
    if metadata.get('resolution') != 'AA':
        raise ValueError(f'{path}: cluster contact comparisons are AA-only')
    if not {'frame', 'time_ns'}.issubset(table.columns):
        raise ValueError(f'{path}: missing frame/time columns')
    if conformation == 'general':
        streams = [name for name in table if re.fullmatch(r'R[1-9][0-9]*', name)]
        streams.sort(key=lambda name: int(name[1:]))
    else:
        if metadata.get('conformation') != conformation:
            raise ValueError(f'{path}: wrong conformation metadata')
        streams = ['cluster'] if 'cluster' in table else []
    if not streams or table.duplicated(['frame', 'time_ns']).any():
        raise ValueError(f'{path}: missing sample columns or duplicate frame/time rows')
    spacings = []
    observed = 0
    for stream in streams:
        samples = table.loc[table[stream].notna()]
        frames = samples.frame.to_numpy(dtype=float)
        times = samples.time_ns.to_numpy(dtype=float)
        if (not np.isfinite(frames).all() or not np.isfinite(times).all()
                or np.any(frames < 0) or np.any(frames != np.floor(frames))
                or np.any(np.diff(frames) <= 0)):
            raise ValueError(f'{path}: invalid frame/time axis in {stream}')
        # Cluster frames may have gaps and replica time resets.
        if conformation == 'general' and len(times) > 1:
            spacings.append(uniform_spacing(times))
        observed += len(samples)
    if not observed:
        raise ValueError(f'{path}: no observed samples')
    if spacings and not np.allclose(spacings, spacings[0], rtol=1e-6, atol=1e-8):
        raise ValueError(f'{path}: general replicas have different saved time spacing')
    return metadata, table, streams, str(path)


# Input validation
def check_cutoffs(inputs, field):
    """Require comparable contact cutoffs or neighborhood radii."""
    values = []
    for metadata, _, _, path in inputs:
        value = metadata.get(field)
        if value is None or not np.isfinite(value) or value <= 0:
            raise ValueError(f'{path}: missing finite positive {field}')
        values.append(value)
    if values and not np.allclose(values, values[0], rtol=0, atol=1e-12):
        raise ValueError(f'Cannot compare CSVs with different {field} values')


# Workflow and output
def finish(p, run):
    """Report invalid inputs without a traceback."""
    try:
        run(p.parse_args())
    except (ValueError, OSError, KeyError, TypeError) as exc:
        p.exit(2, f'error: {exc}\n')
