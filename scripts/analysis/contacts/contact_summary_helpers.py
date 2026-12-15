"""Provide input discovery, validation, provenance and output paths for saved contact
analyses. This helper module does not write result files."""

import argparse
import os
from pathlib import Path
import re
import sys

import numpy as np

for directory in Path(__file__).resolve().parents:
    if (directory / 'analysis_helpers.py').is_file():
        sys.path.insert(0, str(directory))
        break

from analysis_helpers import (find_system_dirs, read_csv, resolve_input,
                              safe_output_path, system_names, time_metadata, uniform_spacing)
from project_paths import ANALYSIS_ROOT, PRETTY_NAMES


# Command-line configuration
def parser(description):
    """Build a parser for one system or one/more analysis batch roots."""
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--input-dir', type=Path, help='Protein/membrane system directory')
    group.add_argument('--parent-dir', type=Path, nargs='+',
                       help='Legacy roots containing protein/membrane directly; prefer --aa-dir and/or --cg-dir')
    p.add_argument('--aa-dir', type=Path, help='AA root containing protein/membrane directly')
    p.add_argument('--cg-dir', type=Path, help='CG root containing protein/membrane directly (e.g. beta_martini3007)')
    return p


# Data reading and input discovery
def discover(args, filename):
    """Find saved inputs exactly at root/protein/membrane/contacts/ in batch mode."""
    explicit = [(r, getattr(args, key, None)) for r, key in [('AA', 'aa_dir'), ('CG', 'cg_dir')]]
    explicit = [(r, resolve_input(p)) for r, p in explicit if p is not None]
    if explicit and (args.input_dir or args.parent_dir):
        raise ValueError('Use --input-dir, --parent-dir, or --aa-dir/--cg-dir, not a mixture')
    if not explicit and not (args.input_dir or args.parent_dir):
        raise ValueError('Supply --input-dir or --aa-dir and/or --cg-dir')
    roots = [p for _, p in explicit] or [resolve_input(p) for p in (args.parent_dir or [args.input_dir])]
    if len(roots) > 1 and any(a.is_relative_to(b) for a in roots for b in roots if a != b):
        raise ValueError('Batch roots must not overlap')
    if len(set(roots)) != len(roots):
        raise ValueError('Batch roots must be distinct')
    for root in roots:
        if not root.is_dir() or not root.is_relative_to(ANALYSIS_ROOT.resolve()):
            raise ValueError(f'Input must be an existing directory under analysis/: {root}')
    if args.input_dir:
        candidates = roots
    else:
        candidates = sorted({p.parent.parent for root in roots
                             for p in root.glob(f'*/*/contacts/{filename}') if p.is_file()})
    if not candidates:
        raise ValueError(f'No contacts/{filename} files found')
    systems = []
    for candidate in candidates:
        if not (candidate / 'contacts').resolve().is_relative_to(ANALYSIS_ROOT.resolve()):
            raise ValueError(f'Contact directory resolves outside analysis/: {candidate}')
        systems.extend(find_system_dirs(candidate, None, [f'contacts/{filename}'],
                                        'protein+membrane', replica_files=False))
        for resolution, root in explicit:
            if candidate.is_relative_to(root):
                metadata, _ = read_csv(candidate / 'contacts' / filename, nrows=0)
                if metadata.get('resolution') != resolution:
                    raise ValueError(f'{candidate}: does not match --{resolution.lower()}-dir')
    return systems, roots


# Geometry and calculations
def comparison_destination(args, roots, systems, resolution=None):
    """Route mixed-resolution comparisons globally and single-resolution ones to their root."""
    if resolution is None:
        return comparison_dir(ANALYSIS_ROOT)
    explicit = getattr(args, f'{resolution.lower()}_dir', None)
    if explicit:
        return comparison_dir(resolve_input(explicit))
    # The CG version directory is the comparison boundary even with a broader legacy root.
    version_roots = {parent for system in systems for parent in system.parents
                     if parent.name == 'beta_martini3007'}
    if resolution == 'CG' and version_roots:
        if len(version_roots) != 1:
            raise ValueError('Select one CG version root with --cg-dir')
        return comparison_dir(version_roots.pop())
    matching = [r for r in roots if any(s.is_relative_to(r) for s in systems)]
    if len(matching) == 1:
        root = matching[0]
        # A broad legacy root may contain both resolutions. Keep their outputs separate.
        children = [p for p in (root / 'AA', root / 'CG', root / 'CHARMM36m', root / 'Martini3')
                    if all(s.is_relative_to(p) for s in systems)]
        return comparison_dir(children[0] if children else root)
    return comparison_dir(Path(os.path.commonpath([str(s.parent) for s in systems])))


# Data reading and input discovery
def load(system, filename):
    """Read a contact CSV and validate identity, resolution and replica sampling."""
    path = system / 'contacts' / filename
    metadata, data = read_csv(path)
    if metadata.get('system_names') != list(system_names(system, 'protein+membrane')):
        raise ValueError(f'System metadata disagrees with path: {path}')
    if metadata.get('resolution') not in {'AA', 'CG'}:
        raise ValueError(f'Missing AA/CG resolution: {path}')
    replicas = sorted((c for c in data if re.fullmatch(r'R[1-9][0-9]*', c)),
                      key=lambda c: int(c[1:]))
    if not replicas or not {'frame', 'time_ns'} <= set(data):
        raise ValueError(f'Missing frame/time/replica columns: {path}')
    if data.duplicated(['frame', 'time_ns']).any():
        raise ValueError(f'Duplicate frame/time rows: {path}')
    spacing = []
    samples = {}
    for replica in replicas:
        part = data.loc[data[replica].notna(), ['frame', 'time_ns', replica]]
        times = part.time_ns.to_numpy(dtype=float)
        frames = part.frame.to_numpy(dtype=float)
        if (not np.isfinite(times).all() or not np.isfinite(frames).all()
                or np.any(frames < 0) or np.any(frames != np.floor(frames))
                or np.any(np.diff(frames) <= 0)):
            raise ValueError(f'Invalid frame/time axis in {path}, {replica}')
        if len(times) > 1:
            spacing.append(uniform_spacing(times))
        samples[replica] = time_metadata(times) if len(times) else {'n_frames': 0}
    if spacing and not np.allclose(spacing, spacing[0], rtol=1e-6, atol=1e-8):
        raise ValueError('Pooling requires equal saved time spacing across replicas')
    if not any(s['n_frames'] for s in samples.values()):
        raise ValueError(f'No sampled frames: {path}')
    provenance = {k: metadata[k] for k in ('resolution', 'equilibration_time_ns', 'step',
                  'cutoff_nm', 'radius_nm', 'association_cutoff_nm', 'dissociation_cutoff_nm')
                  if k in metadata}
    provenance.update(source=str(path.resolve().relative_to(ANALYSIS_ROOT.resolve())), replicas=samples)
    return metadata, data, replicas, provenance


# Output paths and provenance
def labels(system, metadata):
    """Return common identifying fields for summary rows."""
    protein, membrane = system_names(system, 'protein+membrane')
    return dict(protein=protein, membrane=membrane, resolution=metadata['resolution'])


def comparison_dir(root):
    """Return the conventional batch contact-comparison directory."""
    path = safe_output_path(root / 'comparisons' / 'contacts')
    if not path.is_relative_to(ANALYSIS_ROOT.resolve()):
        raise ValueError('Comparison directory resolves outside analysis/')
    return path


# Workflow and output
def finish(p, run):
    """Run a CLI with concise errors for invalid input or configuration."""
    try:
        run(p.parse_args())
    except (ValueError, OSError, KeyError, TypeError) as exc:
        p.exit(2, f'error: {exc}\n')
