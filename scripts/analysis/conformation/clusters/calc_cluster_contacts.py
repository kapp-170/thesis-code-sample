"""Measure atomistic residue contacts and lipid neighborhoods for straight and bent cluster
frames in one trajectory pass. Write contact CSVs beneath each conformation directory."""
import argparse
import json
from pathlib import Path

import MDAnalysis as mda
from MDAnalysis.analysis.leaflet import LeafletFinder
from MDAnalysis.lib.distances import capped_distance
import numpy as np
import pandas as pd

import cluster_contacts_helpers  # Set up the shared project imports.
from analysis_helpers import require_files, resolve_input, safe_output_path, write_csv
from analysis.contacts import calc_contacts as base
from filter_clusters import filter_clusters, add_replica_arguments, replica_frame_ranges, frame_replicas

FILES = {'contacts': 'residue_lipid_contacts.csv', 'neighborhood': 'lipid_neighborhood.csv'}


# Command-line configuration
def parser():
    """Use standard contact options plus explicit cluster assignments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir', type=Path, required=True, help='One protein/membrane directory')
    p.add_argument('--gro', type=Path, default=Path('R1/no_pbc_solv.gro'), help="")
    p.add_argument('--xtc', type=Path, default=Path('combined_replicas.xtc'), help="")
    p.add_argument('--ndx', type=Path, default=Path('conformation/cluster/cutoff_0.1/cluster_frames.ndx'), help="")
    p.add_argument('--n-clusters', '--n', dest='n', type=int, required=True, help="Clusters to analyse starting from 1")
    p.add_argument('--straight', type=int, nargs='+', required=True, help="Clusters with straight conformation")
    p.add_argument('--bent', type=int, nargs='+', required=True, help="Clusters with bent conformation")
    p.add_argument('--resolution', choices=['AA'], default='AA')
    p.add_argument('--analyses', nargs='+', choices=list(FILES.keys()), default=list(FILES.keys()))
    p.add_argument('--lower-cutoff', type=float, default=0.4, help='Residue-contact cutoff in nm')
    p.add_argument('--neighborhood-radius', type=float, default=1.2, help='Neighborhood radius in nm')
    add_replica_arguments(p)
    return p


# Input validation
def validate_args(args):
    """Validate only the requested calculations."""
    args.analyses = list(dict.fromkeys(args.analyses))
    if 'contacts' in args.analyses:
        if args.lower_cutoff is None or not np.isfinite(args.lower_cutoff) or args.lower_cutoff <= 0:
            raise ValueError('--lower-cutoff must be finite and positive for contacts')
    if 'neighborhood' in args.analyses:
        if not np.isfinite(args.neighborhood_radius) or args.neighborhood_radius <= 0:
            raise ValueError('--neighborhood-radius must be finite and positive')
    for path in (args.gro, args.xtc, args.ndx):
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('--gro, --xtc and --ndx must be relative to --input-dir')


def validate_box(dimensions):
    """Return validated rectangular box dimensions in Å."""
    box = np.asarray(dimensions, dtype=float)       # box = [l, b, h, angle, angle, angle]
    if box.shape != (6,) or not np.isfinite(box).all() or np.any(box[:3] <= 0):
        raise ValueError('A finite positive periodic box is required in every frame')
    if not np.allclose(box[3:], 90., atol=1e-4):
        raise ValueError('This workflow requires a rectangular box')
    return box


def check_membrane_xy(leaflets):
    """Check whether the membrane lies in the xy-plane: Require leaflet normals within 10 degrees of ±z. Returns None."""
    for group in leaflets:
        xyz = group.positions.astype(float)
        _, singular_values, axes = np.linalg.svd(xyz - xyz.mean(axis=0), full_matrices=False)
        if (len(singular_values) < 3 or singular_values[1] < 1e-8
                or singular_values[1] - singular_values[2] < 1e-8):
            raise ValueError("Cannot determine a membrane plane from the leaflet headgroups")
        angle = np.degrees(np.arccos(np.clip(abs(axes[-1, 2]), 0, 1)))
        if angle > 10:
            raise ValueError(
                f"Membrane is not aligned with the xy plane: leaflet normal is {angle:.1f}° "
                "from z (maximum 10°). Align the trajectory before calculating neighborhoods.")


# Geometry and calculations
def weights(group):
    """Return validated atomic-mass weights for leaflet center calculations."""
    try:
        w = np.asarray(group.masses, dtype=float)
    except Exception as exc:
        raise ValueError("Masses unavailable; supply a topology with valid masses") from exc
    if not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("Invalid masses; supply a topology with valid masses")
    return w


def closest_leaflet(backbone, lipids) -> mda.core.groups.AtomGroup:
    """Return the leaflet whose headgroup COM is closest in z to the backbone COM."""
    headgroups = lipids.select_atoms('(not resname CHL1 and name P) or (resname CHL1 and name O3)')
    if (not len(headgroups) or len(headgroups) != len(lipids.residues)
            or len(np.unique(headgroups.resindices)) != len(headgroups)):
        raise ValueError('Require exactly one P or cholesterol O3 marker per lipid')
    validate_box(lipids.universe.dimensions)
    finder = LeafletFinder(lipids.universe, headgroups, cutoff=15.0, pbc=True)
    groups = sorted(finder.groups(), key=len, reverse=True)
    coverage = sum(len(g) for g in groups[:2]) / len(headgroups)
    if len(groups) < 2 or coverage < 0.95 or len(groups[1]) < 0.2 * len(headgroups):
        raise ValueError(f"Cannot identify two substantial leaflets at 15 Å (component sizes: {[len(g) for g in groups]}). Check P/O3 markers and membrane geometry")

    # Leaflet membership
    leaflets = groups[:2]
    check_membrane_xy(leaflets)
    excluded_headgroups = len(headgroups) - sum(len(g) for g in leaflets)
    if excluded_headgroups:
        print(f"\nWarning: excluding {excluded_headgroups}/{len(headgroups)} headgroup atoms in small disconnected components")

    if not len(backbone):
        raise ValueError('Require peptide backbone atoms for leaflet selection')
    backbone_z = np.average(backbone.positions[:, 2], weights=weights(backbone))
    leaflet_z = [np.average(group.positions[:, 2], weights=weights(group))
                 for group in leaflets]
    # Compare raw z coordinates, without minimum-image wrapping.
    selected_markers = leaflets[int(np.argmin(np.abs(np.asarray(leaflet_z) - backbone_z)))]
    selected = lipids[np.isin(lipids.resindices, selected_markers.resindices)]
    print(f"Number of lipids in the selected leaflet: {len(selected.residues)}")
    if len(selected.residues) != 100:
        for species in sorted(set(lipids.resnames)):
            print(f"{species}: {np.count_nonzero(selected.residues.resnames == species)}")
    return selected


def neighborhood_counts(peptide, upper_leaflet, radius, box):
    """Count unique selected-leaflet lipids within radius of any peptide heavy atom."""
    pxyz, lxyz = peptide.positions.copy(), upper_leaflet.positions.copy()
    pairs = capped_distance(pxyz, lxyz, max_cutoff=radius * 10, box=box, return_distances=False)
    indices = np.unique(upper_leaflet.resindices[pairs[:, 1]]) if len(pairs) else np.array([], dtype=int)
    return {species: int(np.isin(upper_leaflet.residues[upper_leaflet.residues.resnames == species].resindices,
                                indices).sum()) for species in sorted(set(upper_leaflet.resnames))}


def calculate(u, args, selections):
    """Visit the selected-frame union once, retaining each conformation's leaflet state."""
    peptide, lipids, p, l = base.select_atoms(u, 'AA')
    regions = np.array([base.lipid_region(atom, 'AA') for atom in l])
    backbone = p.select_atoms('backbone')
    species = sorted(set(l.resnames))
    states = {name: {'leaflet': None, 'empty': True, 'segments': []} for name in selections}
    records = {name: {analysis: [] for analysis in args.analyses} for name in selections}
    owners = {}
    for name, frames in selections.items():
        for frame in frames:
            owners[int(frame)] = name

    for ts in u.trajectory[sorted(owners)]:
        frame = int(ts.frame)
        time_ns = float(ts.time) / 1000
        if not np.isfinite(time_ns):
            raise ValueError('Trajectory timestamps must be finite')
        box = validate_box(ts.dimensions)
        name = owners[frame]
        if 'contacts' in args.analyses:
            # All lipid heavy atoms contribute to residue contacts.
            cutoff = args.lower_cutoff * 10
            pairs, distances = capped_distance(p.positions, l.positions, max_cutoff=cutoff, box=box)
            events = base.residue_contacts(p, l, regions, pairs, distances, cutoff)
            cell = json.dumps(events, separators=(',', ':'), allow_nan=False)
            records[name]['contacts'].append((frame, time_ns, cell))
        if 'neighborhood' in args.analyses:
            state = states[name]
            # Preserve the current first-frame/previous-empty reselection rule.
            if state['leaflet'] is None or state['empty']:
                state['leaflet'] = closest_leaflet(backbone, l)
                state['segments'].append({'start_frame': frame, 'time_ns': time_ns})
            counts = neighborhood_counts(p, state['leaflet'], args.neighborhood_radius, box)
            counts = {lipid: counts.get(lipid, 0) for lipid in species}
            state['empty'] = not any(counts.values())
            cell = json.dumps(counts, separators=(',', ':'), allow_nan=False)
            records[name]['neighborhood'].append((frame, time_ns, cell))

    identities = base.identity_metadata(peptide, lipids)
    return records, states, identities


# Output paths and provenance
def output_metadata(args, name, records, state, identities, analysis):
    """Keep standard event schemas and identity dictionaries; label the combined stream."""
    metadata = {
        'script': Path(__file__).name, 'system_names': [args.input_dir.parent.name, args.input_dir.name],
        'resolution': 'AA', 'conformation': name,
        'replicas': {'cluster': {'n_frames': len(records), 'residues': identities}},
        'sample_stream': 'cluster is one combined selected-frame stream, not a physical replica',
        'inputs': {'structure': str(args.input_dir / args.gro), 'trajectory': str(args.input_dir / args.xtc)},
        'cluster_index': str(args.input_dir / args.ndx), 'n_clusters': args.n,
        'straight_clusters': args.straight, 'bent_clusters': args.bent,
        'frame_numbering': 'Zero-based combined-trajectory indices; original time_ns may reset',
        'frame_selection': 'Cluster membership only; no attachment/time/stride filtering',
        'identity': 'Zero-based topology residue indices; labels are [resid, resname]',
    }
    if analysis == 'contacts':
        metadata.update(event_fields=base.SCHEMAS['contacts'], cutoff_nm=args.lower_cutoff,
                        regions='headgroup or acyl_chain; same atom assignments as non-cluster contacts',
                        cell_encoding='JSON event lists; [] = no contacts; empty cell = missing sample')
    else:
        metadata.update(radius_nm=args.neighborhood_radius, segments=state['segments'],
                        definition='Unique selected-leaflet lipids within 3D periodic heavy-atom distance',
                        leaflet_definition='Closest raw headgroup COM z to whole-backbone COM z; P/O3 LeafletFinder 15 angstrom, periodic, >=95% coverage',
                        leaflet_resets='First selected frame or previous analyzed neighborhood all zero',
                        cell_encoding='JSON species:count; zeros are observed empty neighborhoods')
    if getattr(args, 'replica_ranges', None):
        metadata['replica_frame_ranges'] = args.replica_ranges
    return metadata


# Workflow and output
def run(args):
    """Calculate all requested data before writing the standard contact CSVs."""
    validate_args(args)
    args.input_dir = resolve_input(args.input_dir)
    require_files(args.input_dir, [args.gro, args.xtc, args.ndx])
    straight, bent = filter_clusters(args.input_dir, args.ndx, args.n, args.straight, args.bent)
    selections = {'straight': straight, 'bent': bent}
    destinations = {}
    for name, frames in selections.items():
        if not len(frames):
            raise ValueError(f'No frames selected for {name}')
        destinations[name] = safe_output_path(args.input_dir / 'conformation/cluster' / name / 'contacts')
    u = mda.Universe(args.input_dir / args.gro, args.input_dir / args.xtc)
    try:
        args.replica_ranges = replica_frame_ranges(args, args.input_dir, len(u.trajectory))
        if args.replica_ranges:
            for entry in args.replica_ranges:
                print(f"{entry['replica']}: combined frames [{entry['start_frame']}, {entry['stop_frame']})")
        records, states, identities = calculate(u, args, selections)
    finally:
        u.trajectory.close()
    for name in selections:
        for analysis in args.analyses:
            rows = records[name][analysis]
            metadata = output_metadata(args, name, rows, states[name], identities, analysis)
            table = pd.DataFrame(rows, columns=['frame', 'time_ns', 'cluster'])
            if args.replica_ranges:
                table['replica'] = frame_replicas(table.frame, args.replica_ranges)
            write_csv(destinations[name] / FILES[analysis], metadata, table)


def main():
    """Parse command-line arguments and run the workflow."""
    p = parser()
    try:
        run(p.parse_args())
    except (ValueError, OSError, KeyError, IndexError) as exc:
        p.exit(2, f'error: {exc}\n')


if __name__ == '__main__':
    main()
