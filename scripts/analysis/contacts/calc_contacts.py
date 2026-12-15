"""Measure replica membrane attachment, residue–lipid contacts, lipid neighborhoods and
atomistic chemical interactions. Write selected frame-level CSVs and chemical-event
count CSVs under contacts/."""

import csv
import heapq
import json
from contextlib import ExitStack
from pathlib import Path
import re
import shutil
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

import MDAnalysis as mda
from MDAnalysis.lib.distances import capped_distance, calc_angles
from MDAnalysis.analysis.leaflet import LeafletFinder

import numpy as np
import pandas as pd

for directory in Path(__file__).resolve().parents:
    if (directory / "analysis_helpers.py").is_file():
        sys.path.insert(0, str(directory))
        break
else:
    raise RuntimeError("Cannot find analysis_helpers.py above this script")

from analysis_helpers import (calculation_parser, find_system_dirs, replica_directories,
                              safe_output_path, system_names, time_metadata, write_csv)
from project_paths import ANALYSIS_ROOT
from analysis.contacts.interaction_counts import COUNT_FILES, count_metadata

# Analysis definitions
LIPIDS = {'AA': 'POPC POPE SAPI2 SAPI DOPS CHL1',
          'CG': 'POPC POPE SAP6 SAPI DOPS CHOL'}
# Selected chemical modules also export numeric COUNT_FILES during this same pass.
FILES = {'attachment': 'membrane_contact.csv', 'contacts': 'residue_lipid_contacts.csv',
         'neighborhood': 'lipid_neighborhood.csv', 'hbonds': 'hydrogen_bonds.csv',
         'charged': 'charged_contacts.csv'}
SCHEMAS = {
    'contacts': ['peptide_resindex', 'lipid_resindex', 'region', 'min_distance_nm'],
    'hbonds': ['donor_index', 'hydrogen_index', 'acceptor_index', 'peptide_resindex',
               'lipid_resindex', 'distance_nm', 'angle_deg'],
    'charged': ['peptide_resindex', 'peptide_group', 'lipid_resindex',
                'lipid_group', 'peptide_atom_indices', 'lipid_atom_indices', 'distance_nm'],
}
CHARGED_GROUPS = {
    'peptide': [
        {'resname': "ASP", 'name': "carboxylate", 'atoms': ["OD1", "OD2"], 'charge_sign': -1},
        {'resname': "LYS", 'name': "amine", 'atoms': ["NZ"], 'charge_sign': +1},
        {'resname': "GLU", 'name': "carboxylate", 'atoms': ["OE1", "OE2"], 'charge_sign': -1},
        {'resname': "ARG", 'name': "amine", 'atoms': ["NE", "NH1", "NH2"], 'charge_sign': +1},
    ],
    'lipid': [
        {'resname': "POPC", 'name': "phosphate", 'atoms': ["P", "O11", "O12", "O13", "O14"], 'charge_sign': -1},
        {'resname': "POPC", 'name': "amine", 'atoms': ["N", "C12", "C13", "C14", "C15"], 'charge_sign': +1},

        {'resname': "POPE", 'name': "phosphate", 'atoms': ["P", "O11", "O12", "O13", "O14"], 'charge_sign': -1},
        {'resname': "POPE", 'name': "amine", 'atoms': ["N"], 'charge_sign': +1},

        {'resname': "DOPS", 'name': "phosphate", 'atoms': ["P", "O11", "O12", "O13", "O14"], 'charge_sign': -1},
        {'resname': "DOPS", 'name': "amine", 'atoms': ["N"], 'charge_sign': +1},
        {'resname': "DOPS", 'name': "carboxylate", 'atoms': ["C13", "O13A", "O13B"], 'charge_sign': -1},

        {'resname': "SAPI2", 'name': "phosphate", 'atoms': ["P", "O11", "O12", "O13", "O14"], 'charge_sign': -1},
        {'resname': "SAPI2", 'name': "phosphate", 'atoms': ["P5", "O5", "OP52", "OP53", "OP54"], 'charge_sign': -1},

        {'resname': "SAPI", 'name': "phosphate", 'atoms': ["P", "O11", "O12", "O13", "O14"], 'charge_sign': -1},
    ]
}
LIPID_HBOND_ATOMS = {
    'POPC': {'donors': [], 'acceptors': ['O21', 'O22', 'O31', 'O32',        # carbonyl ester oxygens
                                         "O11", "O12", "O13", "O14"]        # phosphate oxygens
    },
    'POPE': {'donors': ["N"], 'acceptors': ['O21', 'O22', 'O31', 'O32',     # carbonyl ester oxygens
                                            "O11", "O12", "O13", "O14"]     # phosphate oxygens
    },
    'DOPS': {'donors': ["N"], 'acceptors': ['O21', 'O22', 'O31', 'O32',     # carbonyl ester oxygens
                                            "O11", "O12", "O13", "O14",     # phosphate oxygens
                                            "O13A", "O13B"]                 # carboxylate oxygens
    },
    'SAPI2': {'donors': ["OP42", "O2", "O3", "O6"],        # protonated phosphate oxygen, ring hydroxyl oxygens
               'acceptors': ['O21', 'O22', 'O31', 'O32',    # carbonyl ester oxygens
                             "O11", "O12", "O13", "O14",    # phosphate oxygens
                             "O4", "OP43", "OP44",          # oxygens from protonated phosphate
                             "O5", "OP52", "OP53", "OP54"]  # phosphate oxygens
    },
    'SAPI': {'donors': ["O2", "O3", "O4", "O5", "O6"],    # ring hydroxyl oxygens
             'acceptors': ['O21', 'O22', 'O31', 'O32',    # carbonyl ester oxygens
                           "O11", "O12", "O13", "O14"]    # phosphate oxygens
    },
    'CHL1': {'donors': ["O3"], 'acceptors': []
    },
}
BACKBONE_HBOND_ATOMS = {
    "donors": ["N"],
    "acceptors": ["O"],
}
# Verified against all six CHARMM36m protein+membrane plasma_membrane_toppar ITPs.
# MET SD is a sulfur acceptor; the configured geometric cutoff also applies to it.
SIDECHAIN_HBOND_ATOMS = {
    "ALA": {"donors": [], "acceptors": []},
    "ARG": {"donors": ["NE", "NH1", "NH2"], "acceptors": []},
    "ASN": {"donors": ["ND2"], "acceptors": ["OD1"]},
    "ASP": {"donors": [], "acceptors": ["OD1", "OD2"]},
    "GLN": {"donors": ["NE2"], "acceptors": ["OE1"]},
    "GLY": {"donors": [], "acceptors": []},
    "HSD": {"donors": ["ND1"], "acceptors": ["NE2"]},
    "ILE": {"donors": [], "acceptors": []},
    "LEU": {"donors": [], "acceptors": []},
    "LYS": {"donors": ["NZ"], "acceptors": []},
    "GLU": {"donors": [], "acceptors": ["OE1", "OE2"]},
    "MET": {"donors": [], "acceptors": ["SD"]},
    "PHE": {"donors": [], "acceptors": []},
    "SER": {"donors": ["OG"], "acceptors": ["OG"]},
    "THR": {"donors": ["OG1"], "acceptors": ["OG1"]},
    "VAL": {"donors": [], "acceptors": []},
}
# Exclude the C-terminal hydroxyl donor by analysis choice; retain OT1 as acceptor.
CTER_HBOND_ATOMS = {"donors": [], "acceptors": ["OT1"]}
NTER_CHARGED_GROUP = {'resid': 1, 'name': 'n_terminus', 'atoms': ['N'], 'charge_sign': +1}

# Command-line configuration
def parser():
    """Return the shared calculation parser with contact-specific options."""
    p = calculation_parser(__doc__)
    p._option_string_actions['--equilibration-time'].help = 'Absolute time cutoff in ns (inclusive)'
    p.add_argument('--resolution', choices=['AA', 'CG'], required=True)
    p.add_argument('--analyses', nargs='+', choices=FILES.keys(), default=FILES.keys())
    p.add_argument('--lower-cutoff', type=float, default=0.4, help="Association and direct residue-contact cutoff in nm.")
    p.add_argument('--upper-cutoff', type=float, default=None, help="Attachment dissociation cutoff in nm; defaults to lower cutoff.")
    p.add_argument('--neighborhood-radius', type=float, default=1.2, help="Selected-leaflet 3D periodic neighborhood radius in nm.")
    p.add_argument('--hbond-distance', type=float, default=0.35, help="Donor–acceptor cutoff in nm.")
    p.add_argument('--hbond-angle', type=float, default=150., help="Minimum donor–hydrogen–acceptor angle in degrees.")
    p.add_argument('--charged-cutoff', type=float, default=0.4, help="Opposite-charge group minimum-distance cutoff in nm.")
    return p


# Input validation
def validate_args(args):
    """Validate module requirements before opening trajectories or writing results."""
    args.analyses = list(dict.fromkeys(args.analyses))
    for name in ('lower_cutoff', 'neighborhood_radius', 'hbond_distance'):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(f'{name} must be positive and finite')
    if args.step < 1 or not np.isfinite(args.equilibration_time) or args.equilibration_time < 0:
        raise ValueError('Require positive step and finite nonnegative equilibration time')
    if not np.isfinite(args.hbond_angle) or not 0 < args.hbond_angle < 180:
        raise ValueError('Require 0 < hbond-angle < 180 degrees')
    if 'attachment' in args.analyses:
        if args.upper_cutoff is None:
            args.upper_cutoff = args.lower_cutoff
            print('No upper cutoff was provided. Lower cutoff will be applied for both attachment and detachment')
        if not np.isfinite(args.upper_cutoff) or args.upper_cutoff < args.lower_cutoff:
            raise ValueError('Attachment requires upper-cutoff >= lower-cutoff')
    if args.resolution == 'CG' and set(args.analyses) & {'neighborhood', 'hbonds', 'charged'}: # CG system and AA analysis methods aren't compatible
        raise ValueError('Neighborhood, hbonds and charged are AA-only')
    if 'hbonds' in args.analyses and not (SIDECHAIN_HBOND_ATOMS and LIPID_HBOND_ATOMS):
        raise ValueError('Hydrogen-bond atoms are placeholders; fill peptide and lipid dictionaries')
    if 'charged' in args.analyses:
        if not all(CHARGED_GROUPS.values()):
            raise ValueError('Charged groups are placeholders; fill CHARGED_GROUPS before using charged')
        if args.charged_cutoff is None or not np.isfinite(args.charged_cutoff) or args.charged_cutoff <= 0:
            raise ValueError('Charged analysis requires a positive --charged-cutoff')


def validate_box(dimensions):
    """Return validated rectangular box dimensions in Å."""
    box = np.asarray(dimensions, dtype=float)       # box = [l, b, h, angle, angle, angle]
    if box.shape != (6,) or not np.isfinite(box).all() or np.any(box[:3] <= 0):
        raise ValueError('A finite positive periodic box is required in every frame')
    if not np.allclose(box[3:], 90., atol=1e-4):
        raise ValueError('This workflow requires a rectangular box')
    return box


# Selections and data preparation
def select_atoms(universe, resolution):
    """Return full peptide/lipid selections and their heavy-atom contact subsets."""
    peptide = universe.select_atoms('protein' if resolution == 'AA' else 'not resname POPC POPE SAPI SAP6 DOPS CHOL')
    lipids = universe.select_atoms('resname ' + LIPIDS[resolution])
    print(f"{len(lipids.residues)} lipid molecules and {len(peptide.residues)} peptide residues selected.")

    heavy = 'not name H* [0-9]H*' if resolution == 'AA' else 'all'
    p, l = peptide.select_atoms(heavy), lipids.select_atoms(heavy)

    if not len(p) or not len(l) or np.intersect1d(peptide.indices, lipids.indices).size:
        raise ValueError('Require nonempty, disjoint peptide and lipid selections')
    return peptide, lipids, p, l


def lipid_region(atom, resolution):
    """Assign headgroup or acyl_chain using the configured lipid atom names."""
    name = atom.name
    if atom.resname in {'CHL1', 'CHOL'}:
        return 'headgroup' if name in {'O3', 'ROH'} else 'acyl_chain'
    if resolution == 'CG':
        if name in {'GL1', 'GL2'}:
            return 'acyl_chain'
        return 'acyl_chain' if re.fullmatch(r'[CD]\d+[AB]', name) else 'headgroup'
    if name in {'C1', 'C2', 'C3'}:
        return 'acyl_chain'
    return 'acyl_chain' if re.fullmatch(r'C[23]\d+', name) or name in {'O21', 'O22', 'O31', 'O32'} else 'headgroup'


# Geometry and calculations
def residue_contacts(peptide, lipids, regions, pairs, distances, cutoff):
    """Collapse atom contacts to unique residue–lipid–region minimum distances."""
    records = {}
    for (i, j), distance in zip(pairs, distances):
        if distance <= cutoff:
            key = (int(peptide.resindices[i]), int(lipids.resindices[j]), str(regions[j]))
            records[key] = min(records.get(key, np.inf), float(distance / 10))
    return [[*key, value] for key, value in sorted(records.items())]


# Input validation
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


# Selections and data preparation
def hbond_atoms(scope, role, peptide=False):
    """Resolve residue-specific atom names, rejecting missing definitions or atoms."""
    indices = []
    for residue in scope.residues:
        definitions = SIDECHAIN_HBOND_ATOMS if peptide else LIPID_HBOND_ATOMS
        definition = definitions.get(residue.resname)
        if definition is None or role not in definition:
            raise ValueError(f'Missing HBOND_ATOMS {role} definition for {residue.resname}')
        names = definition[role]
        if not isinstance(names, list) or any(not isinstance(n, str) or not n for n in names):
            raise ValueError(f'HBOND_ATOMS {residue.resname}/{role} must be a list of atom names')
        atoms = scope[scope.resindices == residue.ix]
        if peptide:
            names = list(names) + list(BACKBONE_HBOND_ATOMS[role])
            if {'OT1', 'OT2'} <= set(atoms.names):
                if 'HT2B' not in atoms.names:
                    raise ValueError('Expected protonated C-terminus OT2–HT2B; verify topology')
                names = [n for n in names if n != 'O'] + CTER_HBOND_ATOMS[role]
        selected = atoms[np.isin(atoms.names, names)]
        if set(selected.names) != set(names):
            raise ValueError(f'Missing {role} atoms in {residue}')
        indices.extend(selected.indices)
    return scope.universe.atoms[np.asarray(indices, dtype=int)]


def prepare_hbonds(universe, peptide, lipids, box):
    """Build explicit acceptors and fixed donor–H pairs using bonds or unique covalent proximity."""
    scope = peptide + lipids
    donors = hbond_atoms(peptide, 'donors', peptide=True) + hbond_atoms(lipids, 'donors')
    acceptors = hbond_atoms(peptide, 'acceptors', peptide=True) + hbond_atoms(lipids, 'acceptors')
    hydrogens = scope.select_atoms('name H* [0-9]H*')
    if np.intersect1d(donors.indices, hydrogens.indices).size:
        raise ValueError('Donor definitions must contain heavy atoms, not hydrogens')
    if not len(donors) or not len(acceptors) or not len(hydrogens):
        raise ValueError('Hbonds requires nonempty donors, acceptors and explicit hydrogens')
    try:
        bonds = universe.bonds.indices
    except mda.exceptions.NoDataError:
        bonds = None
    if bonds is not None:
        # global universe indices for donors and hydrogens (unique)
        ds, hs = set(donors.indices), set(hydrogens.indices)
        pairs = [(int(d), int(h)) for a, b in bonds for d, h in ((a, b), (b, a)) if d in ds and h in hs]
    else:
        nearby = capped_distance(donors.positions, hydrogens.positions, max_cutoff=1.2,
                                 box=box, return_distances=False)
        pairs = [(int(donors.indices[d]), int(hydrogens.indices[h])) for d, h in nearby
                 if donors.resindices[d] == hydrogens.resindices[h]]
    if not pairs or len({h for _, h in pairs}) != len(pairs):
        raise ValueError('Missing or ambiguous donor–hydrogen connectivity; check selections/topology')
    if set(donors.indices) != {d for d, _ in pairs}:
        raise ValueError('Every selected donor must have an explicit bonded hydrogen')
    d, h = np.array(pairs).T
    return universe.atoms[d], universe.atoms[h], acceptors


# Geometry and calculations
def hydrogen_bonds(groups, peptide_ids, args, box):
    """Return cross peptide–lipid D–H–A observations satisfying distance and angle criteria."""
    donors, hydrogens, acceptors = groups
    pairs, distances = capped_distance(donors.positions, acceptors.positions,
                                      max_cutoff=args.hbond_distance * 10, box=box)
    records = []
    if not len(pairs):
        return records
    di, ai = pairs.T    # pairs = [[dx, ax], [dy, ay], [dz, az]] --> pairs.T = [dx, dy, dz], [ax, ay, az]
    angles = np.degrees(calc_angles(donors.positions[di], hydrogens.positions[di],
                                   acceptors.positions[ai], box=box))
    for (d, a), distance, angle in zip(pairs, distances, angles):
        donor, acceptor = donors[d], acceptors[a]   # get atoms with positions d, a from respective groups
        dp, ap = donor.resindex in peptide_ids, acceptor.resindex in peptide_ids    # check which belongs to peptide
        if dp != ap and np.isfinite(angle) and angle >= args.hbond_angle:
            pr, lr = (donor.resindex, acceptor.resindex) if dp else (acceptor.resindex, donor.resindex) # first peptide res then lipid
            records.append([int(donor.index), int(hydrogens[d].index), int(acceptor.index),
                            int(pr), int(lr), float(distance / 10), float(angle)])
    return records


# Selections and data preparation
def prepare_charged(peptide, lipids):
    """Resolve configured charged groups to atom groups and validate their definitions."""
    result = []
    for side, atoms in [('peptide', peptide), ('lipid', lipids)]:
        groups = []
        for definition in CHARGED_GROUPS[side]:
            if not definition['atoms'] or definition.get('charge_sign') not in (-1, 1):
                raise ValueError('Charged definitions need atom names and charge_sign +1/-1')
            for residue in atoms.residues:
                if residue.resname == definition['resname']:
                    group = residue.atoms.select_atoms('name ' + ' '.join(definition['atoms']))
                    if set(group.names) != set(definition['atoms']):
                        raise ValueError(f'Missing charged atoms in {residue}')
                    groups.append((residue.ix, definition['name'], definition['charge_sign'], group))
        result.append(groups)
    terminal = peptide[peptide.resids == NTER_CHARGED_GROUP['resid']]
    nitrogen = terminal[terminal.names == 'N']
    if len(terminal.residues) != 1 or len(nitrogen) != 1:
        raise ValueError('Require exactly one peptide residue 1 with terminal atom N')
    result[0].append((int(nitrogen.resindices[0]), NTER_CHARGED_GROUP['name'],
                      NTER_CHARGED_GROUP['charge_sign'], nitrogen))
    return result


# Geometry and calculations
def charged_contacts(groups, cutoff, box):
    """Return opposite-charge residue/group pairs within the configured minimum distance."""
    records = []
    for pr, pn, ps, pg in groups[0]:
        for lr, ln, ls, lg in groups[1]:
            if ps * ls < 0:
                _, distances = capped_distance(pg.positions, lg.positions, max_cutoff=cutoff * 10, box=box)
                if len(distances):
                    # Save members so later summaries can recover the exact group.
                    records.append([int(pr), pn, int(lr), ln,
                                    pg.indices.tolist(), lg.indices.tolist(),
                                    float(distances.min() / 10)])
    return records


# Output paths and provenance
def identity_metadata(peptide, lipids):
    """Return residue labels keyed by unique zero-based topology residue indices."""
    return {str(r.ix): [int(r.resid), r.resname] for r in (peptide + lipids).residues}


# Geometry and calculations
def calculate_replica(universe, args, writers, count_writers=None):
    """Traverse once, writing retained observations to spool files; return concise provenance."""
    peptide, lipids, p, l = select_atoms(universe, args.resolution)
    regions = np.array([lipid_region(a, args.resolution) for a in l])
    peptide_ids = set(peptide.resindices)
    bound, upper, hb, charged = True, None, None, None
    first, last, count, previous_time = None, None, 0, None
    contact_start, contact_end = None, None
    previous_neighborhood_empty = True
    for ts in universe.trajectory:
        box = validate_box(ts.dimensions)
        time = float(ts.time / 1000)
        if not np.isfinite(time) or (previous_time is not None and time <= previous_time):
            raise ValueError('Trajectory timestamps must be finite and strictly increasing')
        previous_time = time
        retained = ts.frame % args.step == 0 and time >= args.equilibration_time
        pairs, distances = np.empty((0, 2), dtype=int), np.empty(0)
        if 'attachment' in writers or (retained and 'contacts' in writers):
            radius = args.upper_cutoff if 'attachment' in writers and bound else args.lower_cutoff
            pairs, distances = capped_distance(p.positions, l.positions, max_cutoff=radius * 10, box=box)
            if 'attachment' in writers:
                bound = bool(len(pairs))
        if not retained:
            continue
        if first is None:
            first = time
        last, count = time, count + 1
        values = {}
        if 'attachment' in writers:
            values['attachment'] = int(bound)
            if bound:
                if contact_start is None:
                    contact_start = time
                contact_end = time
            elif contact_start is not None:
                print(f'{contact_start:g} ns - {contact_end:g} ns')
                contact_start = None
        if 'contacts' in writers:
            values['contacts'] = residue_contacts(p, l, regions, pairs, distances, args.lower_cutoff * 10)
        if 'neighborhood' in writers:
            if upper is None or previous_neighborhood_empty:
                upper = closest_leaflet(p.select_atoms('backbone'), l)
            values['neighborhood'] = neighborhood_counts(p, upper, args.neighborhood_radius, box)
            previous_neighborhood_empty = not any(values['neighborhood'].values())
        if 'hbonds' in writers:
            if hb is None:
                hb = prepare_hbonds(universe, peptide, lipids, box)
            values['hbonds'] = hydrogen_bonds(hb, peptide_ids, args, box)
        if 'charged' in writers:
            if charged is None:
                charged = prepare_charged(peptide, lipids)
            values['charged'] = charged_contacts(charged, args.charged_cutoff, box)
        for name, value in values.items():
            cell = value if name == 'attachment' else json.dumps(value, separators=(',', ':'), allow_nan=False)
            writers[name].writerow([int(ts.frame), time, cell])
            if count_writers and name in count_writers:
                count_writers[name].writerow([int(ts.frame), time, len(value)])
    if contact_start is not None:
        print(f'{contact_start:g} ns - {contact_end:g} ns')
    details = time_metadata([first, last]) if count else {'n_frames': 0}
    details['n_frames'] = count
    details['residues'] = identity_metadata(peptide, lipids)
    return details


# File output
def merge_spools(paths, destination, metadata):
    """Stream an outer join on exact frame/time keys, leaving absent replica samples empty."""
    names = list(paths)
    write_csv(destination, metadata, pd.DataFrame(columns=['frame', 'time_ns', *names]))
    with ExitStack() as stack:
        readers = [csv.reader(stack.enter_context(path.open(newline=''))) for path in paths.values()]
        out = csv.writer(stack.enter_context(destination.open('a', newline='')))
        heap = []
        for i, reader in enumerate(readers):
            row = next(reader, None)
            if row:
                heapq.heappush(heap, (int(row[0]), float(row[1]), i, row[2]))
        while heap:
            key = heap[0][:2]
            cells = [''] * len(names)
            while heap and heap[0][:2] == key:
                _, _, i, value = heapq.heappop(heap)
                cells[i] = value
                row = next(readers[i], None)
                if row:
                    heapq.heappush(heap, (int(row[0]), float(row[1]), i, row[2]))
            out.writerow([*key, *cells])


# Output paths and provenance
def output_metadata(args, system, replicas, name):
    """Return sampling, identity and module definitions needed to interpret each CSV."""
    metadata = {'system_names': list(system_names(system, 'protein+membrane')),
                'resolution': args.resolution, 'equilibration_time_ns': args.equilibration_time,
                'step': args.step, 'replicas': replicas,
                'inputs': {'structure': str(args.gro), 'trajectory': str(args.xtc)}}
    if name == 'attachment':
        metadata.update(association_cutoff_nm=args.lower_cutoff, dissociation_cutoff_nm=args.upper_cutoff,
                        initial_state='bound', definition='Periodic heavy-atom/bead minimum; all-frame hysteresis')
        metadata['replicas'] = {r: {k: v for k, v in d.items() if k != 'residues'} for r, d in replicas.items()}
    else:
        metadata.update(cell_encoding='JSON; empty cell = missing frame; [] = no events',
                        identity='Zero-based topology indices, local to each replica; residue labels = [resid,resname]')
        if name in SCHEMAS:
            metadata['event_fields'] = SCHEMAS[name]
    if name == 'contacts':
        metadata.update(cutoff_nm=args.lower_cutoff,
                        regions='headgroup or acyl_chain; acyl_chain includes carbonyl C/O, AA C1/C2/C3, CG GL1/GL2, and cholesterol except O3/ROH')
    if name == 'neighborhood':
        metadata.update(radius_nm=args.neighborhood_radius,
                        definition='Unique lipid counts by species; closest leaflet selected at first retained frame and after an all-zero neighborhood; periodic 3D heavy-atom minimum',
                        leaflet_definition='LeafletFinder P/cholesterol O3, 15 Å, periodic; two largest components, >=95% coverage; closest mass-weighted headgroup z to backbone COM z; absolute z difference without periodic wrapping',
                        cell_encoding='JSON species:count; empty cell = missing frame')
    if name == 'hbonds':
        metadata.update(hbond_atoms={'sidechain': SIDECHAIN_HBOND_ATOMS, 'backbone': BACKBONE_HBOND_ATOMS,
                                     'protonated_c_terminus': CTER_HBOND_ATOMS, 'lipid': LIPID_HBOND_ATOMS},
                        donor_acceptor_cutoff_nm=args.hbond_distance, min_DHA_angle_deg=args.hbond_angle,
                        donor_hydrogen_pairing='Topology bonds when present, otherwise unique same-residue distance <= 0.12 nm at first retained frame')
    if name == 'charged':
        metadata.update(cutoff_nm=args.charged_cutoff, groups=CHARGED_GROUPS,
                        n_terminus=NTER_CHARGED_GROUP)
    return metadata


# Workflow and output
def run(args):
    """Calculate single/batch systems and publish combined replica CSVs after successful processing."""
    validate_args(args)
    required = [args.gro, args.xtc]
    systems = find_system_dirs(args.input_dir, args.parent_dir, required, 'protein+membrane')
    if any(not system.is_relative_to(ANALYSIS_ROOT.resolve()) for system in systems):
        raise ValueError('Contact inputs must be under the analysis/ directory')
    for system in systems:
        destination = safe_output_path(system / 'contacts')
        # Refuse all protected input locations before creating temporary or output files.
        safe_output_path(system)
        with TemporaryDirectory(prefix='contact-analysis-') as tmp:
            root, replicas = Path(tmp), {}
            spools = {name: {} for name in args.analyses}
            count_spools = {name: {} for name in args.analyses if name in COUNT_FILES}
            for replica in replica_directories(system, required):
                print(f'\n{system.parent.name}/{system.name}/{replica.name}')
                with ExitStack() as stack:
                    writers = {}
                    count_writers = {}
                    for name in args.analyses:
                        path = root / f'{replica.name}_{name}.csv'
                        spools[name][replica.name] = path
                        writers[name] = csv.writer(stack.enter_context(path.open('w', newline='')))
                        if name in count_spools:
                            count_path = root / f'{replica.name}_{name}_counts.csv'
                            count_spools[name][replica.name] = count_path
                            count_writers[name] = csv.writer(stack.enter_context(count_path.open('w', newline='')))
                    universe = mda.Universe(replica / args.gro, replica / args.xtc)
                    try:
                        replicas[replica.name] = calculate_replica(universe, args, writers, count_writers)
                    finally:
                        universe.trajectory.close()
            for name in args.analyses:
                staged = root / FILES[name]
                merge_spools(spools[name], staged, output_metadata(args, system, replicas, name))
            destination.mkdir(parents=True, exist_ok=True)
            for name in args.analyses:
                target = safe_output_path(destination / FILES[name])
                # Copy through a destination-local temporary file for atomic replacement.
                with NamedTemporaryFile(dir=destination, delete=False) as handle:
                    temp_path = Path(handle.name)
                try:
                    shutil.copyfile(root / FILES[name], temp_path)
                    temp_path.replace(target)
                finally:
                    temp_path.unlink(missing_ok=True)
                print(f'CSV saved to: {target}')
            for name, paths in count_spools.items():
                metadata = count_metadata(output_metadata(args, system, replicas, name),
                                          name, destination / FILES[name])
                staged = root / COUNT_FILES[name]
                merge_spools(paths, staged, metadata)
                target = safe_output_path(destination / COUNT_FILES[name])
                with NamedTemporaryFile(dir=destination, delete=False) as handle:
                    temp_path = Path(handle.name)
                try:
                    shutil.copyfile(staged, temp_path)
                    temp_path.replace(target)
                finally:
                    temp_path.unlink(missing_ok=True)
                print(f'CSV saved to: {target}')


def main():
    """Run the CLI and report input/analysis errors without a traceback."""
    p = parser()
    try:
        run(p.parse_args())
    except (ValueError, OSError, RuntimeError, mda.exceptions.NoDataError) as exc:
        p.exit(2, f'error: {exc}\n')


if __name__ == '__main__':
    main()
