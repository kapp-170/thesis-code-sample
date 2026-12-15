"""Measure helix insertion depth and orientation during sufficiently long membrane-bound
segments. Write an orientation.csv with geometry and provenance for each replica."""
# Imports
import sys
from copy import copy
import pandas as pd
from pathlib import Path

import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis.leaflet import LeafletFinder


# Project imports
for directory in Path(__file__).resolve().parents:
    if (directory / "project_paths.py").is_file():
        sys.path.insert(0, str(directory))
        break
else:
    raise RuntimeError("Cannot find project_paths.py above this script")

from analysis_helpers import (calculation_parser, replica_directories,
                              system_names, write_csv, find_system_dirs,
                              safe_output_path, time_metadata, read_csv)


CONSECUTIVE_FRAMES = 50  # number of consecutive frames which have to be a bound state in order to be considered for analysis


# Command-line configuration
def parser():
    """Build and return the command-line argument parser."""
    p = calculation_parser(__doc__)

    p.add_argument("--resolution", type=str.upper, choices=["AA", "CG"], default="AA")
    p.add_argument("--ref-resid", type=int,
                   help="Reference residue within the helix; required with --input-dir, prompted per protein with --parent-dir")
    p.add_argument("--resid", nargs=2, type=int, metavar=("FIRST", "LAST"),
                   help="Required with --input-dir; prompted per protein with --parent-dir")
    p.add_argument("--leaflet-cutoff", type=float, default=15.0,
                   help="LeafletFinder connectivity cutoff in Angstrom")
    p.add_argument("--min-leaflet-coverage", type=float, default=0.95,
                   help="Minimum fraction of headgroup atoms in the two largest components; 1 requires exactly two")
    p.add_argument("--center", choices=["mass", "geometry"], default="mass",
                   help="Weighting for helix insertion and leaflet centers; axis fit always uses equal weights")
    return p


# Geometry and calculations
def unit(v):
    """Normalize a nonzero vector and return its unit vector."""
    length = np.linalg.norm(v)
    if length < 1e-10:
        raise ValueError("Cannot normalize a zero-length vector")
    return v / length


def helix_axis(positions):
    """Return the equal-weight PCA axis oriented from the N to C terminus."""
    centered = positions - positions.mean(axis=0)

    # Principal axis
    _, s, vh = np.linalg.svd(centered, full_matrices=False)
    if s[0] < 1e-8 or s[0] - s[1] < 1e-8:
        raise ValueError("Helix axis is undefined: degenerate principal axis")
    axis = vh[0]

    # N-to-C direction
    direction = positions[-1] - positions[0]
    if abs(axis @ direction) < 1e-8:
        raise ValueError("Cannot orient the helix axis from N to C")
    return axis if axis @ direction > 0 else -axis


def orientation(positions, reference_index, normal=None):
    """Return leaflet-relative tilt, shortest-rotation azimuth and roll in degrees; undefined angles are NaN."""
    normal = np.array([0., 0., 1.]) if normal is None else unit(np.asarray(normal, dtype=float))
    axis = helix_axis(positions)
    tilt = np.degrees(np.arccos(np.clip(axis @ normal, -1, 1)))

    # Reference radial vector
    radial = positions[reference_index] - positions.mean(axis=0)
    radial -= axis * (radial @ axis)
    if np.linalg.norm(radial) < 1e-8:
        return tilt, np.nan, np.nan
    radial = unit(radial)

    # Azimuth rotation
    target = np.array([1., 0., 0.])
    cross = np.cross(axis, target)
    cosine = np.clip(axis @ target, -1, 1)
    if cosine < -1 + 1e-12:
        rotated = radial * np.array([-1., 1., -1.])
    else:
        rotated = radial + np.cross(cross, radial) + np.cross(cross, np.cross(cross, radial)) / (1 + cosine)
    # Ensure right-handed coordinate system: keep +x, invert both y and z on the lower leaflet.
    leaflet_sign = -1.0 if normal[2] < 0 else 1.0
    azimuth = np.degrees(np.arctan2(leaflet_sign * rotated[2],
                                  leaflet_sign * rotated[1]))

    # Membrane roll: inward normal, projected perpendicular to the helix axis.
    inward_normal = -normal
    projected_normal = inward_normal - axis * (inward_normal @ axis)
    if np.linalg.norm(projected_normal) < 1e-8:
        roll = np.nan
    else:
        projected_normal = unit(projected_normal)
        roll = np.degrees(np.arctan2(axis @ np.cross(projected_normal, radial),
                                     projected_normal @ radial))
    return tilt, azimuth, roll


def weights(group, method):
    """Return uniform or validated atomic-mass weights for center calculations."""
    if method == "geometry":
        return np.ones(len(group))
    try:
        w = np.asarray(group.masses, dtype=float)
    except Exception as exc:
        raise ValueError("Masses unavailable; use a topology with masses or --center geometry") from exc
    if not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("Invalid masses; use --center geometry or supply correct masses")
    return w


# Input validation
def check_membrane_xy(leaflets):
    """Require fitted leaflet normals within 10 degrees of ±z. Returns None."""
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
                "from z (maximum 10°). Align the trajectory before calculating tilt.")


# Data reading and input discovery
def find_input_dirs(args):
    """Validate system inputs and return numerically ordered replica directories."""
    required = [args.gro, args.xtc]
    systems = find_system_dirs(args.input_dir, args.parent_dir, required, "protein+membrane")
    return [replica for system in systems
            for replica in replica_directories(system, required)]


def contact_samples(path, replica):
    """Read nonmissing contact states; return bound-frame timestamps and source metadata."""
    metadata, data = read_csv(path)
    samples = data[['frame', 'time_ns', replica]].dropna(subset=[replica]).copy()
    if not samples[replica].isin([0, 1]).all():
        raise ValueError(f'Invalid contact states for {replica}: {path}')
    frames = samples.frame.to_numpy(dtype=float)
    if (not np.isfinite(frames).all() or np.any(frames < 0)
            or np.any(frames != np.floor(frames)) or samples.frame.duplicated().any()
            or not np.isfinite(samples.time_ns.to_numpy(dtype=float)).all()):
        raise ValueError(f'Invalid or duplicate contact frame/time entries for {replica}: {path}')

    is_bound = samples[replica] != 0

    # Start a new run when the contact state changes or a frame is missing.
    new_run = (
            is_bound.ne(is_bound.shift())
            | samples["frame"].diff().ne(1)
    )
    run_id = new_run.cumsum()
    run_length = is_bound.groupby(run_id).transform("size")

    # Keep the original rows belonging to sufficiently long bound runs.
    keep = is_bound & (run_length >= CONSECUTIVE_FRAMES)
    bound = samples.loc[keep]

    return dict(zip(bound["frame"].astype(int), bound["time_ns"])), metadata


# Geometry and calculations
def leaflet_reference(centers, helix_z, selected_side, previous_frame, frame):
    """Reselect the closest surface after frame gaps; return side, surface, midpoint and outward sign."""
    if selected_side is None or previous_frame is None or frame - previous_frame != 1:
        selected_side = int(np.argmin(np.abs(np.asarray(centers) - helix_z)))
    midpoint = float(np.mean(centers))
    surface = centers[selected_side]
    outward_sign = 1.0 if surface > midpoint else -1.0
    return selected_side, surface, midpoint, outward_sign


def calculate_replica(args, input_dir, output):
    """Measure contact frames using the selected leaflet and write an orientation CSV. Returns None."""
    contact_path = input_dir.parent / "contacts/membrane_contact.csv"
    contacts, contact_metadata = contact_samples(contact_path, input_dir.name)
    u = mda.Universe(input_dir / args.gro, input_dir / args.xtc)

    try:
        # Helix selections
        scope = "protein"
        scope += f" and (resid {args.resid[0]}:{args.resid[1]})"

        # CG backbone selection
        standard_cg = args.resolution == "CG" and not len(u.select_atoms(f"name CA and ({scope})"))
        bb = "name BB" if standard_cg else "backbone"
        ah = "name BB" if standard_cg else "name CA"

        bb_query, ah_query = f"({bb}) and ({scope})", f"({ah}) and ({scope})"
        backbone = u.select_atoms(bb_query)
        # Helix selection
        helix = u.select_atoms(ah_query)

        bb_weights = weights(backbone, args.center)

        print(f"\nbb: {bb_query} ({len(backbone)} atoms/beads)")
        print(f"\nah: {ah_query} ({len(helix)} atoms/beads)")

        if not len(backbone) or len(helix) < 4:
            raise ValueError("Need a nonempty bb selection and at least four ah atoms/beads")
        if len(helix.residues) != len(helix):
            raise ValueError("ah must select exactly one atom/bead per residue")
        if len(set(helix.segindices)) != 1 or np.any(np.diff(helix.resids) != 1):
            raise ValueError("Select one continuous helix with increasing consecutive residue IDs; narrow --selection/--resid")
        if set(backbone.resindices) != set(helix.resindices):
            raise ValueError("bb and ah must cover the same residues; check selections")

        # Reference residue
        ref_index = np.flatnonzero(helix.resids == args.ref_resid)
        if len(ref_index) != 1:
            raise ValueError("--ref-resid must identify one residue within the selected helix")

        # Headgroup selection
        hg_query = (
            "not protein and (name P O11 O12 O13 O14 or (resname CHL1 and name O3))" if args.resolution == "AA"
            else "not protein and (name PO4 or (resname CHOL and name ROH))"
        )
        headgroups = u.select_atoms(hg_query)
        if not len(headgroups):
            raise ValueError("Empty headgroup selection")

        # Frame analysis
        records = []
        leaflets = None
        selected_side = None
        previous_frame = None
        segments = []
        excluded_headgroups = 0
        # Trajectory origin
        origin_ns = float(u.trajectory[0].time) / 1000

        for ts in u.trajectory[::args.step]:

            # Time filtering
            time_ns = float(ts.time) / 1000
            if time_ns - origin_ns < args.equilibration_time:
                continue

            if ts.frame not in contacts:
                continue
            if not np.isclose(time_ns, contacts[ts.frame], rtol=0, atol=1e-6):
                raise ValueError(f'Contact CSV time does not match trajectory at frame {ts.frame}')

            # Leaflet identification
            if leaflets is None:
                finder = LeafletFinder(u, headgroups, cutoff=args.leaflet_cutoff)
                groups = sorted(finder.groups(), key=len, reverse=True)
                coverage = sum(len(g) for g in groups[:2]) / len(headgroups)
                if len(groups) < 2 or coverage < args.min_leaflet_coverage or len(groups[1]) < 0.2 * len(headgroups):
                    raise ValueError(f"Cannot identify two substantial leaflets (component sizes: {[len(g) for g in groups]}). Adjust --leaflet-cutoff or --headgroup-selection")
                # Leaflet membership
                leaflets = groups[:2]
                check_membrane_xy(leaflets)
                excluded_headgroups = len(headgroups) - sum(len(g) for g in leaflets)
                if excluded_headgroups:
                    print(f"\nWarning: excluding {excluded_headgroups}/{len(headgroups)} headgroup atoms in small disconnected components")
                leaflet_weights = [weights(g, args.center) for g in leaflets]

            # Calculations
            xyz = helix.positions.astype(float).copy()
            bb_xyz = backbone.positions.astype(float).copy()
            leaflet_centers = []
            for group, w in zip(leaflets, leaflet_weights):
                z = group.positions[:, 2].astype(float)
                leaflet_centers.append(float(np.average(z, weights=w)))

            # Backbone depth
            helix_z = float(np.average(bb_xyz[:, 2], weights=bb_weights))
            reset_side = previous_frame is None or ts.frame - previous_frame != 1
            selected_side, surface, midpoint, sign = leaflet_reference(
                leaflet_centers, helix_z, selected_side, previous_frame, ts.frame)
            if reset_side:
                segments.append({'start_frame': int(ts.frame), 'time_ns': time_ns,
                                 'side': 'upper' if sign > 0 else 'lower',
                                 'leaflet_index': selected_side})

            dz = helix_z - surface              # distance in Å
            Lz = u.dimensions[2]                # box height in Å
            dz -= Lz * np.round(dz / Lz)        # pbc correction
            depth_nm = sign * dz / 10           # insertion depth

            # Orientation angles
            tilt, azimuth, roll = orientation(xyz, ref_index[0], np.array([0., 0., sign]))

            previous_frame = int(ts.frame)
            records.append((int(ts.frame), time_ns,
                            (surface - midpoint) / 10,          # headgroups z offset
                            (helix_z - midpoint) / 10,          # helix z offset
                            depth_nm,                           # insertion depth
                            tilt, azimuth, roll))

        # Retained-frame validation
        if not records:
            raise ValueError(f"No contact frames remain after time/stride filtering for {input_dir.name}")

        # CSV output
        fields = ["frame", "time_ns", "headgroup_z_offset_nm", "helix_z_offset_nm",
                  "insertion_depth_nm", "tilt_deg", "azimuth_deg", "membrane_roll_deg"]
        metadata = {
            "script": Path(__file__).name,
            "system": [*system_names(input_dir.parent, "protein+membrane"), input_dir.name],
            "equilibration_time_ns": args.equilibration_time,
            "resolution": args.resolution, "step": args.step,
            "resid": args.resid, "ref_resid": args.ref_resid,
            "gro": str(input_dir / args.gro), "xtc": str(input_dir / args.xtc),
            "center": args.center, "leaflet_cutoff_angstrom": args.leaflet_cutoff,
            "min_leaflet_coverage": args.min_leaflet_coverage,
            "bb": bb_query, "ah": ah_query, "headgroups": hg_query,
            "n_frames": time_metadata([row[1] for row in records]) if records else {"n_frames": 0},
            "contact_csv": str(contact_path), "contact_metadata": contact_metadata,
            "contact_segments": segments,
            "leaflet_selection": "Closest headgroup surface to backbone center at first analyzed frame and after any frame gap != 1",
            "leaflet_atom_counts": [len(g) for g in leaflets] if leaflets else [],
            "excluded_headgroup_atoms": excluded_headgroups,
            "conventions": {
                "insertion_depth_nm": "Negative toward the bilayer interior, zero at the surface, positive outside.",
                "tilt_deg": "N-to-C principal axis to selected outward normal (+z upper, -z lower): 0..180; 90 = membrane parallel.",
                "azimuth_deg": "Shortest rotation of N-to-C axis to +x, then atan2(reference z, reference y) in a right-handed leaflet frame: x unchanged; y and z inverted for lower leaflet; -180..180.",
                "membrane_roll_deg": "Reference radial direction around N-to-C axis relative to projected inward membrane normal (-z upper leaflet, +z lower); 0 = inward, +/-180 = outward; -180..180.",
                "nan": "Undefined radial direction gives NaN azimuth/roll; normal parallel to axis gives NaN roll.",
            },
        }
        # Output data
        data = np.array(records)
        write_csv(output, metadata, pd.DataFrame(records, columns=fields))
        if records:
            print(f"\nMean insertion depth: {data[:, 4].mean():.4f} nm; mean tilt: {data[:, 5].mean():.2f} degrees")
    finally:
        u.trajectory.close()


# Command-line configuration
def protein_selections(args, directories):
    """Prompt once per batch protein and return independent argument sets for its replicas."""
    selections = {}
    for directory in directories:
        protein = system_names(directory.parent, "protein+membrane")[0]
        if protein in selections:
            continue
        selected = copy(args)
        print(f"\nProtein: {protein} (applies to all its membranes and replicas)")
        while True:
            try:
                values = input(f"{protein} --resid FIRST LAST: ").split()
                if len(values) != 2:
                    raise ValueError("Enter two integer residue IDs: FIRST LAST")
                selected.resid = [int(value) for value in values]
                if selected.resid[1] - selected.resid[0] < 3:
                    raise ValueError("--resid must be increasing and include at least four residues")
                break
            except ValueError as exc:
                print(f"Invalid --resid: {exc}")
            except EOFError as exc:
                raise ValueError(f"Missing --resid for {protein}; batch mode requires answers for every protein") from exc
        while True:
            try:
                selected.ref_resid = int(input(f"{protein} --ref-resid: "))
                if not selected.resid[0] <= selected.ref_resid <= selected.resid[1]:
                    raise ValueError("--ref-resid must lie within --resid FIRST LAST")
                break
            except ValueError as exc:
                print(f"Invalid --ref-resid: {exc}")
            except EOFError as exc:
                raise ValueError(f"Missing --ref-resid for {protein}; batch mode requires answers for every protein") from exc
        selections[protein] = selected
    return selections


# Workflow and output
def run(args):
    """Validate system inputs and write contact-only orientation CSVs. Returns None."""
    validate_args(args)
    directories = find_input_dirs(args)
    outputs = [safe_output_path(directory / "orientation" / "orientation.csv")
               for directory in directories]
    selections = protein_selections(args, directories) if args.parent_dir else None
    for directory, output in zip(directories, outputs):
        selected = selections[system_names(directory.parent, "protein+membrane")[0]] if selections is not None else args
        calculate_replica(selected, directory, output)


# Input validation
def validate_args(args):
    """Validate ranges, sampling settings and relative input paths. Returns None."""
    if args.parent_dir:
        if args.resid is not None or args.ref_resid is not None:
            raise ValueError("With --parent-dir, omit --resid and --ref-resid; both are prompted separately for every protein")
    elif args.ref_resid is None  or args.resid is None:
        raise ValueError("--ref-resid and --resid are required with --input-dir")
    if args.resid and args.resid[0] > args.resid[1]:
        raise ValueError("--resid FIRST must be <= LAST")
    if args.step < 1 or args.leaflet_cutoff <= 0 or args.equilibration_time < 0:
        raise ValueError("--step and --leaflet-cutoff must be positive; --equilibration-time must be nonnegative")
    if not all(np.isfinite(v) for v in [args.equilibration_time, args.leaflet_cutoff]):
        raise ValueError("Equilibration time and leaflet cutoff must be finite")
    # Argument validation
    if not 0 < args.min_leaflet_coverage <= 1:
        raise ValueError("--min-leaflet-coverage must be in (0, 1]")
    for filename in (args.gro, args.xtc):
        if filename.is_absolute() or ".." in filename.parts:
            raise ValueError("--gro and --xtc must be paths within each replica directory")


# Workflow and output
def main():
    """Parse arguments and run the workflow, reporting CLI errors. Returns None."""
    p = parser()
    args = p.parse_args()
    try:
        run(args)
    except (ValueError, OSError, KeyError) as exc:
        p.exit(2, f"error: {exc}\n")


# Command-line entry point
if __name__ == "__main__":
    main()
