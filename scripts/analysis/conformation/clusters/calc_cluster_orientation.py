"""Measure helix insertion depth and orientation for cluster-selected straight and bent
conformations. Write an orientation.csv beneath each conformation directory."""
# Imports
import sys
import argparse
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

from analysis_helpers import (system_names, write_csv, require_files,
                              safe_output_path, resolve_input)
from filter_clusters import filter_clusters


# Command-line configuration
def parser():
    """Build and return the command-line argument parser."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--input-dir", type=Path, required=True,
                   help="One protein/membrane analysis directory")
    p.add_argument("--gro", type=Path, default=Path("R1/no_pbc_solv.gro"), help="GRO filepath relative to --input-dir")
    p.add_argument("--xtc", type=Path, default=Path("combined_replicas.xtc"), help="XTC filepath relative to --input-dir")
    p.add_argument("--ndx", type=Path, default=Path("conformation/cluster/cutoff_0.1/cluster_frames.ndx"),
                   help="Relative filepath to cluster_frames.ndx")

    p.add_argument("--n-clusters", "--n", dest="n", type=int, required=True,
                   help="Analyse clusters 1 to n")
    p.add_argument("--straight", nargs="+", type=int, required=True,
                   help="Cluster IDs representing straight helices")
    p.add_argument("--bent", nargs="+", type=int, required=True,
                   help="Cluster IDs representing bent helices")

    p.add_argument("--resolution", type=str.upper, choices=["AA", "CG"], default="AA")
    p.add_argument("--ref-resid", type=int, required=True,
                   help="Reference residue within the helix")
    p.add_argument("--resid", nargs=2, type=int, metavar=("FIRST", "LAST"), required=True,
                   help="Inclusive residue range")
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


# Geometry and calculations
def leaflet_reference(centers, helix_z, selected_side):
    """Choose the nearest surface when no side is selected; return its reference."""
    if selected_side is None:
        selected_side = int(np.argmin(np.abs(np.asarray(centers) - helix_z)))
    midpoint = float(np.mean(centers))
    surface = centers[selected_side]
    outward_sign = 1.0 if surface > midpoint else -1.0
    return selected_side, surface, midpoint, outward_sign


def calculate_conformations(args, u, frames, output):
    """Measure cluster frames using the selected leaflet and write an orientation CSV. Returns None."""
    # Helix selections
    scope = "protein"
    if args.resid:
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
        raise ValueError("Select one continuous helix with increasing consecutive residue IDs; narrow --resid")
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
    segments = []
    previous_frame = None
    previous_time = None
    excluded_headgroups = 0

    for ts in u.trajectory[frames]:

        frame = int(ts.frame)
        time_ns = float(ts.time) / 1000

        # Gaps and replica time resets start a new segment.
        reset_segment = previous_frame is None
        if previous_frame is not None:
            reset_segment = frame - previous_frame != 1 or time_ns <= previous_time
        if reset_segment:
            leaflets = None
            selected_side = None

        # Rebuild membership for each disconnected trajectory segment.
        if leaflets is None:
            finder = LeafletFinder(u, headgroups, cutoff=args.leaflet_cutoff)
            groups = sorted(finder.groups(), key=len, reverse=True)
            coverage = sum(len(g) for g in groups[:2]) / len(headgroups)
            if len(groups) < 2 or coverage < args.min_leaflet_coverage or len(groups[1]) < 0.2 * len(headgroups):
                raise ValueError(f"Cannot identify two substantial leaflets (component sizes: {[len(g) for g in groups]}). Adjust --leaflet-cutoff")
            # Leaflet membership
            leaflets = groups[:2]
            check_membrane_xy(leaflets)
            excluded_headgroups = len(headgroups) - sum(len(g) for g in leaflets)
            if excluded_headgroups:
                print(f"\nWarning: excluding {excluded_headgroups}/{len(headgroups)} headgroup atoms in small disconnected components")
            leaflet_weights = [weights(g, args.center) for g in leaflets]

        # Insertion geometry
        xyz = helix.positions.astype(float).copy()
        bb_xyz = backbone.positions.astype(float).copy()
        leaflet_centers = []
        for group, w in zip(leaflets, leaflet_weights):
            z = group.positions[:, 2].astype(float)
            leaflet_centers.append(float(np.average(z, weights=w)))

        # Backbone depth
        helix_z = float(np.average(bb_xyz[:, 2], weights=bb_weights))
        selected_side, surface, midpoint, sign = leaflet_reference(
            leaflet_centers, helix_z, selected_side)

        if reset_segment:
            segments.append({"start_frame": frame, "time_ns": time_ns,
                             "side": "upper" if sign > 0 else "lower",
                             "leaflet_atom_counts": [len(group) for group in leaflets],
                             "excluded_headgroup_atoms": excluded_headgroups})

        # Orientation angles
        tilt, azimuth, roll = orientation(xyz, ref_index[0], np.array([0., 0., sign]))
        previous_frame = frame
        previous_time = time_ns
        records.append((frame, time_ns, (surface - midpoint) / 10,
                        (helix_z - midpoint) / 10,
                        sign * (helix_z - surface) / 10,
                        tilt, azimuth, roll))

    # Retained-frame validation
    if not records:
        raise ValueError(f"No conformation frames remain after cluster filtering for {args.input_dir.name}")

    # CSV output
    fields = ["frame", "time_ns", "headgroup_z_offset_nm", "helix_z_offset_nm",
              "insertion_depth_nm", "tilt_deg", "azimuth_deg", "membrane_roll_deg"]
    metadata = {
        "script": Path(__file__).name,
        "system": list(system_names(args.input_dir, "protein+membrane")),
        "resolution": args.resolution,
        "resid": args.resid, "ref_resid": args.ref_resid,
        "gro": str(args.input_dir / args.gro), "xtc": str(args.input_dir / args.xtc),
        "center": args.center, "leaflet_cutoff_angstrom": args.leaflet_cutoff,
        "min_leaflet_coverage": args.min_leaflet_coverage,
        "bb": bb_query, "ah": ah_query, "headgroups": hg_query,
        "n_frames": len(records),
        "conformation": output.parent.parent.name,
        "cluster_index": str(args.input_dir / args.ndx),
        "n_clusters": args.n,
        "straight_clusters": args.straight,
        "bent_clusters": args.bent,
        "frame_numbering": "Zero-based indices in the combined trajectory",
        "time_ns": "Original trajectory time in ns; may repeat or reset across replicas",
        "frame_selection": "Cluster membership only; no contact, time or stride filtering",
        "segments": segments,
        "leaflet_selection": "Reidentify leaflets and choose closest surface at first frame, frame gaps, and non-increasing trajectory time",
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


# Workflow and output
def run(args):
    """Write straight and bent CSVs under the selected protein/membrane directory."""
    validate_args(args)
    args.input_dir = resolve_input(args.input_dir)
    require_files(args.input_dir, [args.gro, args.xtc, args.ndx])

    # Read membership before opening the large trajectory.
    conformation_frames = filter_clusters(
        args.input_dir, args.ndx, args.n, args.straight, args.bent)
    names = ("straight", "bent")
    outputs = []
    for name, frames in zip(names, conformation_frames):
        if not len(frames):
            raise ValueError(f"No frames assigned to {name}")
        output = args.input_dir / "conformation" / "cluster" / name / "orientation" / "orientation.csv"
        outputs.append(safe_output_path(output))

    u = mda.Universe(args.input_dir / args.gro, args.input_dir / args.xtc)
    try:
        for frames, output in zip(conformation_frames, outputs):
            calculate_conformations(args, u, frames, output)
    finally:
        # Both conformations share this trajectory.
        u.trajectory.close()


# Input validation
def validate_args(args):
    """Validate helix choices, leaflet settings and system-relative paths."""
    if args.resid[1] - args.resid[0] < 3:
        raise ValueError("--resid must be increasing and include at least four residues")
    if not args.resid[0] <= args.ref_resid <= args.resid[1]:
        raise ValueError("--ref-resid must lie within --resid FIRST LAST")
    if not np.isfinite(args.leaflet_cutoff) or args.leaflet_cutoff <= 0:
        raise ValueError("--leaflet-cutoff must be finite and positive")
    if not 0 < args.min_leaflet_coverage <= 1:
        raise ValueError("--min-leaflet-coverage must be in (0, 1]")
    if args.n < 1:
        raise ValueError("--n-clusters must be positive")
    for filename in (args.gro, args.xtc, args.ndx):
        if filename.is_absolute() or ".." in filename.parts:
            raise ValueError("--gro, --xtc and --ndx must be paths within --input-dir")


# Workflow and output
def main():
    """Parse arguments and run the workflow, reporting CLI errors. Returns None."""
    p = parser()
    args = p.parse_args()
    try:
        run(args)
    except (ValueError, OSError, KeyError, IndexError) as exc:
        p.exit(2, f"error: {exc}\n")


# Command-line entry point
if __name__ == "__main__":
    main()
