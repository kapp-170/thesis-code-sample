"""Read GROMACS cluster membership and map selected frames to straight or bent
conformations and source replicas. Return frame-index arrays and metadata without
writing files."""

from pathlib import Path
from numbers import Integral
import re

import numpy as np


# Command-line configuration
def add_replica_arguments(parser):
    """Describe the inputs concatenated in R1, R2, ... order."""
    parser.add_argument('--replica-start', type=float, default=100.0,
                        help='Count source XTC frames at or after this time in ns (default: 100); '
                             'only applies to --replica-trajectories; source files are unchanged')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--replica-trajectories', type=Path, nargs='+',
                       help='Original XTCs in R1, R2, ... concatenation order; relative to each system or absolute')
    group.add_argument('--replica-frame-counts', type=int, nargs='+',
                       help='Exact contributed frame counts in R1, R2, ... order (no dropped/duplicated frames)')


# Selections and data preparation
def replica_frame_ranges(args, system, total_frames=None):
    """Build explicit half-open combined-frame ranges, never infer from time resets."""
    # XTCFile reads offsets in memory without writing trajectory sidecar caches.
    # Source XTC counts include only timestamps >= replica_start (ns). Explicit
    # counts already describe contributed frames and are not filtered again.
    counts = getattr(args, 'replica_frame_counts', None)
    paths = getattr(args, 'replica_trajectories', None)
    sources = None
    if paths:
        start_ns = getattr(args, 'replica_start', 100.0)
        if not np.isfinite(start_ns) or start_ns < 0:
            raise ValueError('--replica-start must be finite and nonnegative (ns)')
        from MDAnalysis.lib.formats.libmdaxdr import XTCFile
        sources = [str(Path(system) / path) for path in paths]
        counts = []
        for path in sources:
            with XTCFile(path, 'r') as trajectory:
                count = 0
                for _ in range(len(trajectory)):
                    time_ns = float(trajectory.read().time) / 1000
                    if not np.isfinite(time_ns):
                        raise ValueError(f'Nonfinite replica timestamp: {path}')
                    count += time_ns >= start_ns
                if not count:
                    raise ValueError(f'No frames at or after --replica-start {start_ns:g} ns: {path}')
                counts.append(count)
    if counts is None:
        return None
    if any(isinstance(n, bool) or not isinstance(n, Integral) or n <= 0 for n in counts):
        raise ValueError('Replica frame counts must be positive integers')
    if total_frames is not None and sum(counts) != total_frames:
        raise ValueError(f'Replica frame counts {counts} sum to {sum(counts)}, '
                         f'but the combined trajectory has {total_frames} frames; '
                         'check --replica-start and concatenation/filtering')
    ranges, start = [], 0
    for i, count in enumerate(counts):
        ranges.append(dict(replica=f'R{i + 1}', start_frame=start, stop_frame=start + count,
                           **({'source': sources[i], 'source_start_ns': start_ns} if sources else {})))
        start += count
    return ranges


def frame_replicas(frames, ranges):
    """Map combined indices using validated contiguous, half-open replica ranges."""
    start = 0
    for i, entry in enumerate(ranges):
        stop = entry['stop_frame']
        if (entry['replica'] != f'R{i + 1}' or entry['start_frame'] != start
                or isinstance(stop, bool) or not isinstance(stop, Integral) or stop <= start):
            raise ValueError('Invalid replica frame ranges; require contiguous R1, R2, ... ranges')
        start = stop
    frames = np.asarray(frames)
    if (not ranges or not np.isfinite(frames).all() or np.any(frames != np.floor(frames))
            or np.any(frames < 0) or np.any(frames >= start)):
        raise ValueError('Cluster frame outside the replica frame ranges')
    indices = np.searchsorted([entry['stop_frame'] for entry in ranges], frames, side='right')
    return np.asarray([entry['replica'] for entry in ranges])[indices]


# Data reading and input discovery
def read_cluster_frames(index_file):
    """Return {cluster ID: zero-based source frame indices} from -clndx."""
    # Reject malformed groups, nonpositive indices and duplicate membership.
    # Frame numbers are converted exactly once; timestamps are never used.
    groups = {}
    current = None
    index_path = Path(index_file)
    lines = index_path.read_text().splitlines()

    for number, line in enumerate(lines, start=1):

        # Remove comments and surrounding whitespace.
        line = line.split(';', 1)[0]
        line = line.strip()

        if not line:
            continue

        if line.startswith('['):

            # Start a new cluster group.
            match = re.fullmatch(r'\[\s*Cluster_(\d+)\s*\]', line)

            if match is None:
                raise ValueError(f'Expected a Cluster_NNNN group on line {number}')

            current = int(match[1])

            if current < 1 or current in groups:
                raise ValueError(f'Invalid or repeated cluster ID: {current}')

            groups[current] = []

        else:
            if current is None:
                raise ValueError(f'Frame numbers before a group on line {number}')

            # Add this line's frame numbers to the current cluster.
            for value in line.split():
                frame_number = int(value)
                groups[current].append(frame_number)

    if not groups:
        raise ValueError('Cluster index is empty or contains an empty cluster')

    all_frames = []
    for frame_numbers in groups.values():

        if not frame_numbers:
            raise ValueError('Cluster index is empty or contains an empty cluster')

        all_frames.extend(frame_numbers)

    # Each frame must belong to exactly one cluster.
    has_nonpositive_frames = min(all_frames) < 1
    unique_frames = set(all_frames)
    has_duplicate_frames = len(unique_frames) != len(all_frames)
    if has_nonpositive_frames or has_duplicate_frames:
        raise ValueError('Frame indices must be positive and occur in only one cluster')

    cluster_frames = {}

    for cluster_id, frame_numbers in groups.items():

        frames = np.asarray(frame_numbers, dtype=np.int64)

        # GROMACS counts from 1; Python/mdanalysis counts from 0.
        frames = frames - 1
        frames = np.sort(frames)
        cluster_frames[cluster_id] = frames

    return cluster_frames


# Selections and data preparation
def filter_clusters(system_dir, cluster_index, n_clusters,
                    straight_clusters, bent_clusters):
    """Return ``straight, bent`` arrays of zero-based source frame indices."""
    # ``system_dir`` is the protein/membrane analysis directory. ``cluster_index``
    # is an absolute path or a path relative to that directory, for example
    # ``conformation/cutoff_0.1/cluster_frames.ndx``.
    #
    # Assign every cluster ID from 1 through ``n_clusters`` exactly once using
    # ``straight_clusters`` and ``bent_clusters``. Cluster 1 corresponds to
    # clusters01.pdb. Higher cluster IDs are excluded, not implicitly called bent.
    # Either category may be empty. Returned frames are sorted in source order.
    #
    # Only the index file is read; no trajectory, topology or PDB is needed.
    # Use the result as ``u.trajectory[straight]`` or ``u.trajectory[bent]``.
    # To apply indices from protein-only clustering to combined_replicas.xtc,
    # both inputs MUST have identical frame order, replica order and sampling.
    # This function does not verify trajectory correspondence or frame bounds.
    # Overlapping replica timestamps must not be used as frame identifiers.
    #
    # Modern GROMACS -clndx stores one-based input frame numbers, including gaps
    # from clustering frame filters. Conversion subtracts one exactly once;
    # do not multiply these indices by -skip again. Selected frames do not form
    # a continuous dynamics segment, so do not infer kinetics from adjacency.
    #
    # Example (illustrative labels, not a classification of this project)::
    #
    #     straight, bent = filter_clusters(
    #         system_dir, 'conformation/cutoff_0.1/cluster_frames.ndx',
    #         n_clusters=3, straight_clusters=[1], bent_clusters=[2, 3])
    #     for ts in u.trajectory[bent]:
    #         # Analyze u.atoms at this frame.
    #         pass
    # Reject booleans even though Python treats them as integers.
    if isinstance(n_clusters, bool):
        raise ValueError('n_clusters must be a positive integer')
    if not isinstance(n_clusters, Integral):
        raise ValueError('n_clusters must be a positive integer')
    if n_clusters < 1:
        raise ValueError('n_clusters must be a positive integer')

    straight_ids = tuple(straight_clusters)
    bent_ids = tuple(bent_clusters)
    categories = [straight_ids, bent_ids]

    for cluster_ids in categories:

        for cluster_id in cluster_ids:
            if isinstance(cluster_id, bool) or not isinstance(cluster_id, Integral):
                raise ValueError('Cluster IDs must be integers')
        unique_ids = set(cluster_ids)
        if len(unique_ids) != len(cluster_ids):
            raise ValueError('Repeated cluster ID within a category')

    # Require one category for each requested cluster.
    straight_set = set(straight_ids)
    bent_set = set(bent_ids)
    overlapping_ids = straight_set.intersection(bent_set)
    assigned_ids = straight_set.union(bent_set)
    requested_ids = set(range(1, n_clusters + 1))

    if overlapping_ids:
        raise ValueError('Straight and bent cluster IDs overlap')
    if assigned_ids != requested_ids:
        raise ValueError('Assign every cluster from 1 through n_clusters exactly once')

    index_path = Path(system_dir) / cluster_index
    groups = read_cluster_frames(index_path)
    available_ids = set(groups)
    missing_ids = requested_ids.difference(available_ids)

    if missing_ids:
        raise ValueError(f'Clusters missing from index: {sorted(missing_ids)}')

    result = []

    for cluster_ids in categories:

        # Collect the clusters assigned to this category.
        frame_arrays = []
        for cluster_id in cluster_ids:
            frame_arrays.append(groups[cluster_id])

        if frame_arrays:
            frames = np.concatenate(frame_arrays)
            # Restore source order after merging clusters.
            frames = np.sort(frames)
        else:
            frames = np.array([], dtype=np.int64)
        result.append(frames)

    straight, bent = result

    return straight, bent
