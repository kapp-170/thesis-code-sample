"""Provide shared heatmap drawing, residue highlights and captions for helicity figures.
These helpers modify plot objects without saving files."""
# Imports
import numpy as np
import sys
from pathlib import Path
from matplotlib.patches import Rectangle
# Project imports
for directory in Path(__file__).resolve().parents:
    if (directory / "project_paths.py").is_file():
        sys.path.insert(0, str(directory))
        break
else:
    raise RuntimeError("Cannot find project_paths.py above this script; keep it under scripts/")

from project_paths import PROJECT_ROOT, ANALYSIS_ROOT, SIMULATIONS_ROOT, PROTEINS, MEMBRANES

from analysis_helpers import uniform_spacing


# Selections and data preparation
def parse_highlights(values, resids):
    """Validate requested residue IDs and return a sorted, unique list."""
    if not values:
        return []
    if isinstance(values, str):
        values = [values]
    selected = sorted({int(token) for value in values for token in value.replace(",", " ").split()})
    missing = set(selected) - set(resids)
    if missing:
        raise ValueError(f"\nHighlighted residues absent from data: {sorted(missing)}")
    return selected


# Plotting and figure formatting
def add_highlights(ax, resids, selected, mode):
    """Mark selected residue blocks on a heatmap or profile. Returns None."""
    rows = np.flatnonzero(np.isin(resids, selected))
    for group in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
        if group.size:
            if mode == "heatmap":
                ax.add_patch(Rectangle((0, group[0] + .5), 1, len(group),
                             transform=ax.get_yaxis_transform(), facecolor="none",
                             edgecolor="black", linewidth=1.2))
            elif mode == "plot":
                ax.axvspan(resids[group[0]]-.45, resids[group[-1]]+.45,
                           color="gold", alpha=.2)



def heatmap(ax, times, resids, values, selected=(), **kwargs):
    """Draw the residue/time heatmap and return its image artist."""
    dt = uniform_spacing(times)
    image = ax.imshow(values.T, aspect="auto", origin="lower", interpolation="nearest",
                      extent=(times[0]-dt/2, times[-1]+dt/2, .5, len(resids)+.5), **kwargs)
    ticks = np.arange(len(resids)) if len(resids) <= 12 else np.unique(
        np.r_[np.arange(0, len(resids), 5), np.flatnonzero(np.isin(resids, selected))])
    ax.set_yticks(ticks + 1, labels=resids[ticks])
    # Axis labels
    ax.set_ylabel("Residue", fontsize=12)
    ax.set_xlabel("Time [ns]", fontsize=12)
    add_highlights(ax, resids, selected, mode="heatmap")
    return image


# Selections and data preparation
def hinge_rows(resids, selected, neighbours=2):
    """Return a residue-row slice spanning highlights and their requested neighbours."""
    positions = np.flatnonzero(np.isin(resids, selected))
    return slice(max(0, positions.min()-neighbours), min(len(resids), positions.max()+neighbours+1))


# Plotting and figure formatting
def equilibration_caption(metadata):
    """Return a caption for saved equilibration cutoffs, including mixed or missing values."""
    if "systems" in metadata:
        captions = [equilibration_caption(system).split(": ", 1)[1]
                    for system in metadata["systems"]]
    else:
        values = (list(metadata["equilibration_time_ns_by_replica"].values())
                  if "equilibration_time_ns_by_replica" in metadata
                  else [metadata.get("equilibration_time_ns")])
        captions = ["not recorded" if value is None else f"{value:g} ns" for value in values]
    distinct = list(dict.fromkeys(captions)) or ["not recorded"]
    description = distinct[0] if len(distinct) == 1 else "varies (" + "; ".join(distinct) + ")"
    return "equilibration time cutoff: " + description
