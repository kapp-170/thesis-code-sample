"""Define shared project paths and system names for preparation and analysis scripts. This
module does not write files."""

import os
from os import WTERMSIG
from pathlib import Path


# Data reading and input discovery
def find_project_root(start: Path) -> Path:
    """Find the nearest ancestor containing both uv project marker files."""
    start = Path(start).expanduser().resolve()
    directory = start if start.is_dir() else start.parent
    for candidate in (directory, *directory.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "uv.lock").is_file():
            return candidate
    raise RuntimeError(f"Cannot find project root above {start}: expected pyproject.toml and uv.lock")


# ROOTS
PROJECT_ROOT = find_project_root(Path(__file__))

SIMULATIONS_ROOT = PROJECT_ROOT / "simulations"
MDP_ROOT = PROJECT_ROOT / "mdp"
MOLECULES_ROOT = PROJECT_ROOT / "molecules"
TOPPAR_ROOT = PROJECT_ROOT / "toppar"
ANALYSIS_ROOT = PROJECT_ROOT / "analysis"


# Shared subtrees: update these here if the data hierarchy changes.
PROTEIN_SIMULATIONS = SIMULATIONS_ROOT / "CHARMM36m" / "protein"
PROTEIN_RESULTS = ANALYSIS_ROOT / "CHARMM36m" / "protein"
COMPARISON_RESULTS = PROTEIN_RESULTS / "comparisons"


# System names
PROTEINS = ("wt_cpx", "v4e_cpx", "a8e_cpx", "amphi", "endo", "epsin")
MEMBRANES = ("plasma_membrane", "synaptic_vesicle")

# Pretty protein and membrane names for plotting
PRETTY_NAMES = {
    "wt_cpx": "CpxII WT",
    "v4e_cpx": "CpxII V4E",
    "a8e_cpx": "CpxII A8E",
    "amphi": "Amphiphysin",
    "endo": "Endophilin",
    "epsin": "Epsin",
    "plasma_membrane": "PM",
    "synaptic_vesicle": "SV"
}