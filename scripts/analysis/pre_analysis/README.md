# Trajectory preprocessing

[Analysis overview](../README.md)

I use `remove_pbc.py` to center trajectories, make molecules whole and remove
solvent or membrane atoms through GROMACS `trjconv`. It previews commands by
default; `--execute` writes GRO/XTC files into the matching `analysis/` hierarchy.
GROMACS and the required index groups must be available.

Keep the membrane for contacts and orientation. Protein-only clustering files
must preserve the same frame and replica order as the membrane-containing
trajectory if cluster indices are transferred between them.

**To improve:** record selections, frame ranges and concatenation order with
each derived trajectory.
