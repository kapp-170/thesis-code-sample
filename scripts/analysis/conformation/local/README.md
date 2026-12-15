# Local helix geometry

[Conformation overview](../README.md)

I use `calc_local_bending.py` for Cα angles and torsion, and
`calc_helix_bending.py` for the angle between two helix segments (180° is straight).
They write CSVs under the system's `conformation/` directory.
`plot_conformation.py` produces time traces and distributions;
`plot_orientation_vs_local_bending.py` compares matching orientation frames.
Older phi/psi scripts remain in `legacy/`.

**To improve:** repair imports that still point to the former parent directory
and update the orientation plotter to read `R*/orientation/orientation.csv`.
