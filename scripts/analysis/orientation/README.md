# Helix insertion and orientation

[Analysis overview](../README.md)

I compare insertion depth, tilt and azimuth to characterize membrane-bound
helix geometry. Run contacts first: `calc_orientation.py` reads attachment
states and membrane-containing trajectories, then writes
`R*/orientation/orientation.csv`. `plot_time_series.py` and `plot_comparison.py`
produce system traces and comparison figures.

The calculator selects bound runs of at least 50 consecutive original frames
before applying its elapsed-time cutoff and stride. Specify the helix residues
and reference residue. Depth is negative inside the membrane; tilt is measured
from the outward leaflet normal, with 90° parallel to the membrane. Geometry
assumes a planar bilayer. Plots pool frames; their spread is not replica uncertainty.

**To improve:** unify ordinary and cluster geometry. I use the simplified
cluster analysis for continuously bound peptides; attachment fractions should
be validated before applying its raw-z depth calculation.
