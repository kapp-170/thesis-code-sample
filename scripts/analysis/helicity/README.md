# Secondary structure and helicity

[Analysis overview](../README.md)

I compare helicity in solution and at membranes to assess helix stability.

1. `calc_secondary_structure.py` writes per-replica DSSP CSVs under `secondary_structure/`.
2. `calc_residue_helicity.py` summarizes residue helicity; `calc_comparison_vs_time.py` compares systems over time.
3. The corresponding `plot_*.py` scripts write heatmaps, profiles and comparison figures under `helicity/` and `comparisons/helicity/`.

Replica averages require matching times and residues and use the shortest
common time prefix. The default exclusion is 100 ns elapsed from the first
frame; select the range appropriate to the analysis. The project's beta
Martini model retains the backbone needed for DSSP; standard BB-only models do not.

**To improve:** record equilibration choices consistently and clarify population
SD in helicity profiles versus sample SD in contact summaries.
