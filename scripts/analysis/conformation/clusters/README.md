# Straight and bent conformations

[Conformation overview](../README.md)

I compare straight and bent WT conformations using GROMACS cluster membership.
Generate clusters separately, assign their IDs to each conformation and preserve
the exact frame/replica order when transferring membership between trajectories.

1. `filter_clusters.py` provides membership and replica mapping; `align_cluster_structures.py` writes aligned PDBs.
2. `calc_cluster_contacts.py` and `calc_cluster_orientation.py` write selected-frame CSVs under `conformation/cluster/{straight,bent}/`.
3. Enrichment and plotting scripts compare contacts, lipid enrichment and orientation with the ordinary saved analysis.

Cluster calculations apply membership without additional time or attachment
filters. Preserve replica identity through mapping metadata, source trajectories
or exact contributed frame counts; source counting defaults to `--replica-start 100` ns.
The postprocessors' `--aa-dir` selects one protein containing membrane folders.

**To improve:** expose fixed alignment selections and cluster assignments,
record filtering differences in comparisons and unify orientation geometry.
I restrict simplified depth analysis to continuously bound peptides and check
attachment fractions before applying it.
