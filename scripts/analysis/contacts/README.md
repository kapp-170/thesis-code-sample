# Contacts and lipid enrichment

[Analysis overview](../README.md)

I used these analyses to compare attachment, residue–lipid interactions and local
lipid enrichment. `calc_contacts.py` writes frame-level CSVs under `contacts/`.
Attachment and residue contacts support AA and CG; neighborhoods, hydrogen bonds
and charged interactions are AA-only. The default absolute time cutoff is 100 ns.

## Workflow

1. Run `calc_contacts.py` with the required analyses.
2. Summarize attachment with `calc_attachment_fractions.py`; summarize chemical interactions with `calc_interaction_persistence.py`, `calc_interaction_fractions.py` and `calc_interaction_counts.py`.
3. Use `calc_plot_lipid_enrichment.py` for enrichment tables and figures. The `plot_*.py` scripts produce contact maps, occupancy plots and interaction time series.

AA contact maps require the persistence summaries first; interaction time-series
plots require count CSVs. Outputs are grouped under `contacts/table_summaries/`,
`contacts/plots/` and dataset-level `comparisons/contacts/`.

Batch roots expect `<protein>/<membrane>/contacts/`; select orientation controls
and other nested datasets explicitly. Occupancy pools observed frames, whereas
attachment, interaction fractions, counts and enrichment use equal-weight replica
means and sample SD. “Persistence” here means frame occupancy, not lifetime.
Enrichment is measured against the configured reference leaflet composition.

**To improve:**
1. Restructure folder in subdirectories 
2. Summarize the interaction calculators: one calculator with optional analysis selection via parser argument 
3. Check for cholesterol flip-flop => reselect leaflet for neighborhood calculation in calc_contacts.py every frame?   
3. Refresh tests importing removed modules.
