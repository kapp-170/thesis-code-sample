# Analysis workflow

[Project overview](../../README.md)

I used these analyses to compare peptide helicity, membrane association and
bound conformations across systems.

```text
scripts/analysis/
├── pre_analysis/
├── helicity/
├── contacts/
├── orientation/
└── conformation/
    ├── local/
    └── clusters/
```

1. [Preprocess trajectories](pre_analysis/README.md) into the matching `analysis/` hierarchy.
2. Calculate [helicity](helicity/README.md) and [contacts](contacts/README.md) independently.
3. Use saved attachment states for [orientation](orientation/README.md).
4. Compare [local bending and cluster conformations](conformation/README.md), then summarize and plot.

Run Python commands from the project root with `uv run`; use `uv sync --locked`
for the environment and each script's `--help` for options. GROMACS is required
for preprocessing. Keep simulation inputs read-only and save derived files
under `analysis/`. System summaries sit beside replica folders; comparisons
sit under the selected dataset's `comparisons/` or `analysis/comparisons/`.

I want to improve path portability, metadata and consistency between analyses;
the relevant issues are listed in each guide.
