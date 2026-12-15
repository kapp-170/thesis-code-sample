# Complexin membrane binding

This repository supports my bachelor's thesis, *Membrane Binding by
the N-Terminal Helix of Complexin-II*. I investigated whether the
N-terminal domain of complexin II binds lipid membranes as an amphipathic
α-helix and how the V4E and A8E substitutions affect these interactions. The
wild-type peptide and its variants are compared with the N-terminal H0 helices
of amphiphysin, endophilin and epsin.

Molecular dynamics simulations examine membrane attachment, residue–lipid
contacts, lipid enrichment, helix insertion and orientation, and the role of
helicity and bending. The systems use plasma-membrane (PM) and synaptic-vesicle
(SV) lipid compositions. Both are planar bilayers; lateral strain provides an
approximation of the lipid-packing conditions associated with a curved
membrane's outer leaflet. Atomistic (AA) simulations use GROMACS and CHARMM36m
with CHARMM-GUI-generated inputs; coarse-grained (CG) simulations use Martini3.

## Project structure

```text
complexin_membrane_binding/
│
├── molecules/                  # molecular input structures
│
├── mdp/                        # GROMACS simulation parameter files
│
├── toppar/
│
├── simulations/                # system-specific simulation inputs and run files; organized by force field, system type, protein and membrane
│   ├── CHARMM36m/
│   └── Martini3/
├── analysis/
│
├── scripts/                    # reusable preparation, analysis, and plotting code
│   ├── preparation/
│   ├── production/
│   ├── analysis/
│   │   ├── pre_analysis/
│   │   ├── helicity/
│   │   ├── contacts/
│   │   ├── orientation/
│   │   └── conformation/
│   ├── project_paths.py
│   └── analysis_helpers.py
│
├── tests/
│
├── docs/project_status.md
├── AGENTS.md
├── pyproject.toml
└── uv.lock
```

## Tests

Run the regression suite from the project root:

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests -b
```

The tests use synthetic trajectories and temporary files; no production simulation
data or GROMACS installation is required.

## Simulation families and analysis goals

Each simulation family has its own path relative to `simulations/`. Corresponding derived results
 use the same family hierarchy under `analysis/`.

| System family | Purpose|
| --- | --- |
| AA, unstrained membrane, orientation 1 | Compare peptides and PM/SV compositions with the hydrophobic face initially directed toward the membrane. |
| AA, unstrained membrane, orientation 2 | Test sensitivity to starting orientation. |
| AA, strained membrane | Examine how lateral strain affects peptide association and insertion. |
| CG, unstrained membrane | Test CG applicability. |
| CG, bent WT helix | Test CG sensitivity to starting conformation. |
| AA, protein only | Test helix stability in solution. |
| AA, membrane only | Provide controls without peptide for unstrained and strained membranes. |

**Proteins:** \
`wt_cpx`: wild-type complexin II H0 \
`v4e_cpx` & `a8e_cpx`: complexin H0 variants \
`amphi`: amphiphysin H0 \
`endo`: endophilin H0 \
`epsin`: epsin H0 

**Membrane compositions**: \
`plasma_membrane` and `synaptic_vesicle` 


## Run and result layout

Each simulated system contains replica folders named `R1`, `R2`, and so on.
System folders contain preparation/equilibration inputs and outputs,
while replica folders hold production inputs and run files such as TPRs,
trajectories, checkpoints, energies and logs.

Under `analysis/`, a membrane system typically has this layout:

```text
<force-field>/protein+membrane/<condition>/[<model-version>/]<protein>/<membrane>/
├── R1/
│   ├── secondary_structure/
│   └── orientation/
├── helicity/
├── contacts/
├── orientation/
└── conformation/
```

Not every family contains every analysis type.
The [analysis guide](scripts/analysis/README.md) links to the individual
workflows and their outputs.

The SDS (shared filesystem) stores the original  simulation data; the Git repo does not contain the large simulation files.
