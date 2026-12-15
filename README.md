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
├── molecules/
├── mdp/
├── toppar/
├── simulations/
│   ├── CHARMM36m/
│   └── Martini3/
├── analysis/
├── scripts/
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
├── tests/
├── docs/project_status.md
├── AGENTS.md
├── pyproject.toml
└── uv.lock
```

## Simulation families and analysis goals

Paths below are relative to `simulations/`. Corresponding derived results
normally use the same family hierarchy under `analysis/`.

| System family | Path | Purpose of the comparison |
| --- | --- | --- |
| AA, unstrained membrane, orientation 1 | `CHARMM36m/protein+membrane/unstrained_membrane/<protein>/<membrane>/` | Compare peptides and PM/SV compositions with the hydrophobic face initially directed toward the membrane. |
| AA, unstrained membrane, orientation 2 | `CHARMM36m/protein+membrane/unstrained_membrane/orientation_control/<protein>/<membrane>/` | Test sensitivity to starting orientation, with the hydrophobic face initially directed away from the membrane. |
| AA, strained membrane | `CHARMM36m/protein+membrane/strained_membrane/<protein>/<membrane>/` | Examine how lateral strain affects peptide association and insertion. |
| CG, unstrained membrane | `Martini3/protein+membrane/unstrained_membrane/<model-version>/<protein>/<membrane>/` | Compare membrane association across peptides and with AA simulations; public and beta model datasets remain separate. |
| CG, bent WT helix | `Martini3/protein+membrane/unstrained_membrane/beta_martini3007/wt_cpx/bent_helix/<membrane>/` | Compare an extended starting helix with a bent WT conformation observed in AA simulations. |
| AA, protein only | `CHARMM36m/protein/<protein>/` | Test helicity stability in solution without a membrane. |
| AA, membrane only | `CHARMM36m/membrane/<condition>/<membrane>/` | Provide controls without peptide for unstrained and strained membranes. |

Protein identifiers are `wt_cpx` (wild-type complexin II), `v4e_cpx` and
`a8e_cpx` (complexin variants), `amphi` (amphiphysin), `endo` (endophilin) and
`epsin`. Membrane directories are `plasma_membrane` and `synaptic_vesicle`.
The membrane conditions are `unstrained_membrane` and `strained_membrane`; CG model
versions are `public_martini3001` and `beta_martini3007`, only `beta_martini3007` was used for analysis.

## Run and result layout

Each simulated system contains replica folders named `R1`, `R2`, and so on.
Protein-only systems use five replicas; the membrane systems generally use
three. System folders contain preparation/equilibration inputs and outputs,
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

The orientation-control and bent-helix families retain the additional path
levels shown in the table. Protein-only helicity results follow
`analysis/CHARMM36m/protein/<protein>/`. Comparisons within a dataset normally
live in that dataset's `comparisons/` directory; broader comparisons use
`analysis/comparisons/`. Not every family contains every analysis type.
The [analysis guide](scripts/analysis/README.md) links to the individual
workflows and their outputs.

This describes the full parent project. The workstation stores the original
simulation data; a Git checkout or local workspace can contain only a subset
of inputs and results. Missing local folders do not imply missing project
data. Large trajectories and selected outputs are excluded by
[.gitignore](.gitignore); Git is not a backup for excluded data.

Treat `simulations/` and all its contents as read-only unless I explicitly
authorize execution or writes. Molecular inputs and parameter files in
`molecules/`, `mdp/`, `toppar/` and elsewhere also require explicit authorization
before modification. Keep derived analysis outputs in `analysis/`.
