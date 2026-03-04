# Boltz Physics Pipeline 🦾

Autonomous Auditor for Protein-Ligand Affinity Prediction using Boltz-2 and Molecular Dynamics.

## Installation

1. **Clone the repository:**
   ```bash
   git clone git@github.com:SteliosKyriacou/boltz-physics-pipeline.git
   cd boltz-physics-pipeline
   ```

2. **Create the environment:**
   ```bash
   conda env create -f environment.yml
   conda activate boltz-physics
   ```

3. **Set your LD_LIBRARY_PATH (if using local conda libs):**
   ```bash
   export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
   ```

## Usage

Run the auditor sweep on a CSV file containing `Molecule Name` and `SMILES`:

```bash
python auditor_agent_run.py --csv your_dataset.csv --seq "PROTEIN_SEQUENCE" --out_dir ./results
```

## Pipeline Steps
1. **Neural Inference**: Runs Boltz-2 to predict structural pose and pIC50.
2. **Physics Validation**: Performs 100ps NVT Relaxation + MM-GBSA scoring.
3. **Certification**: Merges results into a single CSV with correlation metrics.
