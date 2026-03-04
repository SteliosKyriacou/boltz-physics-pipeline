import os
import json
import argparse
import subprocess
import pandas as pd
import numpy as np
from pathlib import Path

def run_boltz_affinity_pipeline(sequence, smiles, out_dir, mol_id="input"):
    """
    Certified Boltz-2 + MD Refinement Pipeline.
    Strictly follows Boltz-Affinity and MD-Refinement skills.
    """
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    
    # 1. GENERATE BYTE-PERFECT YAML (MANDATORY NESTED BLOCK STYLE)
    # Using specific order: sequences -> properties
    yaml_content = f"""sequences:
  - protein:
      id: "A"
      sequence: "{sequence}"
  - ligand:
      id: "B"
      smiles: "{smiles}"
properties:
  - affinity:
      binder: "B"
"""
    yaml_path = out_path / "boltz_input.yaml"
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    
    print(f"--- [PHASE 1] Boltz-2 Structural & Neural Inference ({mol_id}) ---")
    
    # Run Boltz using isolated results folder to prevent YAML reformatting
    boltz_cmd = [
        "/home/node/.openclaw/workspace/miniconda/envs/openfe_elite/bin/boltz",
        "predict", str(yaml_path),
        "--out_dir", str(out_path / "boltz_results"),
        "--use_msa_server",
        "--use_potentials",
        "--no_kernels",
        "--override",
        "--num_workers", "0",
        "--model", "boltz2"
    ]
    
    env = os.environ.copy()
    env["BOLTZ_CACHE"] = "/home/node/.openclaw/workspace/boltz_cache"
    env["LD_LIBRARY_PATH"] = f"/home/node/.openclaw/workspace/miniconda/envs/openfe_elite/lib:{env.get('LD_LIBRARY_PATH', '')}"
    
    subprocess.run(boltz_cmd, env=env, check=True)
    
    # 2. VERIFY NEURAL SIGNAL (MANDATORY GATE)
    # Searching for affinity JSON (name varies by boltz input ID)
    aff_file = next((out_path / "boltz_results").rglob("affinity_*.json"), None)
    if not aff_file or not aff_file.exists():
        raise RuntimeError("CRITICAL: Boltz-2 affinity head did not trigger. Check YAML syntax/environment.")
    
    with open(aff_file, "r") as f:
        aff_data = json.load(f)
        y_val = aff_data.get("affinity_pred_value")
        if y_val is None:
            raise ValueError("CRITICAL: Key 'affinity_pred_value' missing in Boltz output.")
        
    # SKILL FORMULA: pIC50 = (6 - y) * 1.364
    neural_pic50 = (6 - y_val) * 1.364
    print(f"SUCCESS: Neural Signal Captured (y={y_val:.4f}, pIC50={neural_pic50:.3f})")

    # 3. MD REFINEMENT (PHASE 2 - PHYSICS STANDARD)
    print(f"--- [PHASE 2] MD Refinement (100ps NVT Relaxation) ---")
    cif_file = next((out_path / "boltz_results").rglob("*.cif"), None)
    if not cif_file:
        raise RuntimeError("CRITICAL: No structure (CIF) generated for physics refinement.")
        
    # Calling the established hardened physics script with inherited env
    physics_cmd = [
        "/home/node/.openclaw/workspace/miniconda/envs/openfe_elite/bin/python",
        "/home/node/.openclaw/workspace/Targets/JNK/scripts/phase2_skill_standard.py",
        "--cif", str(cif_file),
        "--smiles", smiles,
        "--out", str(out_path)
    ]
    
    # Ensure PATH includes conda bin for antechamber access
    physics_env = env.copy()
    physics_env["PATH"] = f"/home/node/.openclaw/workspace/miniconda/envs/openfe_elite/bin:{physics_env.get('PATH', '')}"
    
    subprocess.run(physics_cmd, env=physics_env, check=True)
    
    # 4. LOAD PHYSICS RESULTS
    res_file = out_path / "phase2_results.json"
    with open(res_file, "r") as f:
        res_data = json.load(f)
        physics_dg = res_data.get("mmpbsa_delta_g")
        
    return {
        "id": mol_id,
        "smiles": smiles,
        "neural_pic50": neural_pic50,
        "physics_dg": physics_dg,
        "raw_y": y_val
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Boltz-2 Affinity + MD Refinement Pipeline")
    parser.add_argument("--seq", required=True, help="Protein Sequence")
    parser.add_argument("--smiles", required=True, help="Ligand SMILES")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--id", default="input", help="Molecule ID")
    
    args = parser.parse_args()
    try:
        results = run_boltz_affinity_pipeline(args.seq, args.smiles, args.out, args.id)
        print("\n--- FINAL CERTIFIED RESULTS ---")
        print(json.dumps(results, indent=2))
    except Exception as e:
        print(f"\nPIPELINE FAILED: {str(e)}")
        exit(1)
