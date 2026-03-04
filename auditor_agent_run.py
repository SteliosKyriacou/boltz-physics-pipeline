import pandas as pd
import os
import subprocess
import json

# CONFIG
AUDITOR_PIPE = "boltz_physics_pipeline.py"
PYTHON_BIN = "python"
SEQ = "MEGLAGYVYKAASEGKVLTLAALLLNRSESDIRYLLGYVSQQGGQRSTPLIIAARNGHAKVVRLLLEHYRVQTQQTGTVRFDGYVIDGATALWCAAGAGHFEVVKLLVSHGANVNHTTVTNSTPLRAACFDGRLDIVKYLVENNANISIANKYDNTCLMIAAYKGHTDVVRYLLEQRADPNAKAHCGATALHFAAEAGHIDIVKELIKWRAAIVVNGHGMTPLKVAAESCKADVVELLLSHADCDRRSRIEALELLGASFANDRENYDIIKTYHYLYLAMLERFQDGDNILEKEVLPPIHAYGNRTECRNPQELESIRQDRDALHMEGLIVRERILGADNIDVSHPIIYRGAVYADNMEFEQCIKLWLHALHLRQKGNRNTHKDLLRFAQVFSQMIHLNETVKAPDIECVLRCSVLEIEQSMNRVKNISDADVHNAMDNYECNLYTFLYL"
AUDITOR_CSV = os.path.join(PROJECT_DIR, "AUDITOR_RESULTS_FEM1B_SAR.csv")

def nmp_to_pic50(nmp):
    try:
        return 5.3 - 3.4 * (float(nmp) + 0.3)
    except:
        return None

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run Boltz-Physics Auditor Sweep")
    parser.add_argument("--csv", required=True, help="Input CSV file")
    parser.add_argument("--seq", required=True, help="Protein sequence")
    parser.add_argument("--out_dir", default="./results", help="Output directory")
    args = parser.parse_args()

    data_csv = args.csv
    project_dir = args.out_dir
    seq = args.seq
    auditor_csv = os.path.join(project_dir, "AUDITOR_RESULTS.csv")

    print(f"🦾 Auditor Agent: Initializing Campaign for {data_csv}...")
    
    df = pd.read_csv(data_csv)
    
    # Critical requirement: SMILES and Name must exist for simulation
    initial_count = len(df)
    df = df.dropna(subset=['SMILES', 'Molecule Name'])
    if len(df) < initial_count:
        print(f"  ℹ️ Dropped {initial_count - len(df)} rows missing SMILES or Name.")
    
    df = df.reset_index(drop=True)
    
    # Calculate pIC50 for priority logic, but don't drop NaNs
    df['Exp_pIC50'] = df['Fem1b - Bex3: Normalized_mP (NmP)'].apply(nmp_to_pic50)
    
    # Sampling Priority: Max pIC50 -> Min pIC50 -> Diverse Distance
    # Treat NaNs as neutral (0.0) for distance calculations
    sorted_df = df.sort_values('Exp_pIC50', ascending=False, na_position='last')
    
    queue = [sorted_df.iloc[0]]
    if len(sorted_df) > 1:
        queue.append(sorted_df.iloc[-1])
        
    processed_names = {m['Molecule Name'] for m in queue}
    
    remaining = df[~df['Molecule Name'].isin(processed_names)].copy()
    while not remaining.empty:
        current_vals = [m['Exp_pIC50'] if pd.notna(m['Exp_pIC50']) else 0.0 for m in queue]
        remaining['dist'] = remaining['Exp_pIC50'].fillna(0.0).apply(lambda x: min(abs(x - v) for v in current_vals))
        best_idx = remaining['dist'].idxmax()
        next_mol = remaining.loc[best_idx]
        queue.append(next_mol)
        processed_names.add(next_mol['Molecule Name'])
        remaining = remaining.drop(best_idx)

    # Environment Setup
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = "/home/node/.openclaw/workspace/miniconda/envs/openfe_elite/lib:" + env.get("LD_LIBRARY_PATH", "")

    print(f"🦾 Auditor Agent starting sweep for {len(queue)} molecules (Validated Pipeline Mode)")

    for i, mol in enumerate(queue):
        mol_id = str(mol['Molecule Name']).replace(" ", "_")
        smiles = mol['SMILES']
        exp_p = mol['Exp_pIC50']
        
        out_dir = os.path.join(PROJECT_DIR, "output", mol_id)
        os.makedirs(out_dir, exist_ok=True)
        
        # Check if already certified in CSV
        if os.path.exists(AUDITOR_CSV):
            try:
                check_df = pd.read_csv(AUDITOR_CSV)
                if mol_id in check_df['id'].values:
                    print(f"[{i+1}/{len(queue)}] {mol_id} already certified. Skipping.")
                    continue
            except:
                pass

        print(f"[{i+1}/{len(queue)}] Auditing {mol_id} (Exp pIC50: {exp_p if pd.notna(exp_p) else 'N/A'})")
        
        cmd = [
            PYTHON_BIN, AUDITOR_PIPE,
            "--seq", SEQ,
            "--smiles", smiles,
            "--out", out_dir,
            "--id", mol_id
        ]
        
        try:
            # Running the validated internal pipeline
            result = subprocess.run(cmd, capture_output=True, text=True, env=env)
            if result.returncode == 0:
                try:
                    # Capture the "Final Certified Results" JSON blob
                    output_text = result.stdout
                    start_idx = output_text.find('{')
                    end_idx = output_text.rfind('}') + 1
                    data = json.loads(output_text[start_idx:end_idx])
                    data['Exp_pIC50'] = exp_p
                    data['id'] = mol_id
                    
                    res_df = pd.DataFrame([data])
                    res_df.to_csv(AUDITOR_CSV, mode='a', header=not os.path.exists(AUDITOR_CSV), index=False)
                    print(f"  ✅ Certified. Neural: {data.get('neural_pic50', 'N/A')} | Physics: {data.get('physics_dg', 'N/A')}")
                except Exception as e:
                    print(f"  ⚠️ Pipeline OK but data extraction failed: {e}")
            else:
                print(f"  ❌ Pipeline Failed for {mol_id}. Error logged.")
                with open(os.path.join(out_dir, "auditor_error.log"), "w") as f:
                    f.write(result.stderr)
        except Exception as e:
            print(f"  🛑 Critical Orchestration Error: {e}")

if __name__ == "__main__":
    main()
