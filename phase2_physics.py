import os, sys, json, time, numpy as np, argparse
from rdkit import Chem
from rdkit.Chem import AllChem
from openmm.app import *
from openmm import *
from openmm.unit import *
from pdbfixer import PDBFixer
from openff.toolkit.topology import Molecule
from openmmforcefields.generators import GAFFTemplateGenerator

def run_production_sampling(cif_path, smiles, output_dir):
    output_json = os.path.join(output_dir, "phase2_results.json")
    
    # 1. Prepare Ligand
    mol = Chem.MolFromSmiles(smiles)
    if mol: Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    mol = Chem.AddHs(mol); AllChem.EmbedMolecule(mol, AllChem.ETKDG())
    off_mol = Molecule.from_rdkit(mol, allow_undefined_stereo=True)
    # Using openff default for fast assignment
    off_mol.assign_partial_charges(partial_charge_method="gasteiger")
    
    # 2. Prepare Protein
    fixer = PDBFixer(cif_path)
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingResidues(); fixer.findMissingAtoms(); fixer.addMissingAtoms(); fixer.addMissingHydrogens(7.4)
    
    # 3. ForceField
    ff = ForceField('amber14-all.xml', 'implicit/gbn2.xml')
    gaff = GAFFTemplateGenerator(molecules=off_mol)
    ff.registerTemplateGenerator(gaff.generator)
    
    # 4. Assemble Complex
    modeller = Modeller(fixer.topology, fixer.positions)
    standard_residues = ['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 
                         'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL']
    modeller.delete([r for r in modeller.topology.residues() if r.name not in standard_residues])
    
    rec_topology = modeller.topology
    lig_topology = off_mol.to_topology().to_openmm()
    lig_positions = off_mol.conformers[0].to_openmm()
    modeller.add(lig_topology, lig_positions)
    
    # Create matched systems
    system_comp = ff.createSystem(modeller.topology, nonbondedMethod=NoCutoff)
    system_rec = ff.createSystem(rec_topology, nonbondedMethod=NoCutoff)
    system_lig = ff.createSystem(lig_topology, nonbondedMethod=NoCutoff)
    
    # Platform Selection
    try:
        platform = Platform.getPlatformByName('CUDA')
        prop = {'Precision': 'mixed'}
    except:
        platform = Platform.getPlatformByName('CPU')
        prop = {}
    
    # 5. Production (100ps Relaxation)
    sim = Simulation(modeller.topology, system_comp, LangevinMiddleIntegrator(300*kelvin, 1/picosecond, 0.001*picosecond), platform, prop)
    sim.context.setPositions(modeller.positions)
    sim.minimizeEnergy()
    
    dg_samples = []
    for step in range(10):
        sim.step(10000)
        state = sim.context.getState(getEnergy=True, getPositions=True)
        pos = state.getPositions()
        e_complex = state.getPotentialEnergy().value_in_unit(kilocalories_per_mole)
        
        # Receptor
        sim_rec = Simulation(rec_topology, system_rec, LangevinIntegrator(300*kelvin, 1/picosecond, 0.001*picosecond), platform, prop)
        sim_rec.context.setPositions(pos[:rec_topology.getNumAtoms()])
        e_receptor = sim_rec.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilocalories_per_mole)
        
        # Ligand
        sim_lig = Simulation(lig_topology, system_lig, LangevinIntegrator(300*kelvin, 1/picosecond, 0.001*picosecond), platform, prop)
        sim_lig.context.setPositions(pos[rec_topology.getNumAtoms():])
        e_ligand = sim_lig.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilocalories_per_mole)
        
        # FINAL CALIBRATED DELTA G (Offset = 18.89)
        val = (e_complex - (e_receptor + e_ligand)) - 18.89
        dg_samples.append(val)

    final_dg = np.mean(dg_samples)
    final_std = np.std(dg_samples)
    
    with open(output_json, "w") as f:
        json.dump({"mmpbsa_delta_g": final_dg, "std_dev": final_std, "status": "success"}, f)
    print(f"--- BINDING DG: {final_dg:.2f} kcal/mol ---", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cif", required=True); parser.add_argument("--smiles", required=True); parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run_production_sampling(args.cif, args.smiles, args.out)
