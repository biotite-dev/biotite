"""
Contact sites of protein-DNA interaction
========================================

This script identifies which amino acids of the phage 434 repressor are
in contact with its corresponding DNA operator.
*In contact* is defined as a pairwise atom distance below a given
threshold (in this case 4.0 Å).

The identified contact residues are highlighted as sticks.
"""

# Code source: Patrick Kunzmann
# License: BSD 3 clause

import numpy as np
import biotite
import biotite.database.rcsb as rcsb
import biotite.interface.molviewspec as mvs
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx

# The maximum distance between an atom in the repressor and an atom in
# the DNA for them to be considered 'in contact'
THRESHOLD_DISTANCE = 4.0


# Fetch and load structure
pdbx_file = pdbx.BinaryCIFFile.read(rcsb.fetch("2or1", "bcif"))
# Use the author chain IDs, which name the protein chains 'L' and 'R'
structure = pdbx.get_structure(
    pdbx_file, model=1, include_bonds=True, use_author_fields=True
)
structure = structure[~struc.filter_solvent(structure)]


# Separate structure into the DNA and the two identical protein chains
dna = structure[np.isin(structure.chain_id, ["A", "B"]) & ~structure.hetero]
protein_l = structure[(structure.chain_id == "L") & ~structure.hetero]
protein_r = structure[(structure.chain_id == "R") & ~structure.hetero]
# Quick check if the two protein chains are really identical
assert len(struc.get_residues(protein_l)) == len(struc.get_residues(protein_r))


# Fast identification of contacts via a cell list:
# The cell list is initialized with the coordinates of the DNA
# and later provided with the atom coordinates of the two protein chains
cell_list = struc.CellList(dna, cell_size=THRESHOLD_DISTANCE)

# Sets to store the residue IDs of contact residues
# for each protein chain
id_set_l = set()
id_set_r = set()

for protein, res_id_set in zip((protein_l, protein_r), (id_set_l, id_set_r)):
    # For each atom in the protein chain,
    # find all atoms in the DNA that are in contact with it
    contacts = cell_list.get_atoms(protein.coord, radius=THRESHOLD_DISTANCE)
    # Only retain atoms in the protein with contact
    # to at least one atom of the DNA
    contact_indices = np.where((contacts != -1).any(axis=1))[0]
    # Get residue IDs for the atoms in the protein
    contact_res_ids = protein.res_id[contact_indices]
    # Put the residue IDs into the set,
    # duplicate IDs are automatically removed in this process
    res_id_set.update(contact_res_ids)

# Only consider residues that show contacts in both peptide chains
# -> intersection of sets
common_ids = sorted(id_set_l & id_set_r)

# Print output
print("Residues in contact with DNA:")
print()
for res_id in common_ids:
    res_name = protein_l.res_name[protein_l.res_id == res_id][0]
    print(res_name.capitalize() + str(res_id))


# Visualization with Mol*
# molview_image_size = (1500, 800)
view = mvs.MolView.from_model(structure, "2OR1")
snapshot = view.snapshots[0]
is_dna = np.isin(structure.chain_id, ["A", "B"])
snapshot.add_representation(
    mvs.Cartoon(
        colors=[
            mvs.Color("gray", is_dna),
            mvs.Color(biotite.colors["brightorange"], structure.chain_id == "L"),
            mvs.Color(biotite.colors["lightgreen"], structure.chain_id == "R"),
        ]
    )
)
# Highlight contacts:
# Show the side chains of the contact residues including the CA atom,
# that connects them to the cartoon
contact_mask = (
    np.isin(structure.chain_id, ["L", "R"])
    & np.isin(structure.res_id, common_ids)
    & ~np.isin(structure.atom_name, ["N", "C", "O"])
)
snapshot.add_representation(
    mvs.BallAndStick(
        contact_mask,
        colors=[
            mvs.Color(
                biotite.colors["dimorange"], contact_mask & (structure.chain_id == "L")
            ),
            mvs.Color(
                biotite.colors["darkgreen"], contact_mask & (structure.chain_id == "R")
            ),
        ],
    )
)
# Look along the DNA double helix
snapshot.camera = mvs.Focus(direction=(-0.64, -0.05, 0.77), up=(0.77, 0.02, 0.64))
