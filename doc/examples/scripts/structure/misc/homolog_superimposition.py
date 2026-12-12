"""
Superimposition of homologous protein structures
================================================

This script superimposes the structure of a streptavidin monomer into an avidin monomer.

- *Green*:  Avidin
- *Orange*: Streptavidin
"""

# Code source: Patrick Kunzmann
# License: BSD 3 clause

import numpy as np
import biotite
import biotite.database.rcsb as rcsb
import biotite.interface.molviewspec as mvs
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx


def _extract_monomer(complex):
    complex = complex[struc.filter_amino_acids(complex)]
    # Get the monomer that belongs to the first atom in the structure
    return complex[struc.get_chain_masks(complex, [0])[0]]


avidin_file = pdbx.BinaryCIFFile.read(rcsb.fetch("1vyo", "bcif"))
avidin = _extract_monomer(pdbx.get_structure(avidin_file, model=1, include_bonds=True))
streptavidin_file = pdbx.BinaryCIFFile.read(rcsb.fetch("6j6j", "bcif"))
streptavidin = _extract_monomer(
    pdbx.get_structure(streptavidin_file, model=1, include_bonds=True)
)

transform, _, _ = struc.superimpose_homologs(avidin, streptavidin)
streptavidin = transform.apply(streptavidin)

# Visualization with Mol*:
# Both monomers are combined into a single structure to show them in the same view
# Hence, they need distinct chain IDs to be distinguished from each other
avidin.chain_id[:] = "A"
streptavidin.chain_id[:] = "B"
superimposed = avidin + streptavidin
is_avidin = np.arange(superimposed.array_length()) < avidin.array_length()
view = mvs.MolView.from_atoms(superimposed, "avidin_streptavidin")
snapshot = view.snapshots[0]
snapshot.add_representation(
    mvs.Cartoon(
        colors=[
            mvs.Color(biotite.colors["lightgreen"], is_avidin),
            mvs.Color(biotite.colors["lightorange"], ~is_avidin),
        ]
    )
)
