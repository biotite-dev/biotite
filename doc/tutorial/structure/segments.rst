Chains, residues and molecules
==============================

Use chain and residue annotations to group atoms in a structure. Residue IDs
can repeat in different chains. The iterators preserve the order of atoms in
the input and keep those residues separate.

.. jupyter-execute::

    import biotite.structure as struc
    import numpy as np

    atoms = struc.AtomArray(5)
    atoms.chain_id = np.array(["A", "A", "A", "B", "B"])
    atoms.res_id = np.array([1, 1, 2, 1, 1])
    for chain in struc.chain_iter(atoms):
        residues = struc.residue_iter(chain)
        residue_ids = [int(residue.res_id[0]) for residue in residues]
        print(chain.chain_id[0], residue_ids)

Use :func:`get_chain_starts()` or :func:`get_residue_starts()` to locate groups
without slicing the structure. Pass ``add_exclusive_stop=True`` to append the
array length, which lets you use neighboring indices as slice boundaries.

.. jupyter-execute::

    print(struc.get_chain_starts(atoms, add_exclusive_stop=True))
    print(struc.get_residue_starts(atoms, add_exclusive_stop=True))

When you have one value per atom, :func:`apply_chain_wise()` and
:func:`apply_residue_wise()` give one result per group. To assign values back
to atoms, use :func:`spread_chain_wise()` or :func:`spread_residue_wise()`.

.. jupyter-execute::

    values = np.array([1, 2, 3, 4, 5])
    totals = struc.apply_residue_wise(atoms, values, np.sum)
    print(totals)
    print(struc.spread_residue_wise(atoms, totals))

Molecules are groups of atoms connected by bonds. Unlike chains and residues,
the atoms of a molecule can occupy nonconsecutive positions in the input.
Assign a :class:`BondList` to the structure, then select molecules by indices,
by masks, or by iterating over the corresponding substructures. A single atom
without any bonds also forms a molecule.

.. jupyter-execute::

    atoms.bonds = struc.BondList(atoms.array_length(), [[0, 2], [1, 3]])
    print([indices.tolist() for indices in struc.get_molecule_indices(atoms)])
    print(struc.get_molecule_masks(atoms).astype(int))
    print([group.array_length() for group in struc.molecule_iter(atoms)])
