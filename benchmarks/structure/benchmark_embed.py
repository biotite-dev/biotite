import numpy as np
import pytest
import biotite.structure as struc
import biotite.structure.info as info


@pytest.fixture(scope="module")
def distance_restraints():
    """
    The distances between bonded atoms and between atoms bonded to the same atom,
    i.e. the distances that define the bond lengths and angles of a molecule.
    """
    atoms = info.residue("PNN")
    adjacency = atoms.bonds.adjacency_matrix()
    indices = np.argwhere(np.triu(adjacency | (adjacency @ adjacency), k=1))
    return indices, struc.index_distance(atoms, indices)


@pytest.mark.benchmark
def benchmark_embed():
    """
    Find a conformation of a molecule based on its elements and bonds.
    """
    struc.embed(info.residue("PNN"), rng=np.random.default_rng(0))


@pytest.mark.benchmark
def benchmark_embed_from_distances(distance_restraints):
    """
    Find a conformation of a molecule based on its bond lengths and angles.
    """
    indices, distances = distance_restraints
    struc.embed_from_distances(indices, distances, rng=np.random.default_rng(0))
