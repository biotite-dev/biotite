import numpy as np
import pytest
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
from biotite.structure.filter import filter_heavy
from tests.util import data_dir


@pytest.fixture(scope="module")
def atoms():
    pdbx_file = pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / "1gya.bcif")
    atoms = pdbx.get_structure(pdbx_file)
    # Reduce the number of atoms to speed up the benchmark
    return atoms[..., filter_heavy(atoms)]


@pytest.fixture(scope="module")
def first_model(atoms):
    return atoms[0]


@pytest.fixture(scope="module")
def pairs(first_model):
    matrix = struc.CellList(first_model, 15.0).create_adjacency_matrix(15.0)
    return np.argwhere(np.triu(matrix, k=1))


@pytest.fixture(scope="module")
def stack_pairs(pairs):
    # Use fewer pairs to limit temporary allocations across all models.
    sample = np.linspace(0, len(pairs) - 1, min(len(pairs), 4096), dtype=np.intp)
    return np.asfortranarray(pairs[sample])


@pytest.fixture(scope="module")
def box(first_model):
    return np.diag(np.ptp(first_model.coord, axis=0) + 30.0).astype(np.float32)


@pytest.mark.benchmark
def benchmark_index_distance_single_model(first_model, pairs):
    """
    Measure pairwise distances for contact pairs in one model.
    """
    struc.index_distance(first_model, pairs)


@pytest.mark.benchmark
def benchmark_index_distance_multi_model(atoms, stack_pairs):
    """
    Measure pairwise distances for contact pairs in every model.
    """
    struc.index_distance(atoms, stack_pairs)


@pytest.mark.benchmark
def benchmark_index_distance_coordinates(first_model, pairs):
    """
    Measure pairwise distances from raw coordinates.
    """
    struc.index_distance(first_model.coord, pairs)


@pytest.mark.benchmark
def benchmark_index_distance_periodic(first_model, pairs, box):
    """
    Measure pairwise distances under periodic boundary conditions.
    """
    struc.index_distance(first_model, pairs, periodic=True, box=box)
