import pytest
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
from tests.util import data_dir


@pytest.fixture(scope="module")
def atoms():
    pdbx_file = pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / "1crr.bcif")
    return pdbx.get_structure(pdbx_file, model=1)


@pytest.mark.benchmark
@pytest.mark.parametrize("all_categories", [False, True])
def benchmark_filter_intersection(atoms, all_categories):
    categories = None if all_categories else ["chain_id", "res_id", "atom_name"]
    struc.filter_intersection(atoms, atoms[::3], categories)
