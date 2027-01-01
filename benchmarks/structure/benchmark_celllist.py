import numpy as np
import pytest
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
from tests.util import data_dir


@pytest.fixture(scope="module")
def atoms():
    pdbx_file = pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / "1gya.bcif")
    return pdbx.get_structure(pdbx_file, model=1)


@pytest.fixture(scope="module")
def cell_list(atoms):
    return struc.CellList(atoms, 5.0)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.benchmark
def benchmark_cell_list_creation(atoms, periodic):
    """
    Create a cell list for a structure.
    """
    struc.CellList(atoms, 5.0, periodic=periodic, box=np.diag([50.0, 50.0, 50.0]))


@pytest.mark.parametrize(
    "result_format",
    [
        struc.CellList.Result.MAPPING,
        struc.CellList.Result.MASK,
        struc.CellList.Result.PAIRS,
    ],
    ids=lambda format: str(format).split(".")[-1],
)
@pytest.mark.benchmark
def benchmark_cell_list_compute_contacts(cell_list, atoms, result_format):
    """
    Find all contacts in a structure using an existing cell list.
    """
    cell_list.get_atoms(atoms.coord, 5.0, result_format=result_format)
