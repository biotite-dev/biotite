import pytest
import biotite.structure.io.gro as gro
from biotite.structure.rdf import rdf
from tests.util import data_dir


@pytest.fixture(scope="module")
def atoms():
    """
    A small solvated structure.
    """
    gro_file = gro.GROFile.read(data_dir("structure") / "waterbox.gro")
    return gro_file.get_structure()[0]


@pytest.mark.benchmark
@pytest.mark.parametrize("use_cell_list", [False, True])
def benchmark_rdf(atoms, use_cell_list):
    """
    Compute the RDF for all atoms as centers in a small system.
    """
    rdf(atoms.coord, atoms, interval=(0, 10), bins=100, use_cell_list=use_cell_list)
