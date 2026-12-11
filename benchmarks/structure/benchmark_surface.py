import pytest
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
from tests.util import data_dir


@pytest.fixture(scope="module")
def atoms():
    """
    A structure that includes hydrogen atoms.
    """
    pdbx_file = pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / "1gya.bcif")
    return pdbx.get_structure(pdbx_file, model=1)


@pytest.fixture(scope="module")
def chains():
    """
    The light and heavy chains of an antibody.
    """
    pdbx_file = pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / "1igy.bcif")
    atoms = pdbx.get_structure(pdbx_file, model=1, use_author_fields=False)
    return atoms[atoms.chain_id == "A"], atoms[atoms.chain_id == "B"]


@pytest.mark.benchmark
def benchmark_sasa(atoms):
    """
    Compute the SASA of each atom in a structure.
    """
    struc.sasa(atoms, vdw_radii="Single")


@pytest.mark.benchmark
@pytest.mark.parametrize(
    "surface_function",
    [struc.solvent_accessible_surface, struc.solvent_excluded_surface],
    ids=lambda function: function.__name__,
)
def benchmark_surface(atoms, surface_function):
    """
    Compute the points on the surface of a structure.
    """
    surface_function(atoms, vdw_radii="Single")


@pytest.mark.benchmark
def benchmark_shape_complementarity(chains):
    """
    Compute the shape complementarity of the interface between two chains.
    """
    struc.shape_complementarity(*chains)
