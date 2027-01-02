import pytest
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
from tests.util import data_dir


@pytest.fixture(scope="module")
def atoms():
    """
    A structured RNA, where each base is in proximity to multiple other bases.
    """
    pdbx_file = pdbx.CIFFile.read(data_dir("structure") / "base_pairs" / "1gid.cif")
    return pdbx.get_structure(pdbx_file, model=1, include_bonds=True)


@pytest.mark.benchmark
def benchmark_base_pairs(atoms):
    """
    Find all base pairs in a nucleic acid structure.
    """
    struc.base_pairs(atoms)


@pytest.mark.benchmark
def benchmark_base_stacking(atoms):
    """
    Find all stacked bases in a nucleic acid structure.
    """
    struc.base_stacking(atoms)
