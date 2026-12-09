import json
import sys
from contextlib import contextmanager
import numpy as np
import pytest
import biotite.structure.io.gro as gro
from biotite.structure.box import vectors_from_unitcell
from biotite.structure.rdf import rdf
from tests.util import data_dir

TEST_FILE = data_dir("structure") / "waterbox.gro"


def test_rdf_consistency():
    """
    Check that oxygen RDF for a box of water reproduces results from MDTraj.
    """
    INTERVAL = [0, 10]
    N_BINS = 100

    # Load precomputed RDF from MDTraj
    with open(data_dir("structure") / "misc" / "rdf.json") as file:
        ref_data = json.load(file)
    ref_bins = ref_data["bins"]
    ref_g_r = ref_data["g_r"]

    gro_file = gro.GROFile.read(TEST_FILE)
    stack = gro_file.get_structure()
    # Calculate oxygen RDF for water
    oxygen = stack[:, stack.atom_name == "OW"]
    test_bins, test_g_r = rdf(
        oxygen[:, 0].coord, oxygen, interval=INTERVAL, bins=N_BINS, periodic=False
    )

    assert test_bins.tolist() == pytest.approx(ref_bins)
    assert test_g_r.tolist() == pytest.approx(ref_g_r, rel=0.01)


def test_rdf_bins():
    """
    Test if RDF produces correct bin ranges.
    """
    stack = gro.GROFile.read(TEST_FILE).get_structure()
    center = stack[:, 0]
    num_bins = 44
    bin_range = (0, 11.7)
    bins, g_r = rdf(center, stack, bins=num_bins, interval=bin_range)
    assert len(bins) == num_bins
    assert bins[0] > bin_range[0]
    assert bins[1] < bin_range[1]


def test_rdf_with_selection():
    """
    Test if the selection argument of rdf function works as expected.
    """
    stack = gro.GROFile.read(TEST_FILE).get_structure()

    # calculate oxygen RDF for water with and without a selection
    oxygen = stack[:, stack.atom_name == "OW"]
    interval = np.array([0, 10])
    n_bins = 100
    sele = (stack.atom_name == "OW") & (stack.res_id >= 3)
    bins, g_r = rdf(
        oxygen[:, 0].coord,
        stack,
        selection=sele,
        interval=interval,
        bins=n_bins,
        periodic=False,
    )

    nosel_bins, nosel_g_r = rdf(
        oxygen[:, 0].coord,
        oxygen[:, 1:],
        interval=interval,
        bins=n_bins,
        periodic=False,
    )

    assert np.allclose(bins, nosel_bins)
    assert np.allclose(g_r, nosel_g_r)


def test_rdf_atom_argument():
    """
    Test if the first argument allows using AtomArrayStack.
    """
    stack = gro.GROFile.read(TEST_FILE).get_structure()

    # calculate oxygen RDF for water with and without a selection
    oxygen = stack[:, stack.atom_name == "OW"]
    interval = np.array([0, 10])
    n_bins = 100

    bins, g_r = rdf(oxygen[:, 0], stack, interval=interval, bins=n_bins, periodic=False)

    atom_bins, atoms_g_r = rdf(
        oxygen[:, 0].coord, stack, interval=interval, bins=n_bins, periodic=False
    )

    assert np.allclose(g_r, atoms_g_r)


def test_rdf_multiple_center():
    """
    Test if the first argument allows using multiple centers.
    """
    stack = gro.GROFile.read(TEST_FILE).get_structure()

    # calculate oxygen RDF for water with and without a selection
    oxygen = stack[:, stack.atom_name == "OW"]
    interval = np.array([0, 10])
    n_bins = 100

    # averaging individual calculations
    bins1, g_r1 = rdf(
        oxygen[:, 1].coord,
        oxygen[:, 2:],
        interval=interval,
        bins=n_bins,
        periodic=False,
    )
    bins2, g_r2 = rdf(
        oxygen[:, 0].coord,
        oxygen[:, 2:],
        interval=interval,
        bins=n_bins,
        periodic=False,
    )
    mean = np.mean([g_r1, g_r2], axis=0)

    # this should give the same result as averaging for oxygen 0 and 1
    bins, g_r = rdf(
        oxygen[:, 0:2].coord,
        oxygen[:, 2:],
        interval=interval,
        bins=n_bins,
        periodic=False,
    )

    assert np.allclose(g_r, mean, rtol=0.0001)


def test_rdf_box():
    """
    Test correct use of simulation boxes.
    """
    stack = gro.GROFile.read(TEST_FILE).get_structure()
    box = vectors_from_unitcell(1, 1, 1, 90, 90, 90)
    box_stack = np.repeat(box[np.newaxis, :, :], len(stack), axis=0)

    # Use box attribute of stack
    rdf(stack[:, 0], stack)
    # Test proper stacking of single AtomArrays -> Use box attribute
    rdf(stack[0, 0], stack[0])

    # Use box attribute and don't fail because stack has no box
    stack.box = None
    rdf(stack[:, 0], stack, box=box_stack)

    # Fail if no box is present
    with pytest.raises(ValueError):
        rdf(stack[:, 0], stack)

    # Fail if box is of wrong size
    with pytest.raises(ValueError):
        rdf(stack[:, 0], stack, box=box)

    # Reshape (3,3) boxes to (1,3,3) to match stacked input AtomArrays
    rdf(stack[0, 0], stack[0], box=box)


def test_rdf_normalized():
    """
    Assert that the RDF tail is normalized to 1.
    """
    test_file = TEST_FILE
    stack = gro.GROFile.read(test_file).get_structure()

    # calculate oxygen RDF for water
    oxygen = stack[:, stack.atom_name == "OW"]
    interval = np.array([0, 5])
    n_bins = 100

    bins, g_r = rdf(oxygen.coord, oxygen, interval=interval, bins=n_bins, periodic=True)
    assert np.allclose(g_r[-10:], np.ones(10), atol=0.1)


def test_rdf_use_cell_list_equivalence():
    """
    The RDF result must not depend on whether a cell list is used for
    finding the considered atom pairs.
    """
    stack = gro.GROFile.read(TEST_FILE).get_structure()
    oxygen = stack[:, stack.atom_name == "OW"]

    for periodic in (False, True):
        for interval in ((0, 5), (0, 13)):
            bins_cl, g_r_cl = rdf(
                oxygen.coord,
                oxygen,
                interval=interval,
                bins=50,
                periodic=periodic,
                use_cell_list=True,
            )
            bins_bf, g_r_bf = rdf(
                oxygen.coord,
                oxygen,
                interval=interval,
                bins=50,
                periodic=periodic,
                use_cell_list=False,
            )
            assert np.array_equal(bins_cl, bins_bf)
            assert np.array_equal(g_r_cl, g_r_bf)


def test_rdf_use_cell_list_heuristic():
    """
    For a small number of centers the RDF is calculated without a cell
    list, for a large number of centers a cell list is used (#307).
    """
    stack = gro.GROFile.read(TEST_FILE).get_structure()
    oxygen = stack[:, stack.atom_name == "OW"]

    # A single center is not worth the cell list creation
    with record_cell_list_usage() as usages:
        rdf(oxygen[:, 0].coord, oxygen, interval=(0, 5), bins=50)
    assert usages == []

    # Using all atoms as centers amortizes the cell list creation
    with record_cell_list_usage() as usages:
        rdf(oxygen.coord, oxygen, interval=(0, 5), bins=50)
    assert usages == [True] * oxygen.stack_depth()


@contextmanager
def record_cell_list_usage():
    """
    Record the creation of each :class:`CellList` within the wrapped
    code.
    """
    usages = []
    rdf_module = sys.modules["biotite.structure.rdf"]
    original = rdf_module.CellList

    class Recording:
        Result = original.Result

        def __init__(self, *args, **kwargs):
            usages.append(True)
            self._inner = original(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    rdf_module.CellList = Recording
    try:
        yield usages
    finally:
        rdf_module.CellList = original
