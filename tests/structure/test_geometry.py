import json
import numpy as np
import pytest
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
from tests.util import data_dir


def test_distance():
    coord1 = struc.coord([0, 1, 1])
    coord2 = struc.coord([0, 2, 2])
    assert struc.distance(coord1, coord2) == pytest.approx(np.sqrt(2))


@pytest.mark.parametrize("indexed", [False, True])
def test_distance_masked_coordinates(indexed):
    coords = np.ma.array(
        [[0, 0, 0], [3, 4, 12], [1, 2, 3]],
        dtype=np.float32,
        mask=[[False, False, False], [False, False, True], [True, True, True]],
    )
    pairs = np.array([[0, 1], [0, 2]])
    if indexed:
        result = struc.index_distance(coords, pairs)
    else:
        result = struc.distance(coords[pairs[:, 0]], coords[pairs[:, 1]])
    np.testing.assert_array_equal(np.ma.getmaskarray(result), [False, True])
    np.testing.assert_array_equal(result.compressed(), [5.0])


@pytest.mark.parametrize("indexed", [False, True])
def test_distance_ndarray_subclass(indexed):
    class Coordinates(np.ndarray):
        def __array_function__(self, func, types, args, kwargs):
            return NotImplemented

    coords = np.array([[0, 0, 0], [3, 4, 0]], dtype=np.float32).view(Coordinates)
    if indexed:
        result = struc.index_distance(coords, np.array([[0, 1]]))
    else:
        result = struc.distance(coords[:1], coords[1:])
    np.testing.assert_array_equal(np.asarray(result), [5.0])


def test_centroid():
    coord = struc.coord([[1, 1, 1], [0, -1, -1], [-1, 0, 0]])
    assert struc.centroid(coord).tolist() == [0, 0, 0]


def test_angle():
    coord1 = struc.coord([0, 0, 1])
    coord2 = struc.coord([0, 0, 0])
    coord3 = struc.coord([0, 1, 1])
    assert struc.angle(coord1, coord2, coord3) == pytest.approx(0.25 * np.pi)


def test_dihedral():
    coord1 = struc.coord([-0.5, -1, 0])
    coord2 = struc.coord([0, 0, 0])
    coord3 = struc.coord([1, 0, 0])
    coord4 = struc.coord([0, 0, -1])
    assert struc.dihedral(coord1, coord2, coord3, coord4) == pytest.approx(0.5 * np.pi)


@pytest.mark.parametrize("multi_model", [False, True])
def test_dihedral_backbone_general(multi_model):
    stack = pdbx.get_structure(
        pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / "1l2y.bcif")
    )
    n_models = stack.stack_depth()
    n_res = stack.res_id[-1]

    if multi_model:
        atoms = stack
        expected_shape = (n_models, n_res)
    else:
        atoms = stack[0]
        expected_shape = (n_res,)
    # Test array
    phi, psi, omega = struc.dihedral_backbone(atoms)
    assert phi.shape == expected_shape
    assert psi.shape == expected_shape
    assert omega.shape == expected_shape
    _assert_plausible_omega(omega)


def _assert_plausible_omega(omega):
    # Remove nan values
    omega = omega.flatten()
    omega = np.abs(omega[~np.isnan(omega)])
    # Omega should be always approximately pi
    assert omega.tolist() == pytest.approx([np.pi] * len(omega), rel=0.6)


@pytest.mark.parametrize("multi_model", [False, True])
def test_dihedral_backbone_consistency(multi_model):
    """
    Check if the computed dihedral angles are equal to the reference computed with
    MDTraj.
    """
    with open(data_dir("structure") / "misc" / "dihedrals.json") as file:
        ref_dihedrals = json.load(file)
        ref_phi = np.array(ref_dihedrals["phi"])
        ref_psi = np.array(ref_dihedrals["psi"])
        ref_omega = np.array(ref_dihedrals["omega"])

    pdbx_file = pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / "1l2y.bcif")
    atoms = pdbx.get_structure(pdbx_file, model=1)
    if multi_model:
        # Use models with equal coordinates
        atoms = struc.stack([atoms] * 2)

    test_phi, test_psi, test_ome = struc.dihedral_backbone(atoms)

    if multi_model:
        assert np.array_equal(test_phi[1], test_phi[0], equal_nan=True)
        assert np.array_equal(test_psi[1], test_psi[0], equal_nan=True)
        assert np.array_equal(test_ome[1], test_ome[0], equal_nan=True)
        test_phi = test_phi[0]
        test_psi = test_psi[0]
        test_ome = test_ome[0]
    assert test_phi == pytest.approx(ref_phi, abs=1e-3, nan_ok=True)
    assert test_psi == pytest.approx(ref_psi, abs=1e-3, nan_ok=True)
    assert test_ome == pytest.approx(ref_omega, abs=1e-3, nan_ok=True)


@pytest.mark.parametrize("multi_model", [False, True])
@pytest.mark.parametrize(
    "function_name", ["dihedral_backbone", "nucleotide_dihedral_backbone"]
)
def test_dihedral_backbone_chain_break(function_name, multi_model):
    """
    :func:`dihedral_backbone()` and :func:`nucleotide_dihedral_backbone()`
    must not compute dihedral angles across a chain break, i.e. two
    residues that are positionally adjacent in the :class:`AtomArray` but
    not actually bonded.
    This is simulated by taking two unrelated fragments of the same chain
    and translating one of them far away, while keeping the residue IDs
    perfectly continuous, to ensure the detection is based on the actual
    bond distance and not on residue numbering.
    """
    if function_name == "dihedral_backbone":
        pdb_id = "1l2y"
        angle_names = ["phi", "psi", "omega"]
        # The angles reaching into the following residue and the angle
        # reaching back into the preceding one
        trailing_names = ["psi", "omega"]
        leading_name = "phi"
    else:
        pdb_id = "4p5j"
        angle_names = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
        trailing_names = ["epsilon", "zeta"]
        leading_name = "alpha"

    pdbx_file = pdbx.BinaryCIFFile.read(
        data_dir("structure") / "pdb" / f"{pdb_id}.bcif"
    )
    # The residue IDs below refer to the author fields
    atoms = pdbx.get_structure(pdbx_file, model=1, use_author_fields=True)
    if function_name == "nucleotide_dihedral_backbone":
        atoms = atoms[struc.filter_canonical_nucleotides(atoms)]

    fragment_1 = atoms[np.isin(atoms.res_id, [1, 2])].copy()
    fragment_2 = atoms[np.isin(atoms.res_id, [15, 16])].copy()
    # Renumber so residue IDs are contiguous with `fragment_1`, although
    # the two fragments are not physically connected
    fragment_2.res_id = fragment_2.res_id - 15 + 3
    fragment_2.coord = fragment_2.coord + np.array([1000, 0, 0], dtype=np.float32)
    combined = fragment_1 + fragment_2
    if multi_model:
        combined = struc.stack([combined] * 2)

    angles = dict(
        zip(angle_names, getattr(struc, function_name)(combined), strict=True)
    )

    # The junction between residue index 1 (res_id 2) and residue index 2
    # (res_id 3) is not an actual bond -> angles spanning it must be NaN
    for name in trailing_names:
        assert np.all(np.isnan(angles[name][..., 1]))
    assert np.all(np.isnan(angles[leading_name][..., 2]))
    # All other angles within a fragment are unaffected and must remain
    # finite
    for name in trailing_names:
        assert np.all(np.isfinite(angles[name][..., 0]))
        assert np.all(np.isfinite(angles[name][..., 2]))
    assert np.all(np.isfinite(angles[leading_name][..., 1]))
    assert np.all(np.isfinite(angles[leading_name][..., 3]))


@pytest.mark.parametrize("multi_model", [False, True])
def test_dihedral_side_chain_consistency(multi_model):
    """
    Check if the computed dihedral angles are equal to the reference computed with
    MDTraj.
    """
    with open(data_dir("structure") / "misc" / "dihedrals.json") as file:
        ref_dihedrals = json.load(file)
        ref_chi = np.stack(
            [
                np.array(ref_dihedrals[name])
                for name in ("chi1", "chi2", "chi3", "chi4")
            ],
            axis=-1,
        )

    pdbx_file = pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / "1l2y.bcif")
    atoms = pdbx.get_structure(pdbx_file, model=1)
    if multi_model:
        # Use models with equal coordinates
        atoms = struc.stack([atoms] * 2)

    test_chi = struc.dihedral_side_chain(atoms)

    if multi_model:
        assert np.array_equal(test_chi[1], test_chi[0], equal_nan=True)
        test_chi = test_chi[0]
    assert test_chi == pytest.approx(ref_chi, abs=1e-3, nan_ok=True)


@pytest.mark.parametrize("multi_model", [False, True])
def test_nucleotide_dihedral_consistency(multi_model):
    """
    Check if the computed nucleotide dihedral angles via
    :func:`nucleotide_dihedral_backbone()` and :func:`nucleotide_dihedral_side_chain()`
    are equal to the reference computed with ``barnaba``.
    """
    with open(data_dir("structure") / "misc" / "nucleotide_dihedrals.json") as file:
        ref_dihedrals = json.load(file)

    pdbx_file = pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / "4p5j.bcif")
    atoms = pdbx.get_structure(pdbx_file, model=1)
    if multi_model:
        atoms = struc.stack([atoms] * 2)
    # `barnaba` only outputs values for canonical nucleotides
    # -> filter them here as well for consistency
    atoms = atoms[..., struc.filter_canonical_nucleotides(atoms)]

    test_bb_angles = struc.nucleotide_dihedral_backbone(atoms)
    test_chi = struc.nucleotide_dihedral_side_chain(atoms)
    test_angles = test_bb_angles + (test_chi,)

    if multi_model:
        for angle in test_angles:
            assert np.array_equal(angle[1], angle[0], equal_nan=True)
        test_angles = tuple(angle[0] for angle in test_angles)

    for angle_name, test_angle in zip(
        ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "chi"], test_angles
    ):
        ref_angle = np.array(ref_dihedrals[angle_name])
        assert test_angle == pytest.approx(ref_angle, abs=1e-3, nan_ok=True)


def test_nucleotide_dihedrals_full_structure():
    """
    :func:`nucleotide_dihedral_backbone()` and :func:`nucleotide_dihedral_side_chain()`
    should be able to run on structures with non-canonical nucleotides.
    For non-nucleotide residues all angles should be NaN.
    """
    # `4p5j` contains a non-canonical nucleotide at the terminus
    pdbx_file = pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / "4p5j.bcif")
    atoms = pdbx.get_structure(pdbx_file, model=1)
    # This mask will also include the non-canonical nucleotide
    nucleotide_mask = struc.filter_nucleotides(atoms[struc.get_residue_starts(atoms)])

    bb_angles = np.stack(struc.nucleotide_dihedral_backbone(atoms), axis=-1)
    chi_angles = struc.nucleotide_dihedral_side_chain(atoms)

    # For nucleotide residues the dihedral angles should be defined
    # (with exception of some backbone angles, as they are missing at the termini)
    assert np.all(np.isfinite(bb_angles[nucleotide_mask]).any(axis=-1))
    assert np.all(np.isfinite(chi_angles[nucleotide_mask]))
    # For non-nucleotide residues all angles should be NaN
    assert np.all(np.isnan(bb_angles[~nucleotide_mask]))
    assert np.all(np.isnan(chi_angles[~nucleotide_mask]))


def test_index_distance_non_periodic():
    """
    Without PBC the result should be equal to the normal distance
    calculation.
    """
    array = pdbx.get_structure(
        pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / "3o5r.bcif"), model=1
    )
    ref_dist = struc.distance(
        array.coord[np.newaxis, :, :], array.coord[:, np.newaxis, :]
    ).flatten()
    length = array.array_length()
    dist = struc.index_distance(
        array,
        indices=np.stack(
            [np.repeat(np.arange(length), length), np.tile(np.arange(length), length)],
            axis=1,
        ),
    )
    assert np.allclose(dist, ref_dist)


@pytest.mark.parametrize(
    "shift",
    [np.array([10, 20, 30]), np.array([-8, 12, 28]), np.array([0, 99, 54])],
)
@pytest.mark.parametrize(
    "angles",
    [
        np.array([90, 90, 90]),
        np.array([50, 90, 90]),
        np.array([90, 90, 120]),
        np.array([60, 60, 60]),
    ],
)
def test_index_distance_periodic(shift, angles):
    """
    The PBC aware computation, should give the same results,
    irrespective of which atoms are centered in the box
    """
    array = pdbx.get_structure(
        pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / "3o5r.bcif"), model=1
    )
    # Use a box based on the boundaries of the structure
    # '+1' to add a margin
    boundaries = np.max(array.coord, axis=0) - np.min(array.coord, axis=0) + 1
    angles = np.deg2rad(angles)
    array.box = struc.vectors_from_unitcell(
        boundaries[0], boundaries[1], boundaries[2], angles[0], angles[1], angles[2]
    )

    length = array.array_length()
    # All-to-all indices
    dist_indices = np.stack(
        [np.repeat(np.arange(length), length), np.tile(np.arange(length), length)],
        axis=1,
    )
    # index_distance() creates a large ndarray
    try:
        ref_dist = struc.index_distance(array, dist_indices, periodic=True)
    except MemoryError:
        pytest.skip("Not enough memory")

    # Compare with shifted variant
    array.coord += shift
    array.coord = struc.move_inside_box(array.coord, array.box)
    # index_distance() creates a large ndarray
    try:
        test_dist = struc.index_distance(array, dist_indices, periodic=True)
    except MemoryError:
        pytest.skip("Not enough memory")
    assert np.allclose(test_dist, ref_dist, atol=2e-5)


def test_index_functions():
    """
    The `index_xxx()` functions should give the same result as the
    corresponding `xxx` functions.
    """
    stack = pdbx.get_structure(
        pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / "1l2y.bcif")
    )
    array = stack[0]
    # Test for atom array, stack and raw coordinates
    samples = (array, stack, struc.coord(array), struc.coord(stack))
    # Generate random indices
    rng = np.random.default_rng(42)
    indices = rng.integers(array.array_length(), size=(100, 4), dtype=int)
    for sample in samples:
        if isinstance(sample, np.ndarray):
            atoms1 = sample[..., indices[:, 0], :]
            atoms2 = sample[..., indices[:, 1], :]
            atoms3 = sample[..., indices[:, 2], :]
            atoms4 = sample[..., indices[:, 3], :]
        else:
            atoms1 = sample[..., indices[:, 0]]
            atoms2 = sample[..., indices[:, 1]]
            atoms3 = sample[..., indices[:, 2]]
            atoms4 = sample[..., indices[:, 3]]
        assert np.allclose(
            struc.displacement(atoms1, atoms2),
            struc.index_displacement(sample, indices[:, :2]),
            atol=1e-5,
        )
        assert np.allclose(
            struc.distance(atoms1, atoms2),
            struc.index_distance(sample, indices[:, :2]),
            atol=1e-5,
        )
        assert np.allclose(
            struc.angle(atoms1, atoms2, atoms3),
            struc.index_angle(sample, indices[:, :3]),
            atol=1e-5,
        )
        assert np.allclose(
            struc.dihedral(atoms1, atoms2, atoms3, atoms4),
            struc.index_dihedral(sample, indices[:, :4]),
            atol=1e-5,
        )
