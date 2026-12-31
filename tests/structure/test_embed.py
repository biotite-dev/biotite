import itertools
from pathlib import Path
import numpy as np
import pytest
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
from tests.util import data_dir

MOLECULE_PATHS = sorted((data_dir("structure") / "molecules").glob("*.cif"))
# Pairs of atoms that are separated by at most this number of bonds
ALL_PAIRS = None
BONDS_AND_ANGLES = 2


def _load_molecule(path):
    return pdbx.get_component(pdbx.CIFFile.read(path))


def _pairs(atoms, max_bond_separation=ALL_PAIRS):
    """
    Get all pairs of atoms that are separated by at most the given number of bonds.
    """
    atom_count = atoms.array_length()
    if max_bond_separation is None:
        is_pair = np.ones((atom_count, atom_count), dtype=bool)
    else:
        adjacency = atoms.bonds.adjacency_matrix() | np.identity(atom_count, dtype=bool)
        is_pair = np.linalg.matrix_power(adjacency, max_bond_separation)
    return np.argwhere(np.triu(is_pair, k=1))


def _stress(coord, indices, distances, weights):
    return np.sum(weights * (struc.index_distance(coord, indices) - distances) ** 2)


@pytest.mark.parametrize(
    "path, max_bond_separation, seed",
    itertools.product(MOLECULE_PATHS, [ALL_PAIRS, BONDS_AND_ANGLES], range(3)),
    ids=lambda x: x.stem if isinstance(x, Path) else None,
)
def test_reproduce_distances(path, max_bond_separation, seed):
    """
    If the distances are measured in an actual molecule, there are coordinates that
    fulfill all of them.
    Hence, expect that the embedded coordinates reproduce these distances.
    This should also work if only the distances defining the bond lengths and angles
    are given, although the optimization converges more slowly in this case.
    """
    TOLERANCE = 1e-2 if max_bond_separation is ALL_PAIRS else 5e-2

    atoms = _load_molecule(path)
    indices = _pairs(atoms, max_bond_separation)
    ref_distances = struc.index_distance(atoms, indices)

    coord = struc.embed_from_distances(
        indices, ref_distances, rng=np.random.default_rng(seed)
    )

    assert coord.shape == atoms.coord.shape
    test_distances = struc.index_distance(coord, indices)
    assert test_distances.tolist() == pytest.approx(
        ref_distances.tolist(), abs=TOLERANCE
    )


@pytest.mark.parametrize("seed", range(5))
def test_stress_minimum(seed):
    """
    If the distances are inconsistent, the embedded coordinates should minimize the
    weighted squared deviation from them.
    Hence, expect that any small displacement of the atoms increases this deviation.
    The inconsistent distances are created by distorting the distances of an actual
    molecule.
    """
    N_DISPLACEMENTS = 20

    rng = np.random.default_rng(seed)
    atoms = _load_molecule(data_dir("structure") / "molecules" / "TYR.cif")
    indices = _pairs(atoms)
    distances = struc.index_distance(atoms, indices) * rng.uniform(
        0.8, 1.2, len(indices)
    )
    weights = rng.uniform(0.5, 2.0, len(indices))

    coord = struc.embed_from_distances(
        indices, distances, weights, rng=rng, tolerance=1e-12
    )

    stress = _stress(coord, indices, distances, weights)
    for _ in range(N_DISPLACEMENTS):
        displaced_coord = coord + rng.normal(scale=0.05, size=coord.shape)
        assert _stress(displaced_coord, indices, distances, weights) > stress


@pytest.mark.parametrize(
    "variant", ["scaled_weights", "reversed_pairs", "split_pair", "ignored_pair"]
)
def test_equivalent_input(variant):
    """
    Expect the same coordinates for different ways to express the same problem:

    - Only the relative weights matter.
    - The order of the pairs and the order of atoms within a pair is arbitrary.
    - A pair may be given multiple times, splitting its weight.
    - A pair with zero weight has no influence, even if its distance is undefined.
    """
    rng = np.random.default_rng(0)
    atoms = _load_molecule(data_dir("structure") / "molecules" / "TYR.cif")
    indices = _pairs(atoms)
    # Use inconsistent distances, as the weights have no effect otherwise
    distances = struc.index_distance(atoms, indices) * rng.uniform(
        0.8, 1.2, len(indices)
    )
    weights = rng.uniform(0.5, 2.0, len(indices))
    ref_coord = struc.embed_from_distances(
        indices, distances, weights, rng=np.random.default_rng(0)
    )

    if variant == "scaled_weights":
        weights = 10 * weights
    elif variant == "reversed_pairs":
        indices = indices[::-1, ::-1]
        distances = distances[::-1]
        weights = weights[::-1]
    elif variant == "split_pair":
        indices = np.concatenate([indices, indices[:1]])
        distances = np.concatenate([distances, distances[:1]])
        weights = np.concatenate([weights, weights[:1] / 2])
        weights[0] /= 2
    elif variant == "ignored_pair":
        indices = np.concatenate([indices, indices[:1]])
        distances = np.concatenate([distances, [np.nan]])
        weights = np.concatenate([weights, [0]])
    test_coord = struc.embed_from_distances(
        indices, distances, weights, rng=np.random.default_rng(0)
    )

    assert test_coord.flatten().tolist() == pytest.approx(
        ref_coord.flatten().tolist(), abs=1e-3
    )


@pytest.mark.parametrize(
    "path, seed",
    itertools.product(MOLECULE_PATHS, range(3)),
    ids=lambda x: x.stem if isinstance(x, Path) else None,
)
def test_embed_molecule(path, seed):
    """
    The coordinates embedded from the elements and bonds of a molecule should have
    similar bond lengths and bond angles as the reference conformation.
    This is checked via the distances between atoms that are separated by at most two
    bonds.
    """
    TOLERANCE = 0.3

    atoms = _load_molecule(path)
    indices = _pairs(atoms, BONDS_AND_ANGLES)
    ref_distances = struc.index_distance(atoms, indices)

    coord = struc.embed(atoms, rng=np.random.default_rng(seed))

    assert coord.shape == atoms.coord.shape
    test_distances = struc.index_distance(coord, indices)
    assert test_distances.tolist() == pytest.approx(
        ref_distances.tolist(), abs=TOLERANCE
    )


@pytest.mark.parametrize("defect", ["no_bonds", "separate_atom", "unknown_element"])
def test_invalid_molecule(defect):
    """
    Expect an exception, if the bonds of a molecule are missing, if they do not
    connect all atoms or if the typical bond length of an element is unknown.
    """
    atoms = _load_molecule(data_dir("structure") / "molecules" / "TYR.cif")
    if defect == "no_bonds":
        atoms.bonds = None
    elif defect == "separate_atom":
        atoms.bonds.remove_bonds_to(0)
    elif defect == "unknown_element":
        atoms.element[0] = "X"

    with pytest.raises(struc.BadStructureError):
        struc.embed(atoms)


@pytest.mark.parametrize(
    "indices, distances, weights, exception",
    [
        # The two pairs do not share an atom
        ([[0, 1], [2, 3]], [1, 1], [1, 1], ValueError),
        # The pair connecting the other two pairs is ignored
        ([[0, 1], [1, 2], [2, 3]], [1, 1, 1], [1, 0, 1], ValueError),
        # An atom has no defined distance to itself
        ([[0, 1], [1, 1]], [1, 1], [1, 1], ValueError),
        ([[0, 1], [1, 2]], [1, -1], [1, 1], ValueError),
        ([[0, 1], [1, 2]], [1, 1], [1, -1], ValueError),
        ([[0, 1], [1, -1]], [1, 1], [1, 1], IndexError),
    ],
)
def test_invalid_input(indices, distances, weights, exception):
    """
    Expect an exception, if the given distances do not define the relative position
    of all atoms or if they are invalid.
    """
    with pytest.raises(exception):
        struc.embed_from_distances(
            np.array(indices), np.array(distances), np.array(weights)
        )
