import json
import numpy as np
import pytest
import biotite.structure as struc
import biotite.structure.io.pdb as pdb
import biotite.structure.io.pdbx as pdbx
from tests.util import data_dir

# Tolerance for distances that are expected to be equal
DISTANCE_TOLERANCE = 1e-3


def _load_structure(pdb_id):
    pdbx_file = pdbx.BinaryCIFFile.read(
        data_dir("structure") / "pdb" / f"{pdb_id}.bcif"
    )
    atoms = pdbx.get_structure(pdbx_file, model=1, use_author_fields=False)
    return atoms[struc.filter_canonical_amino_acids(atoms) & ~atoms.hetero]


def _probe_distances(atoms, radii, probe_radius, coord, normals):
    """
    Get the distance between the surface of each atom and the probe that touches the
    solvent excluded surface at each given surface point.
    """
    probe_coord = coord + probe_radius * normals
    return (
        struc.distance(probe_coord[:, np.newaxis], atoms.coord[np.newaxis])
        - radii
        - probe_radius
    )


def _count_touched_atoms(atoms, radii, probe_radius, coord, normals):
    """
    Get the number of atoms the probe touches at each given surface point.
    """
    distances = _probe_distances(atoms, radii, probe_radius, coord, normals)
    return np.count_nonzero(np.abs(distances) < DISTANCE_TOLERANCE, axis=1)


def _create_polygon(n_atoms, circumradius):
    """
    Create atoms that form a regular polygon.
    """
    angles = np.linspace(0, 2 * np.pi, n_atoms, endpoint=False)
    corners = np.stack([np.cos(angles), np.sin(angles), np.zeros(n_atoms)], axis=-1)
    return struc.array(
        [
            struc.Atom(coord, res_name="UNK", atom_name="C", element="C")
            for coord in circumradius * corners
        ]
    )


@pytest.fixture(scope="module")
def atoms():
    """
    A small protein without hydrogen atoms.
    """
    atoms = _load_structure("1l2y")
    return atoms[struc.filter_heavy(atoms)]


@pytest.mark.parametrize(
    "surface_function, includes_probe",
    [
        (struc.solvent_accessible_surface, True),
        (struc.solvent_excluded_surface, False),
    ],
)
def test_point_density(surface_function, includes_probe):
    """
    The number of surface points per area should be approximately the given point
    density, independent of the atom radius.
    The surface of a single atom is used for this purpose, as its area is known.
    """
    PROBE_RADIUS = 1.4
    POINT_DENSITY = 15.0

    atom = struc.array([struc.Atom([0, 0, 0], res_name="ALA", atom_name="CA")])
    for radius in np.linspace(1.0, 3.0, 50):
        coord, _, _ = surface_function(
            atom,
            probe_radius=PROBE_RADIUS,
            point_density=POINT_DENSITY,
            vdw_radii=np.array([radius]),
        )
        sphere_radius = radius + PROBE_RADIUS if includes_probe else radius
        density = len(coord) / (4 * np.pi * sphere_radius**2)
        assert density == pytest.approx(POINT_DENSITY, rel=0.1)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("probe_radius", [0.7, 1.4, 2.8])
@pytest.mark.parametrize("use_protein", [False, True])
def test_patch_point_density(atoms, use_protein, probe_radius, seed):
    """
    Each type of patch of the solvent excluded surface should have the given point
    density.
    The type of the patch a point belongs to is given by the number of atoms the
    probe touches at this point.
    The density is measured by the number of points in the vicinity of a point:
    For a uniform density the expected number is the density times the area of a
    disk with the vicinity radius.
    Besides a protein, a minimal system of three atoms with a single probe position
    touching all of them on each side is tested.
    To cover a variety of geometries, the atoms get random radii.
    """
    POINT_DENSITY = 100.0
    VICINITY_RADIUS = 0.3

    rng = np.random.default_rng(seed)
    if use_protein:
        radii = rng.uniform(1.2, 2.2, atoms.array_length())
    else:
        radii = rng.uniform(1.2, 2.2, 3)
        # The triangle is small enough for a probe to touch all three atoms
        atoms = _create_polygon(3, 0.8 * (radii.min() + probe_radius))

    coord, normals, _ = struc.solvent_excluded_surface(
        atoms, probe_radius=probe_radius, point_density=POINT_DENSITY, vdw_radii=radii
    )
    cell_list = struc.CellList(coord, VICINITY_RADIUS)
    counts = np.count_nonzero(cell_list.get_atoms(coord, VICINITY_RADIUS) != -1, axis=1)
    n_touched_atoms = _count_touched_atoms(atoms, radii, probe_radius, coord, normals)

    # Contact, toroidal and concave patches
    for n in (1, 2, 3):
        assert np.median(counts[n_touched_atoms == n]) == pytest.approx(
            POINT_DENSITY * np.pi * VICINITY_RADIUS**2, rel=0.1
        )


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("displacement", [0.0, 1e-4, 1e-2])
@pytest.mark.parametrize("probe_radius", [0.7, 1.4, 2.8])
@pytest.mark.parametrize("n_atoms", [3, 4, 5, 6])
def test_concave_area(n_atoms, probe_radius, displacement, seed):
    """
    The number of points on a concave patch of the solvent excluded surface should
    reflect the area of the patch.
    The area is known for atoms with the same radius that form a regular polygon:
    As the probe touches all atoms simultaneously, the patch is a regular spherical
    polygon on the probe.
    For more than three atoms an arbitrarily small displacement of an atom changes
    which atoms the probe touches.
    Hence, the atoms are also randomly displaced by a distance that is too small to
    change the area notably.
    """
    POINT_DENSITY = 500.0

    rng = np.random.default_rng(seed)
    radius = rng.uniform(1.2, 2.2)
    # With this size the probes on both sides of the polygon do not overlap
    atoms = _create_polygon(n_atoms, radius)
    atoms.coord += displacement * rng.uniform(-1, 1, (n_atoms, 3))
    radii = np.full(n_atoms, radius)

    coord, normals, _ = struc.solvent_excluded_surface(
        atoms, probe_radius=probe_radius, point_density=POINT_DENSITY, vdw_radii=radii
    )
    n_touched_atoms = _count_touched_atoms(atoms, radii, probe_radius, coord, normals)
    n_concave_points = np.count_nonzero(n_touched_atoms >= 3)

    # The angle between the polygon axis and the direction from the probe to an atom
    polar_angle = np.arcsin(radius / (radius + probe_radius))
    # The angle at each corner of the spherical polygon
    corner_angle = 2 * np.arctan(1 / (np.tan(np.pi / n_atoms) * np.cos(polar_angle)))
    area = (n_atoms * corner_angle - (n_atoms - 2) * np.pi) * probe_radius**2
    # There is one patch on each side of the polygon
    assert n_concave_points == pytest.approx(2 * area * POINT_DENSITY, rel=0.03)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("probe_radius", [0.7, 1.4, 2.8])
def test_probe_position(atoms, probe_radius, seed):
    """
    A probe that touches the solvent excluded surface at a surface point should not
    overlap with any atom.
    Furthermore, it should touch the atom the point belongs to, or at least two
    atoms if the point is part of the reentrant surface.
    Finally, no other surface point should lie inside the probe, as the probe volume
    is not part of the molecule.
    To cover a variety of geometries, the atoms get random radii.
    """
    rng = np.random.default_rng(seed)
    radii = rng.uniform(1.2, 2.2, atoms.array_length())

    coord, normals, index = struc.solvent_excluded_surface(
        atoms, probe_radius=probe_radius, vdw_radii=radii
    )
    probe_coord = coord + probe_radius * normals
    distances = _probe_distances(atoms, radii, probe_radius, coord, normals)
    is_reentrant = index == -1

    assert np.linalg.norm(normals, axis=1) == pytest.approx(1.0, abs=1e-5)
    assert np.all(distances > -DISTANCE_TOLERANCE)
    assert np.all(
        np.abs(distances[~is_reentrant, index[~is_reentrant]]) < DISTANCE_TOLERANCE
    )
    n_touched_atoms = _count_touched_atoms(atoms, radii, probe_radius, coord, normals)
    assert np.all(n_touched_atoms[is_reentrant] >= 2)
    # Points at the boundary between two surface patches may lie marginally inside
    # the probe of the adjacent patch
    cell_list = struc.CellList(probe_coord, probe_radius)
    points_in_probe = cell_list.get_atoms(coord, probe_radius - 10 * DISTANCE_TOLERANCE)
    assert not np.any(points_in_probe != -1)


@pytest.mark.parametrize("vdw_radii", ["ProtOr", "Single"])
def test_small_probe(vdw_radii):
    """
    For a negligibly small probe the solvent excluded surface should be the same as
    the solvent accessible surface and there should be no reentrant surface.
    """
    PROBE_RADIUS = 1e-3

    atoms = _load_structure("1l2y")
    ref_coord, ref_normals, ref_index = struc.solvent_accessible_surface(
        atoms, probe_radius=PROBE_RADIUS, vdw_radii=vdw_radii
    )
    test_coord, test_normals, test_index = struc.solvent_excluded_surface(
        atoms, probe_radius=PROBE_RADIUS, vdw_radii=vdw_radii
    )

    assert test_index.tolist() == ref_index.tolist()
    assert not np.any(test_index == -1)
    assert test_normals.tolist() == ref_normals.tolist()
    assert np.allclose(test_coord, ref_coord, atol=2 * PROBE_RADIUS)


@pytest.mark.parametrize("pdb_id", ["1l2y", "1gya"])
def test_sasa_consistency(pdb_id):
    """
    Check that SASA computation for a single model reproduces results from MDTraj.
    """
    # Load precomputed hydrogen bond triplets from MDTraj
    with open(data_dir("structure") / "misc" / "sasa.json") as file:
        ref_data = json.load(file)
    ref_sasa = np.array(ref_data[pdb_id])

    file = pdb.PDBFile.read(data_dir("structure") / "pdb" / f"{pdb_id}.pdb")
    array = file.get_structure(model=1)
    test_sasa = struc.sasa(array, vdw_radii="Single", point_number=5000)

    # Assert that all atoms have less than 10% SASA difference
    assert np.all(np.isclose(test_sasa, ref_sasa, rtol=1e-1, atol=1e-1))
    # Assert that more than 98% of atoms have less than 1% SASA difference
    assert (
        np.count_nonzero(np.isclose(test_sasa, ref_sasa, rtol=1e-2, atol=1e-1))
        / len(test_sasa)
        > 0.98
    )


@pytest.mark.parametrize("pdb_id", ["1l2y", "1gya"])
def test_sasa_coarse_grained(pdb_id):
    """
    The SASA of a residue should be similar, irrespective of whether hydrogen atoms
    are included implicitly in the radii of the heavy atoms (*ProtOr*) or
    explicitly as separate atoms (*Single*).
    """
    file = pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / f"{pdb_id}.bcif")
    array = pdbx.get_structure(file, model=1)
    array = array[struc.filter_amino_acids(array)]
    sasa = struc.apply_residue_wise(
        array, struc.sasa(array, vdw_radii="ProtOr"), np.nansum
    )
    sasa_exp = struc.apply_residue_wise(
        array, struc.sasa(array, vdw_radii="Single"), np.nansum
    )

    # Assert that more than 90% of atoms
    # have less than 10% SASA difference
    assert (
        np.count_nonzero(np.isclose(sasa, sasa_exp, rtol=1e-1, atol=1)) / len(sasa)
        > 0.9
    )
    # Assert that more than 98% of atoms
    # have less than 40% SASA difference
    assert (
        np.count_nonzero(np.isclose(sasa, sasa_exp, rtol=4e-1, atol=1)) / len(sasa)
        > 0.98
    )


@pytest.mark.parametrize("vdw_radii", ["ProtOr", "Single"])
def test_sasa_from_surface(vdw_radii):
    """
    As each surface point represents the same area, the number of points on the
    solvent accessible surface of an atom should reflect its SASA.
    """
    POINT_DENSITY = 100.0

    atoms = _load_structure("1l2y")
    ref_sasa = struc.sasa(atoms, vdw_radii=vdw_radii, point_number=5000)
    # Atoms that are not part of the SASA calculation, e.g. hydrogen atoms
    ref_sasa[np.isnan(ref_sasa)] = 0

    _, _, index = struc.solvent_accessible_surface(
        atoms, vdw_radii=vdw_radii, point_density=POINT_DENSITY
    )
    test_sasa = np.bincount(index, minlength=atoms.array_length()) / POINT_DENSITY

    assert np.allclose(test_sasa, ref_sasa, rtol=0.05, atol=0.5)
    assert np.sum(test_sasa) == pytest.approx(np.sum(ref_sasa), rel=0.01)


@pytest.mark.parametrize("pdb_id", ["1igy", "1ncb", "4zxb", "5zng"])
def test_shape_complementarity_consistency(pdb_id):
    """
    Check that the shape complementarity reproduces the results from the
    `shape-complementarity` package.
    As the result depends on the atom radii, the same radii are used.
    """
    with open(data_dir("structure") / "sc" / "sc.json") as file:
        ref_data = json.load(file)
    ref_sc = ref_data["sc"][pdb_id]["value"]

    atoms = _load_structure(pdb_id)
    # The reference values were computed without hydrogen atoms
    atoms = atoms[struc.filter_heavy(atoms)]
    chains = [
        atoms[np.isin(atoms.chain_id, chain_ids)]
        for chain_ids in ref_data["sc"][pdb_id]["chains"]
    ]
    radii = tuple(
        np.array(
            [
                ref_data["radii"][res_name][atom_name]
                for res_name, atom_name in zip(chain.res_name, chain.atom_name)
            ]
        )
        for chain in chains
    )
    test_sc = struc.shape_complementarity(*chains, vdw_radii=radii)

    assert test_sc == pytest.approx(ref_sc, abs=0.02)


@pytest.mark.parametrize("seed", range(5))
def test_shape_complementarity_invariance(seed):
    """
    The shape complementarity should neither depend on the order of the two molecules
    nor on their position and orientation.
    However, small deviations are expected in the latter case, as the surface points
    are placed differently.
    """
    atoms = _load_structure("5zng")
    chain_1 = atoms[atoms.chain_id == "A"]
    chain_2 = atoms[atoms.chain_id == "B"]
    ref_sc = struc.shape_complementarity(chain_1, chain_2)

    assert struc.shape_complementarity(chain_2, chain_1) == pytest.approx(ref_sc)

    rng = np.random.default_rng(seed)
    atoms = struc.rotate(atoms, rng.uniform(0, 2 * np.pi, 3))
    atoms = struc.translate(atoms, rng.uniform(-100, 100, 3))
    chain_1 = atoms[atoms.chain_id == "A"]
    chain_2 = atoms[atoms.chain_id == "B"]
    test_sc = struc.shape_complementarity(chain_1, chain_2)

    assert test_sc == pytest.approx(ref_sc, abs=0.02)


def test_shape_complementarity_without_interface():
    """
    Molecules that are not in contact with each other have no shape complementarity.
    """
    atoms = _load_structure("1l2y")
    distant_atoms = struc.translate(atoms, [100, 0, 0])

    assert np.isnan(struc.shape_complementarity(atoms, distant_atoms))
