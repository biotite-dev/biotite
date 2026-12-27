"""
This module provides functions for embedding atoms in 3D space, i.e. for finding
atom coordinates that fulfill given geometric restraints.
"""

__name__ = "biotite.structure"
__author__ = "Patrick Kunzmann"
__all__ = ["embed", "embed_from_distances"]

import numpy as np
from biotite.structure.atoms import AtomArray
from biotite.structure.bonds import BondList, BondType
from biotite.structure.connect import _COVALENT_RADII, find_connected
from biotite.structure.error import BadStructureError
from biotite.structure.util import vector_dot
from biotite.typing import C2, XYZ, K, N, NDArray1, NDArray2
from biotite.util import map_unique

# Standard deviation of the random displacement added to the estimated initial
# coordinates, relative to the root mean square of the target distances
_NOISE_SCALE = 1e-4
# The decrease of the bond length (in Å) for a ten-fold increase of the bond order
_BOND_ORDER_SHORTENING = 0.6
# Aromatic bonds are delocalized, so their bond order is between single and double
_BOND_ORDERS = np.ones(len(BondType))
_BOND_ORDERS[BondType.DOUBLE] = 2
_BOND_ORDERS[[BondType.TRIPLE, BondType.AROMATIC_TRIPLE]] = 3
_BOND_ORDERS[BondType.QUADRUPLE] = 4
_BOND_ORDERS[
    [BondType.AROMATIC_SINGLE, BondType.AROMATIC_DOUBLE, BondType.AROMATIC]
] = 1.5
_TETRAHEDRAL_ANGLE = np.arccos(-1 / 3)


def embed(
    atoms: AtomArray[N], rng: np.random.Generator | None = None
) -> NDArray2[N, XYZ, np.float32]:
    r"""
    Find atom coordinates for a molecule based on its elements and bonds.

    The coordinates are chosen to reproduce typical bond lengths and bond angles
    via :func:`embed_from_distances()`.

    Parameters
    ----------
    atoms : AtomArray, shape=(n,)
        The molecule to find coordinates for.
        Only its ``element`` annotation and its :class:`BondList` are taken into
        account, i.e. its coordinates are ignored.
        All atoms must be connected with each other via bonds.
    rng : numpy.random.Generator, optional
        The random number generator used for the displacement of the initial
        coordinates.
        Provide a seeded generator to obtain reproducible results.
        By default a new unseeded generator is used.

    Returns
    -------
    coord : ndarray, shape=(n,3), dtype=np.float32
        The embedded coordinates, centered at the origin.

    See Also
    --------
    embed_from_distances : Find coordinates for custom distances.

    Notes
    -----
    The length of a bond is the sum of the covalent radii :footcite:`Cordero2008`
    of the bonded atoms, shortened by :math:`0.6 \log_{10} n` Å for the bond
    order :math:`n` :footcite:`Pauling1947`.
    The angle between the bonds of an atom is

    - 180° for an atom with two bonds whose orders sum up to at least four,
    - 120° for other atoms with a multiple or aromatic bond and for nitrogen atoms
      bonded to such an atom, if they have at most three bonds,
    - 109.5° for all other atoms.

    Deviating from this, the angles within a ring of up to five atoms are those of
    a regular polygon and the other angles at a planar atom of such a ring are
    enlarged accordingly.
    Each bond angle is expressed as distance between the two outer atoms.

    The bond lengths and angles are the only restraints.
    Hence, the torsion angles are arbitrary, also those about double bonds,
    and aromatic rings are only approximately planar.
    Likewise, neither the chirality nor the *cis*/*trans* configuration is
    controlled and atoms separated by more than two bonds may overlap.

    References
    ----------

    .. footbibliography::

    Examples
    --------

    >>> molecule = residue("TYR")
    >>> coord = embed(molecule, rng=np.random.default_rng(0))
    >>> # The bond lengths are similar to the ones in the reference conformation
    >>> bonds = molecule.bonds.as_array()[:, :2]
    >>> deviation = index_distance(coord, bonds) - index_distance(molecule, bonds)
    >>> print(f"{np.abs(deviation).max():.2f}")
    0.08
    """
    if not isinstance(atoms, AtomArray):
        raise TypeError(f"Expected 'AtomArray', not '{type(atoms).__name__}'")
    if atoms.bonds is None:
        raise BadStructureError("The input structure must have an associated BondList")
    if not np.all(find_connected(atoms.bonds, 0, as_mask=True)):
        raise BadStructureError("The atoms are not connected to a single molecule")
    indices, distances = _ideal_distances(atoms.element, atoms.bonds)
    return embed_from_distances(indices, distances, rng=rng)


def embed_from_distances(
    indices: NDArray2[K, C2, np.integer],
    distances: NDArray1[K, np.floating],
    weights: NDArray1[K, np.floating] | None = None,
    max_iterations: int = 1000,
    tolerance: float = 1e-8,
    rng: np.random.Generator | None = None,
) -> NDArray2[N, XYZ, np.float32]:
    r"""
    Find atom coordinates that reproduce the given distances between pairs of atoms.

    The distances need to be known only for a subset of all atom pairs,
    for example for bonded atoms and atoms connected to the same atom.
    If the distances cannot be fulfilled at the same time, the coordinates that
    deviate the least from them are searched using the *SMACOF* algorithm
    :footcite:`Leeuw2009`.

    Parameters
    ----------
    indices : ndarray, shape=(k,2), dtype=int
        The pairs of atom indices the `distances` refer to.
        The largest index determines the number of atoms.
        Together the pairs must connect all atoms, i.e. each atom must be
        reachable from each other atom via a chain of pairs.
    distances : ndarray, shape=(k,), dtype=float
        The target distance for each pair.
    weights : ndarray, shape=(k,), dtype=float, optional
        The non-negative weight of each pair, i.e. the relative importance to
        reproduce its target distance.
        Pairs with a weight of zero are ignored.
        By default, all pairs have the same weight.
    max_iterations : int, optional
        The optimization stops after this number of iterations at the latest.
    tolerance : float, optional
        The optimization stops, as soon as an iteration decreases the *stress*
        by less than this fraction of the stress all atoms would have at the same
        position.
    rng : numpy.random.Generator, optional
        The random number generator used for the displacement of the initial
        coordinates.
        Provide a seeded generator to obtain reproducible results.
        By default a new unseeded generator is used.

    Returns
    -------
    coord : ndarray, shape=(n,3), dtype=np.float32
        The embedded coordinates, centered at the origin.

    See Also
    --------
    embed : Find coordinates for a molecule based on its elements and bonds.
    index_distance : Measure the distances between pairs of atoms.

    Notes
    -----
    The coordinates :math:`x` are optimized to minimize the *stress*

    .. math::

        \sigma(x) = \sum_{(i,j)} w_{ij} \left( \lVert x_i - x_j \rVert - d_{ij} \right)^2

    for the target distances :math:`d_{ij}` and weights :math:`w_{ij}`.
    To converge in fewer iterations, each iteration of *SMACOF* is extrapolated
    based on the movement of the previous one.
    The final coordinates may represent a local minimum of the stress, especially
    if the distances are known only for few pairs.
    Furthermore, distances are also fulfilled by the mirror image, so the chirality
    of the result is arbitrary.

    The initial coordinates are obtained by classical multidimensional scaling,
    where the distance of each atom pair missing in `indices` is approximated by
    the shortest path along the given pairs.
    As the optimization is not able to leave a plane all atoms lie in, the
    initial coordinates are displaced by a small random value.
    Hence, the result depends on `rng`.

    The run time of the setup scales cubically and the memory consumption
    quadratically with the number of atoms.

    References
    ----------

    .. footbibliography::

    Examples
    --------
    Restore the conformation of a residue from the distances between its atoms.

    >>> residue = atom_array[atom_array.res_id == 1]
    >>> indices = np.array(np.triu_indices(residue.array_length(), k=1)).T
    >>> distances = index_distance(residue, indices)
    >>> coord = embed_from_distances(indices, distances, rng=np.random.default_rng(0))
    >>> print(np.allclose(index_distance(coord, indices), distances, atol=1e-3))
    True
    """
    indices = np.asarray(indices)
    distances = np.asarray(distances, dtype=float)
    if indices.ndim != 2 or indices.shape[1] != 2:
        raise ValueError("Expected (k,2) array of index pairs")
    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError("Indices must be integers")
    if weights is None:
        weights = np.ones_like(distances)
    else:
        weights = np.asarray(weights, dtype=float)
    if distances.shape != (len(indices),) or weights.shape != distances.shape:
        raise ValueError("Each index pair requires one distance and one weight")
    if not np.all(weights >= 0) or np.any(np.isinf(weights)):
        raise ValueError("Weights must be finite and non-negative")

    # Pairs without weight do not take part in the embedding at all
    has_weight = weights > 0
    indices = indices[has_weight]
    distances = distances[has_weight]
    weights = weights[has_weight]
    if len(indices) == 0:
        raise ValueError("At least one pair with a positive weight is required")
    if not np.all(distances >= 0) or np.any(np.isinf(distances)):
        raise ValueError("Distances must be finite and non-negative")

    if np.any(indices < 0):
        raise IndexError("Indices must not be negative")
    atom_count = indices.max().item() + 1
    if np.any(indices[:, 0] == indices[:, 1]):
        raise ValueError("A distance must refer to two different atoms")
    if not np.all(find_connected(BondList(atom_count, indices), 0, as_mask=True)):
        # The position of unconnected atoms relative to each other is undefined
        raise ValueError("The index pairs do not connect all atoms")

    if rng is None:
        rng = np.random.default_rng()
    coord = _estimate_coord(atom_count, indices, distances, rng)
    coord = _smacof(coord, indices, distances, weights, max_iterations, tolerance)
    return coord.astype(np.float32)


def _ideal_distances(
    elements: NDArray1[N, np.str_], bonds: BondList[N]
) -> tuple[NDArray2[K, C2, np.integer], NDArray1[K, np.floating]]:
    """
    Get the distances between atoms that reflect typical bond lengths and bond angles.

    Parameters
    ----------
    elements : ndarray, shape=(n,), dtype=str
        The element of each atom.
    bonds : BondList
        The bonds between the atoms.

    Returns
    -------
    indices : ndarray, shape=(k,2), dtype=int
        The pairs of atom indices, that are either bonded or bonded to the same atom.
    distances : ndarray, shape=(k,), dtype=float
        The distance for each pair.
    """
    radii = map_unique(
        lambda element: _COVALENT_RADII.get(element.upper(), np.nan), elements
    )
    if np.isnan(radii).any():
        unknown_elements = np.unique(elements[np.isnan(radii)]).tolist()
        raise BadStructureError(f"Unknown covalent radius for {unknown_elements}")

    # Each row contains the partners of the respective atom, padded with -1
    partners, bond_types = bonds.get_all_bonds()
    is_partner = partners != -1
    partner_count = np.count_nonzero(is_partner, axis=1)
    orders = np.where(is_partner, _BOND_ORDERS[bond_types], 0)
    bond_lengths = (
        radii[:, np.newaxis]
        + radii[partners]
        - _BOND_ORDER_SHORTENING * np.log10(_BOND_ORDERS[bond_types])
    )

    # The bond angle at each atom depends on its hybridization
    has_multiple_bond = np.any(orders > 1, axis=1)
    is_linear = (partner_count == 2) & (orders.sum(axis=1) >= 4)
    is_planar = (partner_count <= 3) & has_multiple_bond
    # The lone pair of a nitrogen atom is delocalized into an adjacent multiple bond
    is_planar |= (
        (elements == "N")
        & (partner_count <= 3)
        & np.any(has_multiple_bond[partners] & is_partner, axis=1)
    )
    atom_angles = np.full(len(elements), _TETRAHEDRAL_ANGLE)
    atom_angles[is_planar] = np.deg2rad(120)
    atom_angles[is_linear] = np.deg2rad(180)

    # Each combination of two partners of an atom defines a bond angle
    first, second = np.triu_indices(partners.shape[1], k=1)
    centers, combinations = np.nonzero(is_partner[:, first] & is_partner[:, second])
    first = first[combinations]
    second = second[combinations]
    outer_1 = partners[centers, first]
    outer_2 = partners[centers, second]
    angles = atom_angles[centers]

    # The outer atoms are part of a ring with the central atom, if there is a path
    # between them that does not include the central atom:
    # In a ring with three, four or five members, it comprises one, two or three bonds
    adjacency = bonds.adjacency_matrix().astype(np.float32)
    two_bond_paths = adjacency @ adjacency
    three_bond_paths = two_bond_paths @ adjacency
    is_in_3_ring = adjacency[outer_1, outer_2] >= 1
    # One of the paths comprising two bonds includes the central atom...
    is_in_4_ring = two_bond_paths[outer_1, outer_2] >= 2
    # ...and so do the paths that return to the central atom after the first bond
    # or visit it before the last bond
    is_in_5_ring = (
        three_bond_paths[outer_1, outer_2]
        - two_bond_paths[centers, outer_1]
        - two_bond_paths[centers, outer_2]
    ) >= 1
    # Small rings are approximately regular polygons
    angles[is_in_5_ring] = np.deg2rad(108)
    angles[is_in_4_ring] = np.deg2rad(90)
    angles[is_in_3_ring] = np.deg2rad(60)
    # The angles at a planar atom sum up to 360 degrees,
    # so the other angles compensate for the smaller angle within the ring
    is_in_ring = is_in_5_ring | is_in_4_ring | is_in_3_ring
    ring_angle_sums = np.bincount(
        centers, np.where(is_in_ring, angles, 0), len(elements)
    )
    ring_angle_counts = np.bincount(centers, is_in_ring, len(elements))
    other_angles = (2 * np.pi - ring_angle_sums) / np.maximum(3 - ring_angle_counts, 1)
    is_compensating = ~is_in_ring & is_planar[centers] & (partner_count[centers] == 3)
    angles[is_compensating] = other_angles[centers][is_compensating]

    # The law of cosines gives the distance between the outer atoms of an angle
    length_1 = bond_lengths[centers, first]
    length_2 = bond_lengths[centers, second]
    angle_distances = np.sqrt(
        length_1**2 + length_2**2 - 2 * length_1 * length_2 * np.cos(angles)
    )

    # Each bond appears twice in the partner table, once for each of its atoms
    atom_indices, columns = np.nonzero(partners > np.arange(len(partners))[:, None])
    indices = np.concatenate(
        [
            np.stack([atom_indices, partners[atom_indices, columns]], axis=1),
            # In a three-membered ring the outer atoms are bonded anyway
            np.stack([outer_1, outer_2], axis=1)[~is_in_3_ring],
        ]
    )
    distances = np.concatenate(
        [bond_lengths[atom_indices, columns], angle_distances[~is_in_3_ring]]
    )
    return indices, distances


def _estimate_coord(
    atom_count: int,
    indices: NDArray2[K, C2, np.integer],
    distances: NDArray1[K, np.floating],
    rng: np.random.Generator,
) -> NDArray2[N, XYZ, np.floating]:
    """
    Estimate coordinates from distances via classical multidimensional scaling.

    As this method requires the distances between all atoms, missing distances are
    approximated by the shortest path along the given ones.

    Parameters
    ----------
    atom_count : int
        The number of atoms.
    indices : ndarray, shape=(k,2), dtype=int
        The pairs of atom indices the `distances` refer to.
    distances : ndarray, shape=(k,), dtype=float
        The target distance for each pair.
    rng : numpy.random.Generator
        The random number generator used for displacing the estimated coordinates.

    Returns
    -------
    coord : ndarray, shape=(n,3), dtype=float
        The estimated coordinates.
    """
    # Find the shortest paths with the Floyd-Warshall algorithm
    # Single precision suffices for an estimate and speeds up this bottleneck
    path_lengths = np.full((atom_count, atom_count), np.inf, dtype=np.float32)
    np.fill_diagonal(path_lengths, 0)
    np.minimum.at(path_lengths, (indices[:, 0], indices[:, 1]), distances)
    np.minimum.at(path_lengths, (indices[:, 1], indices[:, 0]), distances)
    lengths_via_atom = np.empty_like(path_lengths)
    for k in range(atom_count):
        np.add(path_lengths[:, k, np.newaxis], path_lengths[k], out=lengths_via_atom)
        np.minimum(path_lengths, lengths_via_atom, out=path_lengths)

    # The Gram matrix of centered coordinates is obtained from their distances
    # and its largest eigenvectors give the coordinates in turn
    squared = path_lengths.astype(float) ** 2
    mean_squared = squared.mean(axis=0)
    gram = -0.5 * (
        squared - mean_squared - mean_squared[:, np.newaxis] + mean_squared.mean()
    )
    eigenvalues, eigenvectors = np.linalg.eigh(gram)

    # The random displacement ensures that the coordinates span all dimensions,
    # even if the estimate is planar, as it is the case for e.g. a linear chain
    scale = _NOISE_SCALE * np.sqrt(np.mean(distances**2))
    coord = rng.normal(scale=scale, size=(atom_count, 3))
    # Less than three atoms have also less than three eigenvectors
    dim = min(atom_count, 3)
    coord[:, :dim] += eigenvectors[:, -dim:] * np.sqrt(
        np.maximum(eigenvalues[-dim:], 0)
    )
    return coord


def _smacof(
    coord: NDArray2[N, XYZ, np.floating],
    indices: NDArray2[K, C2, np.integer],
    distances: NDArray1[K, np.floating],
    weights: NDArray1[K, np.floating],
    max_iterations: int,
    tolerance: float,
) -> NDArray2[N, XYZ, np.floating]:
    """
    Minimize the weighted squared deviation from the target distances by means of
    the *SMACOF* algorithm.

    Parameters
    ----------
    coord : ndarray, shape=(n,3), dtype=float
        The initial coordinates.
    indices : ndarray, shape=(k,2), dtype=int
        The pairs of atom indices the `distances` refer to.
        The pairs must connect all atoms.
    distances : ndarray, shape=(k,), dtype=float
        The target distance for each pair.
    weights : ndarray, shape=(k,), dtype=float
        The positive weight of each pair.
    max_iterations : int
        The maximum number of iterations.
    tolerance : float
        The minimum decrease of the normalized stress to continue the iteration.

    Returns
    -------
    coord : ndarray, shape=(n,3), dtype=float
        The optimized coordinates, centered at the origin.
    """
    atom_count = len(coord)
    # List each pair from the perspective of both of its atoms and sort the list by
    # the atom, so the values belonging to the same atom are contiguous
    atoms = indices.T.ravel()
    order = np.argsort(atoms, kind="stable")
    atoms = atoms[order]
    partners = indices[:, ::-1].T.ravel()[order]
    distances = np.tile(distances, 2)[order]
    weights = np.tile(weights, 2)[order]
    # As all atoms are connected, every atom appears in the list
    atom_starts = np.searchsorted(atoms, np.arange(atom_count))

    laplacian = np.zeros((atom_count, atom_count))
    np.subtract.at(laplacian, (atoms, partners), weights)
    np.fill_diagonal(laplacian, -laplacian.sum(axis=0))
    # The Laplacian is singular, as distances are invariant to translation
    # Adding a constant to all elements makes it invertible and only changes the
    # translation of the solution, which is removed in the end anyway
    inverse = np.linalg.inv(laplacian + laplacian.trace() / atom_count**2)

    weighted_distances = weights * distances
    min_decrease = tolerance * np.sum(weights * distances**2)
    previous_stress = np.inf
    # The coordinates extrapolated from the movement in the last iteration
    extrapolated_coord = coord
    momentum_step = 1.0
    for _ in range(max_iterations):
        diff = extrapolated_coord[atoms] - extrapolated_coord[partners]
        current_distances = np.sqrt(vector_dot(diff, diff))
        stress = np.sum(weights * (current_distances - distances) ** 2)
        if stress > previous_stress:
            if momentum_step == 1:
                # Without momentum the stress increases only due to rounding errors,
                # i.e. it cannot be decreased any further
                break
            # The extrapolation went too far
            # -> Restart from the last transformed coordinates without momentum
            extrapolated_coord = coord
            momentum_step = 1.0
            continue
        is_converged = previous_stress - stress <= min_decrease
        previous_stress = stress

        # Guttman transform:
        # Minimize the squared deviation from difference vectors with the
        # current direction, but the target length
        scaling = np.divide(
            weighted_distances,
            current_distances,
            # The direction between coinciding atoms is undefined
            out=np.zeros_like(current_distances),
            where=current_distances != 0,
        )
        transformed_coord = inverse @ np.add.reduceat(
            scaling[:, np.newaxis] * diff, atom_starts
        )
        if is_converged:
            coord = transformed_coord
            break

        # Nesterov momentum:
        # Continue the movement of this iteration with increasing step size
        # to accelerate the convergence
        next_momentum_step = (1 + np.sqrt(1 + 4 * momentum_step**2)) / 2
        extrapolated_coord = transformed_coord + (
            (momentum_step - 1) / next_momentum_step * (transformed_coord - coord)
        )
        momentum_step = next_momentum_step
        coord = transformed_coord
    return coord - coord.mean(axis=0)
