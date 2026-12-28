"""
This module provides functions for hydrogen bonding calculation.
"""

__name__ = "biotite.structure"
__author__ = "Daniel Bauer, Patrick Kunzmann"
__all__ = ["hbond", "hbond_frequency"]

import warnings
from collections.abc import Sequence
from typing import Any, Literal, cast, overload
import numpy as np
from biotite.rust.structure import CellList
from biotite.structure.atoms import AtomArray, AtomArrayStack, stack
from biotite.structure.bonds import BondList
from biotite.structure.filter import filter_heavy
from biotite.structure.geometry import angle, distance
from biotite.structure.residues import get_all_residue_positions
from biotite.typing import C3, XYZ, K, M, N, NDArray1, NDArray2, NDArray3


@overload
def hbond(
    atoms: AtomArray[N],
    selection1: NDArray1[N, np.bool_] | None = None,
    selection2: NDArray1[N, np.bool_] | None = None,
    selection1_type: Literal["both", "acceptor", "donor"] = "both",
    cutoff_dist: float = 2.5,
    cutoff_angle: float = 120,
    donor_elements: Sequence[str] = ("O", "N", "S"),
    acceptor_elements: Sequence[str] = ("O", "N", "S"),
    periodic: bool = False,
) -> NDArray2[K, C3, np.integer]: ...
@overload
def hbond(
    atoms: AtomArrayStack[M, N],
    selection1: NDArray1[N, np.bool_] | None = None,
    selection2: NDArray1[N, np.bool_] | None = None,
    selection1_type: Literal["both", "acceptor", "donor"] = "both",
    cutoff_dist: float = 2.5,
    cutoff_angle: float = 120,
    donor_elements: Sequence[str] = ("O", "N", "S"),
    acceptor_elements: Sequence[str] = ("O", "N", "S"),
    periodic: bool = False,
) -> tuple[NDArray2[K, C3, np.integer], NDArray2[M, K, np.bool_]]: ...
def hbond(
    atoms: AtomArray[N] | AtomArrayStack[M, N],
    selection1: NDArray1[N, np.bool_] | None = None,
    selection2: NDArray1[N, np.bool_] | None = None,
    selection1_type: Literal["both", "acceptor", "donor"] = "both",
    cutoff_dist: float = 2.5,
    cutoff_angle: float = 120,
    donor_elements: Sequence[str] = ("O", "N", "S"),
    acceptor_elements: Sequence[str] = ("O", "N", "S"),
    periodic: bool = False,
) -> (
    NDArray2[K, C3, np.integer]
    | tuple[NDArray2[K, C3, np.integer], NDArray2[M, K, np.bool_]]
):
    r"""
    Find hydrogen bonds in a structure using the Baker-Hubbard
    algorithm. :footcite:`Baker1984`

    This function identifies hydrogen bonds based on the bond angle
    :math:`\theta` and the bond distance :math:`d_{H,A}`.
    The default criteria are :math:`\theta > 120^{\circ}`
    and :math:`d_{H,A} \le 2.5 \mathring{A}`.
    Consequently, the given structure must contain hydrogen atoms.
    Otherwise, no hydrogen bonds will be found.

    Parameters
    ----------
    atoms : AtomArray or AtomArrayStack
        The atoms to find hydrogen bonds in.
    selection1, selection2 : ndarray, optional
        Boolean mask for atoms to limit the hydrogen bond search to
        specific sections of the model. The shape must match the
        shape of the `atoms` argument. If None is given, the whole atoms
        stack is used instead.
    selection1_type : {'acceptor', 'donor', 'both'}, optional
        Determines the type of `selection1`.
        The type of `selection2` is chosen accordingly
        ('both' or the opposite).
    cutoff_dist : float, optional
        The maximal distance between the hydrogen and acceptor to be
        considered a hydrogen bond.
    cutoff_angle : float, optional
        The angle cutoff in degree between Donor-H..Acceptor to be
        considered a hydrogen bond.
    donor_elements, acceptor_elements : tuple of str
        Elements to be considered as possible donors or acceptors.
    periodic : bool, optional
        If true, hydrogen bonds can also be detected in periodic
        boundary conditions.
        The `box` attribute of `atoms` is required in this case.

    Returns
    -------
    triplets : ndarray, dtype=int, shape=(n,3)
        *n x 3* matrix containing the indices of every Donor-H..Acceptor
        interaction that is available in any of the models.
        *n* is the number of found interactions.
        The three matrix columns are *D_index*, *H_index*, *A_index*.
        If only one model (`AtomArray`) is given, `triplets` contains
        all of its hydrogen bonds.
    mask : ndarray, dtype=bool, shape=(m,n)
        *m x n* matrix that shows if an interaction with index *n* in
        `triplets` is present in the model *m* of the input `atoms`.
        Only returned if `atoms` is an :class:`AtomArrayStack`.

    See Also
    --------
    hbond_frequency : Compute the frequency of each bond over the models.

    Notes
    -----
    The result of this function may include false positives:
    Only the chemical elements and the bond geometry are checked.
    However, there are some cases where a hydrogen bond is still not
    reasonable.
    For example, a nitrogen atom with positive charge could be
    considered as acceptor atom by this method, although this does not
    make sense from a chemical perspective.

    References
    ----------

    .. footbibliography::

    Examples
    --------
    Calculate the total number of hydrogen bonds found in each model:

    >>> triplets, mask = hbond(atom_array_stack)
    >>> hbonds_per_model = np.count_nonzero(mask, axis=1)
    >>> print(hbonds_per_model)
    [14 14 14 12 11 12  9 13  9 14 13 13 14 11 11 12 11 14 14 13 14 13 15 17
     14 12 15 12 12 13 13 13 12 12 11 14 10 11]

    Get hydrogen bond donors of third model:

    >>> # Third model -> index 2
    >>> triplets = triplets[mask[2,:]]
    >>> # First column contains donors
    >>> print(atom_array_stack[2, triplets[:,0]])
        A       5  GLN N      N        -5.009   -0.575   -1.365
        A       6  TRP N      N        -2.154   -0.497   -1.588
        A       7  LEU N      N        -1.520   -1.904    0.893
        A       8  LYS N      N        -2.716   -4.413    0.176
        A       8  LYS NZ     N        -6.352   -4.311   -4.482
        A       9  ASP N      N        -0.694   -5.301   -1.644
        A      11  GLY N      N         2.142   -4.244    1.916
        A      10  GLY N      N         1.135   -6.232    0.250
        A      14  SER OG     O         4.689   -5.759   -2.390
        A      13  SER N      N         6.424   -5.220    3.257
        A      14  SER N      N         6.424   -5.506    0.464
        A      15  GLY N      N         8.320   -3.632   -0.318
        A      16  ARG N      N         8.043   -1.206   -1.866
        A       6  TRP NE1    N         3.420    0.332   -0.121
    """
    if filter_heavy(atoms).all():
        warnings.warn(
            "Input structure does not contain hydrogen atoms, "
            "hence no hydrogen bonds can be identified"
        )

    # Promote `AtomArray` to a single-model stack so the rest of the
    # function can treat `atoms_stack` uniformly
    atoms_stack: AtomArrayStack[Any, Any]
    if not isinstance(atoms, AtomArrayStack):
        atoms_stack = stack([atoms])
        single_model = True
    else:
        atoms_stack = atoms
        single_model = False

    if periodic:
        box = atoms_stack.box
    else:
        box = None

    # Mask for donor/acceptor elements
    donor_element_mask = np.isin(atoms_stack.element, donor_elements)
    if tuple(acceptor_elements) == tuple(donor_elements):
        acceptor_element_mask = donor_element_mask
    else:
        acceptor_element_mask = np.isin(atoms_stack.element, acceptor_elements)

    if selection1 is None:
        selection1 = cast(
            "NDArray1[N, np.bool_]",
            np.ones(atoms_stack.array_length(), dtype=bool),
        )
    if selection2 is None:
        selection2 = cast(
            "NDArray1[N, np.bool_]",
            np.ones(atoms_stack.array_length(), dtype=bool),
        )

    if selection1_type == "both":
        # The two selections are separated into three selections:
        # the original ones without the overlapping part
        # and one containing the overlap
        # This prevents redundant triplets and unnecessary computation
        overlap_selection = selection1 & selection2
        # Original selections without overlapping part
        exclusive_selection1 = selection1 & (~overlap_selection)
        exclusive_selection2 = selection2 & (~overlap_selection)

        # Put selections to list for cleaner iteration
        selections = [exclusive_selection1, exclusive_selection2, overlap_selection]
        selection_combinations = [
            # (0,0),   is not included, would be same selection
            #         as donor and acceptor simultaneously
            (0, 1),
            (0, 2),
            (1, 0),
            # (1,1),   # same reason above
            (1, 2),
            (2, 0),
            (2, 1),
            (2, 2),  # overlapping part, combination is necessary
        ]

        # Start with empty results, in case no combination contains any atoms
        all_comb_triplets = [np.zeros((0, 3), dtype=int)]
        all_comb_mask = [np.zeros((atoms_stack.stack_depth(), 0), dtype=bool)]
        for selection_index1, selection_index2 in selection_combinations:
            donor_mask = selections[selection_index1]
            acceptor_mask = selections[selection_index2]
            if (
                np.count_nonzero(donor_mask) != 0
                and np.count_nonzero(acceptor_mask) != 0
            ):
                # Calculate triplets and mask
                triplets, mask = _hbond(
                    atoms_stack,
                    donor_mask,
                    acceptor_mask,
                    donor_element_mask,
                    acceptor_element_mask,
                    cutoff_dist,
                    cutoff_angle,
                    box,
                )
                all_comb_triplets.append(triplets)
                all_comb_mask.append(mask)
        # Merge results from all combinations
        triplets = np.concatenate(all_comb_triplets, axis=0)
        mask = np.concatenate(all_comb_mask, axis=1)

    elif selection1_type == "donor":
        triplets, mask = _hbond(
            atoms_stack,
            selection1,
            selection2,
            donor_element_mask,
            acceptor_element_mask,
            cutoff_dist,
            cutoff_angle,
            box,
        )

    elif selection1_type == "acceptor":
        triplets, mask = _hbond(
            atoms_stack,
            selection2,
            selection1,
            donor_element_mask,
            acceptor_element_mask,
            cutoff_dist,
            cutoff_angle,
            box,
        )

    else:
        raise ValueError(f"Unknown selection type '{selection1_type}'")

    if single_model:
        # For an atom array (not stack),
        # hbond_mask contains only 'True' values,
        # since all interactions are in the one model
        # -> Simply return triplets without hbond_mask
        return triplets  # pyright: ignore[reportReturnType]
    else:
        return triplets, mask  # pyright: ignore[reportReturnType]


def _hbond(
    atoms: AtomArrayStack[M, N],
    donor_mask: NDArray1[N, np.bool_],
    acceptor_mask: NDArray1[N, np.bool_],
    donor_element_mask: NDArray1[N, np.bool_],
    acceptor_element_mask: NDArray1[N, np.bool_],
    cutoff_dist: float,
    cutoff_angle: float,
    box: NDArray3[M, XYZ, XYZ, np.floating] | None,
) -> tuple[NDArray2[K, C3, np.integer], NDArray2[M, K, np.bool_]]:
    # Filter donor/acceptor elements
    donor_mask = donor_mask & donor_element_mask
    acceptor_mask = acceptor_mask & acceptor_element_mask

    first_model_box = box[0] if box is not None else None
    if atoms.bonds is not None:
        donor_h_mask, associated_donor_indices = _get_bonded_h(
            atoms[0], donor_mask, atoms.bonds
        )
    else:
        warnings.warn(
            "Input structure has no associated 'BondList', "
            "Hydrogen atoms bonded to donors are detected by distance"
        )
        donor_h_mask, associated_donor_indices = _get_bonded_h_via_distance(
            atoms[0], donor_mask, first_model_box
        )
    donor_h_i = np.where(donor_h_mask)[0]
    acceptor_i = np.where(acceptor_mask)[0]
    if len(donor_h_i) == 0 or len(acceptor_i) == 0:
        # Return empty triplets and mask
        return (
            np.zeros((0, 3), dtype=int),  # pyright: ignore[reportReturnType]
            np.zeros((atoms.stack_depth(), 0), dtype=bool),
        )

    # Narrow the amount of possible acceptor to donor-H connections
    # down via the distance cutoff parameter using a cell list
    coord = atoms.coord
    periodic = box is not None
    # Slightly enlarge the search radius so float32 rounding in CellList
    # cannot miss boundary pairs that pass the distance check in `_is_hbond`,
    # while keeping `cell_size == search_radius` so only immediate neighbor
    # cells are visited
    search_radius = cutoff_dist * (1.0 + 1e-5) if cutoff_dist > 0 else cutoff_dist
    n_donor_h = len(donor_h_i)
    pair_keys = []
    for model_i in range(atoms.stack_depth()):
        donor_h_coord = coord[model_i, donor_h_i]
        acceptor_coord = coord[model_i, acceptor_i]
        box_for_model = box[model_i] if box is not None else None
        cell_list = CellList(
            donor_h_coord,
            cell_size=search_radius,
            periodic=periodic,
            box=box_for_model,
        )
        pairs = cell_list.get_atoms(
            acceptor_coord, search_radius, result_format=CellList.Result.PAIRS
        )
        if len(pairs) > 0:
            pair_keys.append(
                pairs[:, 0].astype(np.int64, copy=False) * n_donor_h + pairs[:, 1]
            )

    if len(pair_keys) == 0:
        return (
            np.zeros((0, 3), dtype=int),  # pyright: ignore[reportReturnType]
            np.zeros((atoms.stack_depth(), 0), dtype=bool),
        )

    # Deduplicate and sort lexicographically by (acceptor, donor_h)
    unique_keys = np.unique(
        pair_keys[0] if len(pair_keys) == 1 else np.concatenate(pair_keys)
    )
    acc_local, h_local = np.divmod(unique_keys, n_donor_h)
    # Narrow down
    acceptor_i = acceptor_i[acc_local]
    donor_h_i = donor_h_i[h_local]

    # Build D-H..A triplets
    donor_i = associated_donor_indices[donor_h_i]
    triplets = np.stack((donor_i, donor_h_i, acceptor_i), axis=1)
    # Remove entries where donor and acceptor are the same
    triplets = triplets[donor_i != acceptor_i]

    hbond_mask = _is_hbond(
        coord[:, triplets[:, 0]],  # donors
        coord[:, triplets[:, 1]],  # donor hydrogens
        coord[:, triplets[:, 2]],  # acceptors
        box,
        cutoff_dist=cutoff_dist,
        cutoff_angle=cutoff_angle,
    )

    # Reduce output to contain only triplets counted at least once
    is_counted = hbond_mask.any(axis=0)
    triplets = triplets[is_counted]
    hbond_mask = hbond_mask[:, is_counted]

    return triplets, hbond_mask


def _get_bonded_h(
    array: AtomArray[N],
    donor_mask: NDArray1[N, np.bool_],
    bonds: BondList[N],
) -> tuple[NDArray1[N, np.bool_], NDArray1[N, np.integer]]:
    """
    Helper function to find indices of associated hydrogens in atoms for
    all donors in atoms[donor_mask].
    A `BondList` is used for detecting bonded hydrogen atoms.
    """
    hydrogen_mask = ~filter_heavy(array)

    donor_hydrogen_mask = np.zeros(len(array), dtype=bool)
    associated_donor_indices = np.full(len(array), -1, dtype=int)

    bond_array = bonds.as_array()
    # Consider both directions of each bond
    donor_i = np.concatenate((bond_array[:, 0], bond_array[:, 1])).astype(int)
    hydrogen_i = np.concatenate((bond_array[:, 1], bond_array[:, 0])).astype(int)
    is_donor_h = donor_mask[donor_i] & hydrogen_mask[hydrogen_i]
    donor_i = donor_i[is_donor_h]
    hydrogen_i = hydrogen_i[is_donor_h]
    donor_hydrogen_mask[hydrogen_i] = True
    # If a hydrogen is bonded to multiple donors, the one with the highest index wins
    np.maximum.at(associated_donor_indices, hydrogen_i, donor_i)

    return (
        donor_hydrogen_mask,
        associated_donor_indices,
    )  # pyright: ignore[reportReturnType]


def _get_bonded_h_via_distance(
    array: AtomArray[N],
    donor_mask: NDArray1[N, np.bool_],
    box: NDArray2[XYZ, XYZ, np.floating] | None,
) -> tuple[NDArray1[N, np.bool_], NDArray1[N, np.integer]]:
    """
    Helper function to find indices of associated hydrogens in atoms for
    all donors in atoms[donor_mask].
    The criterion is that the hydrogen must be in the same residue and
    the distance must be smaller than the cutoff.
    """
    CUTOFF = 1.5

    coord = array.coord
    residue_positions = get_all_residue_positions(array)
    hydrogen_mask = ~filter_heavy(array)

    donor_hydrogen_mask = np.zeros(len(array), dtype=bool)
    associated_donor_indices = np.full(len(array), -1, dtype=int)

    donor_indices = np.where(donor_mask)[0]
    hydrogen_indices = np.where(hydrogen_mask)[0]
    if len(donor_indices) == 0 or len(hydrogen_indices) == 0:
        return (
            donor_hydrogen_mask,
            associated_donor_indices,
        )  # pyright: ignore[reportReturnType]

    # The residue positions are already sorted in atom order, so the candidates
    # for each donor can be found via binary search instead of scanning all atoms
    hydrogen_residues = residue_positions[hydrogen_indices]
    donor_residues = residue_positions[donor_indices]
    candidate_start = np.searchsorted(hydrogen_residues, donor_residues, side="left")
    candidate_stop = np.searchsorted(hydrogen_residues, donor_residues, side="right")

    # Flatten the ragged donor-to-candidate mapping into plain index arrays,
    # so that all distances can be computed in a single vectorized call
    candidate_count = candidate_stop - candidate_start
    total_count = candidate_count.sum()
    if total_count == 0:
        return (
            donor_hydrogen_mask,
            associated_donor_indices,
        )  # pyright: ignore[reportReturnType]
    donor_of_pair = np.repeat(np.arange(len(donor_indices)), candidate_count)
    offsets = np.cumulative_sum(candidate_count, include_initial=True)[:-1]
    index_in_candidates = np.arange(total_count) - offsets[donor_of_pair]
    pair_hydrogen_i = hydrogen_indices[
        candidate_start[donor_of_pair] + index_in_candidates
    ]
    pair_donor_i = donor_indices[donor_of_pair]

    is_bonded = distance(coord[pair_donor_i], coord[pair_hydrogen_i], box=box) <= CUTOFF
    donor_hydrogen_mask[pair_hydrogen_i[is_bonded]] = True
    associated_donor_indices[pair_hydrogen_i[is_bonded]] = pair_donor_i[is_bonded]

    return (
        donor_hydrogen_mask,
        associated_donor_indices,
    )  # pyright: ignore[reportReturnType]


def _is_hbond(
    donor: NDArray3[M, N, XYZ, np.floating],
    donor_h: NDArray3[M, N, XYZ, np.floating],
    acceptor: NDArray3[M, N, XYZ, np.floating],
    box: (NDArray2[XYZ, XYZ, np.floating] | NDArray3[M, XYZ, XYZ, np.floating] | None),
    cutoff_dist: float,
    cutoff_angle: float,
) -> NDArray2[M, N, np.bool_]:
    """
    Filter triplets that meet distance and angle condition.
    """
    cutoff_angle_rad = np.deg2rad(cutoff_angle)
    theta = angle(donor, donor_h, acceptor, box=box)
    dist = distance(donor_h, acceptor, box=box)
    return (theta > cutoff_angle_rad) & (dist <= cutoff_dist)


def hbond_frequency(mask: NDArray2[M, K, np.bool_]) -> NDArray1[K, np.floating]:
    """
    Get the relative frequency of each hydrogen bond in a multi-model
    structure.

    The frequency is the amount of models where the respective bond
    exists, divided by the total amount of models.

    Parameters
    ----------
    mask : ndarray, dtype=bool, shape=(m,n)
        Input mask obtained from `hbond` function.

    Returns
    -------
    ndarray, dtype=Float
        For each individual interaction *n* of the mask, returns the
        percentage of models *m*, in which this hydrogen bond is
        present.

    See Also
    --------
    hbond : Returns the mask that can be input into this function.

    Examples
    --------

    >>> triplets, mask = hbond(atom_array_stack)
    >>> freq = hbond_frequency(mask)
    >>> print(freq)
    [0.263 0.289 0.105 0.105 0.237 0.026 0.053 0.395 1.000 1.000 1.000 0.026
     0.421 0.026 0.026 0.316 0.816 0.026 0.921 0.026 0.342 0.026 0.105 0.026
     0.132 0.053 0.026 0.158 0.026 0.868 0.211 0.026 0.921 0.316 0.079 0.237
     0.105 0.421 0.079 0.026 1.000 0.053 0.132 0.026 0.184]
    """
    return mask.sum(axis=0) / len(mask)
