"""
Common functions used by a number of subpackages.
"""

__name__ = "biotite.structure.io"
__author__ = "Patrick Kunzmann"
__all__ = [
    "number_of_integer_digits",
    "convert_unicode_to_uint32",
    "convert_uint32_to_unicode",
    "merge_special_symmetry",
]

from typing import Any
import numpy as np
from biotite.structure.atoms import AtomArray, AtomArrayStack
from biotite.structure.bonds import BondList
from biotite.structure.celllist import CellList
from biotite.structure.geometry import index_distance
from biotite.typing import N, NDArray1, NDArray2

# Maximum separation (in Angstrom) of equivalent atoms at a special position.
SPECIAL_SYMMETRY_DISTANCE = 0.2
# A cell size close to the above distance would require too many cells,
# as the few atoms at special positions are spread over the entire structure
_CELL_SIZE = 5.0


def number_of_integer_digits(values: NDArray1[Any, np.number]) -> int:
    """
    Get the maximum number of characters needed to represent the
    pre-decimal positions of the given numeric values.

    Parameters
    ----------
    values : ndarray, dtype=number
        The values to be checked.

    Returns
    -------
    n_digits : int
        The maximum number of characters needed to represent the
        pre-decimal positions of the given numeric values.
    """
    if len(values) == 0:
        return 0
    values = values.astype(int, copy=False)
    n_digits = 0
    n_digits = max(n_digits, len(str(np.min(values))))
    n_digits = max(n_digits, len(str(np.max(values))))
    return n_digits


def convert_unicode_to_uint32(
    array: NDArray1[N, np.str_],
) -> NDArray2[N, Any, np.uint32]:
    """
    Convert a unicode string array into a 2D uint32 array.

    The second dimension corresponds to the character position within a
    string.

    Parameters
    ----------
    array : ndarray, dtype=unicode
        The unicode string array to be converted.

    Returns
    -------
    array : ndarray, dtype=uint32
        The converted unicode string array.
        Each element along the second dimension corresponds to a UTF-32 symbol.
    """
    dtype = array.dtype
    if not np.issubdtype(dtype, np.str_):
        raise TypeError("Expected unicode string array")
    length = array.shape[0]
    n_char = dtype.itemsize // 4
    array = array.astype(dtype.newbyteorder("="), copy=False)
    return np.frombuffer(array, dtype=np.uint32).reshape(length, n_char)  # pyright: ignore[reportReturnType]


def convert_uint32_to_unicode(
    array: NDArray2[N, Any, np.uint32],
) -> NDArray1[N, np.str_]:
    """
    Convert a 2D uint32 array into a unicode string array.

    This is the inverse of :func:`convert_unicode_to_uint32`.

    Parameters
    ----------
    array : ndarray, dtype=uint32, shape=(n, m)
        The uint32 array to be converted.
        Each element along the second dimension corresponds to a UTF-32 symbol.

    Returns
    -------
    array : ndarray, dtype=unicode
        The converted unicode string array.
    """
    if array.ndim != 2:
        raise ValueError("Expected 2D array")
    length, n_char = array.shape
    return np.frombuffer(
        array.astype(np.uint32, copy=False).tobytes(), dtype=f"U{n_char}"
    )


def merge_special_symmetry(
    atoms: AtomArray[N] | AtomArrayStack[Any, N],
    special_mask: NDArray1[N, np.bool_],
    periodic: bool = False,
) -> AtomArray[Any] | AtomArrayStack[Any, Any]:
    """
    Merge overlapping symmetry copies of atoms at special symmetry positions.

    Parameters
    ----------
    atoms : AtomArray or AtomArrayStack
        The structure containing symmetry copies.
        Must have a ``sym_id`` annotation identifying each copy.
        Alternate locations must already be filtered to one conformer.
    special_mask : ndarray, shape=(n,), dtype=bool
        The mask selects the atoms of all residues at a special position.
        Only these atoms are checked for overlaps.
    periodic : bool, optional
        If set to true, atoms also overlap with periodic images of other atoms.
        This requires the `box` of `atoms` to be set.

    Returns
    -------
    merged : AtomArray or AtomArrayStack
        The structure, where each group of overlapping atoms is reduced to the atom
        with the lowest ``sym_id``.
        The input structure is not modified.

    Notes
    -----
    Atoms overlap, if they belong to different symmetry copies,
    have the same element, and are separated by less than 0.2 Å.
    For an :class:`AtomArrayStack`, they must overlap in every model.

    The retained atom obtains the summed occupancy of the atoms merged into it
    (capped at 1) and their bonds.
    """
    indices = np.flatnonzero(special_mask)
    if len(indices) == 0:
        return atoms
    # Only search in the usually few atoms at special positions
    first_model = atoms[0] if isinstance(atoms, AtomArrayStack) else atoms
    coord = first_model.coord[indices]
    cell_list = CellList(coord, _CELL_SIZE, periodic=periodic, box=first_model.box)
    pairs = cell_list.get_atoms(
        coord, SPECIAL_SYMMETRY_DISTANCE, result_format=CellList.Result.PAIRS
    )
    removed, retained = indices[pairs].T
    is_overlap = (atoms.sym_id[retained] < atoms.sym_id[removed]) & (
        atoms.element[retained] == atoms.element[removed]
    )
    if isinstance(atoms, AtomArrayStack):
        distances = index_distance(
            atoms, np.stack([removed, retained], axis=-1), periodic=periodic
        )
        is_overlap &= (distances < SPECIAL_SYMMETRY_DISTANCE).all(axis=0)
    if not is_overlap.any():
        return atoms

    # Map each atom to the atom it is merged into
    replacements = np.arange(atoms.array_length())
    np.minimum.at(replacements, removed[is_overlap], retained[is_overlap])
    # An atom may be merged into an atom that is removed itself
    while (replacements != replacements[replacements]).any():
        replacements = replacements[replacements]
    is_retained = replacements == np.arange(atoms.array_length())

    merged = atoms[..., is_retained]
    if "occupancy" in atoms.get_annotation_categories():
        occupancy = np.zeros(atoms.array_length(), dtype=atoms.occupancy.dtype)
        np.add.at(occupancy, replacements, atoms.occupancy)
        merged.occupancy = np.minimum(occupancy[is_retained], 1)
    if atoms.bonds is not None:
        bonds = atoms.bonds.as_array()
        bonds[:, :2] = replacements[bonds[:, :2]]
        # Omit bonds between atoms that are merged into the same atom
        bonds = bonds[bonds[:, 0] != bonds[:, 1]]
        merged.bonds = BondList(atoms.array_length(), bonds)[is_retained]
    return merged
