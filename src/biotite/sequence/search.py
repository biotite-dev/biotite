__name__ = "biotite.sequence"
__author__ = "Patrick Kunzmann"
__all__ = ["find_subsequence", "find_symbol", "find_symbol_first", "find_symbol_last"]

import numpy as np
from biotite.sequence.sequence import Sequence
from biotite.typing import K, NDArray1, S


def find_subsequence(
    sequence: Sequence[S], query: Sequence[S]
) -> NDArray1[K, np.integer]:
    """
    Find a subsequence in a sequence.

    Parameters
    ----------
    sequence : Sequence
        The sequence to find the subsequence in.
    query : Sequence
        The potential subsequence. Its alphabet must extend the
        `sequence` alphabet or vice versa.

    Returns
    -------
    match_indices : ndarray
        The starting indices in `sequence`, where `query` has been
        found. The array is empty if no match has been found.

    Raises
    ------
    ValueError
        If neither the `query` alphabet extends the `sequence` alphabet
        nor vice versa.

    Examples
    --------

    >>> main_seq = NucleotideSequence("ACTGAATGA")
    >>> sub_seq = NucleotideSequence("TGA")
    >>> print(find_subsequence(main_seq, sub_seq))
    [2 6]
    """
    seq_alph = sequence.get_alphabet()
    query_alph = query.get_alphabet()
    if not (seq_alph.extends(query_alph) or query_alph.extends(seq_alph)):
        raise ValueError("The sequence alphabets are not compatible")
    n_frames = max(len(sequence) - len(query) + 1, 0)
    is_match = np.ones(n_frames, dtype=bool)
    # Compare each query position with all sequence frames at once
    for i, symbol_code in enumerate(query.code):
        is_match &= sequence.code[i : i + n_frames] == symbol_code
    # Conversion via list retains the dtype of the original implementation
    return np.array(np.nonzero(is_match)[0].tolist())


def find_symbol(sequence: Sequence[S], symbol: S) -> NDArray1[K, np.integer]:
    """
    Find a symbol in a sequence.

    Parameters
    ----------
    sequence : Sequence
        The sequence to find the symbol in.
    symbol : object
        The symbol to be found in `sequence`.

    Returns
    -------
    match_indices : ndarray
        The indices in `sequence`, where `symbol` has been found.
    """
    code = sequence.get_alphabet().encode(symbol)
    return np.where(sequence.code == code)[0]


def find_symbol_first(sequence: Sequence[S], symbol: S) -> int:
    """
    Find the first occurrence of a symbol in a sequence.

    Parameters
    ----------
    sequence : Sequence
        The sequence to find the symbol in.
    symbol : object
        The symbol to be found in `sequence`.

    Returns
    -------
    first_index : int
        The first index of `symbol` in `sequence`. If `symbol` is not in
        `sequence`, -1 is returned.
    """
    match_i = find_symbol(sequence, symbol)
    if len(match_i) == 0:
        return -1
    return int(np.min(match_i))


def find_symbol_last(sequence: Sequence[S], symbol: S) -> int:
    """
    Find the last occurrence of a symbol in a sequence.

    Parameters
    ----------
    sequence : Sequence
        The sequence to find the symbol in.
    symbol : object
        The symbol to be found in `sequence`.

    Returns
    -------
    last_index : int
        The last index of `symbol` in `sequence`. If `symbol` is not in
        `sequence`, -1 is returned.
    """
    match_i = find_symbol(sequence, symbol)
    if len(match_i) == 0:
        return -1
    return int(np.max(match_i))
