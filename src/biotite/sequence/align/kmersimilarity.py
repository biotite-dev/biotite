from __future__ import annotations

__name__ = "biotite.sequence.align"
__author__ = "Patrick Kunzmann"
__all__ = ["SimilarityRule", "ScoreThresholdRule", "HammingRule"]

import abc
import functools
import itertools
from typing import Any, Generic
import numpy as np
from biotite.rust.sequence.align import similar_kmers as rust_similar_kmers
from biotite.sequence.align.kmeralphabet import KmerAlphabet
from biotite.sequence.align.matrix import SubstitutionMatrix
from biotite.sequence.alphabet import AlphabetError
from biotite.typing import N, NDArray1, S


class SimilarityRule(metaclass=abc.ABCMeta):
    """
    This is the abstract base class for all similarity rules.
    A :class:`SimilarityRule` calculates all *similar* *k-mers* for
    a given *k-mer*, while the definition of similarity depends
    on the derived class.
    """

    @abc.abstractmethod
    def similar_kmers(
        self, kmer_alphabet: KmerAlphabet[Any], kmer: int
    ) -> NDArray1[N, np.int64]:
        """
        similar_kmers(kmer_alphabet, kmer)

        Calculate all similar *k-mers* for a given *k-mer*.

        Parameters
        ----------
        kmer_alphabet : KmerAlphabet
            The reference *k-mer* alphabet to select the *k-mers* from.
        kmer : int
            The symbol code for the *k-mer* to find similar *k-mers* for.

        Returns
        -------
        similar_kmers : ndarray, dtype=np.int64
            The symbol codes for all similar *k-mers*.

        Notes
        -----
        The implementations in derived classes must ensure that the
        returned array

            1. contains no duplicates and
            2. includes the input `kmer` itself.
        """
        raise NotImplementedError


class ScoreThresholdRule(SimilarityRule, Generic[S]):
    """
    __init__(matrix, threshold)

    This similarity rule calculates all *k-mers* that have a greater or
    equal similarity score with a given *k-mer* than a defined threshold
    score.

    The similarity score :math:`S` of two *k-mers* :math:`a` and
    :math:`b` is defined as the sum of the pairwise similarity scores
    from a substitution matrix :math:`M`:

    .. math::

        S(a,b) = \\sum_{i=1}^k M(a_i, b_i)

    Therefore, this similarity rule allows substitutions with similar
    symbols within a *k-mer*.

    This class is especially useful for finding similar *k-mers* in
    protein sequences.

    Parameters
    ----------
    matrix : SubstitutionMatrix
        The similarity scores are taken from this matrix.
        The matrix must be symmetric.
    threshold : int
        The threshold score.
        A *k-mer* :math:`b` is regarded as similar to a *k-mer*
        :math:`a`, if the similarity score between :math:`a` and
        :math:`b` is greater than or equal to the threshold.

    Notes
    -----
    For efficient generation of similar *k-mers* an implementation of
    the *branch-and-bound* algorithm :footcite:`Hauser2013` is used.

    References
    ----------

    .. footbibliography::

    Examples
    --------

    >>> kmer_alphabet = KmerAlphabet(ProteinSequence.alphabet_ambiguous, k=3)
    >>> matrix = SubstitutionMatrix.std_protein_matrix()
    >>> rule = ScoreThresholdRule(matrix, threshold=15)
    >>> similars = rule.similar_kmers(kmer_alphabet, kmer_alphabet.encode("AIW"))
    >>> print(["".join(s) for s in kmer_alphabet.decode_multiple(similars)])
    ['AFW', 'AIW', 'ALW', 'AMW', 'AVW', 'AJW', 'CIW', 'GIW', 'SIW', 'SVW', 'SJW', 'TIW', 'VIW', 'XIW']
    """

    def __init__(self, matrix: SubstitutionMatrix[S, S], threshold: int) -> None:
        if not matrix.is_symmetric():
            raise ValueError("A symmetric substitution matrix is required")
        self._matrix = matrix
        self._threshold = int(threshold)
        # The contiguous score matrix and the per-symbol maximum scores only
        # depend on the matrix, so they are computed once here instead of on
        # every `similar_kmers()` call
        self._score_matrix = np.ascontiguousarray(matrix.score_matrix(), dtype=np.int32)
        self._max_scores = np.max(self._score_matrix, axis=-1).astype(
            np.int32, copy=False
        )

    def similar_kmers(
        self, kmer_alphabet: KmerAlphabet[S], kmer: int
    ) -> NDArray1[N, np.int64]:
        """
        Calculate all similar *k-mers* for a given *k-mer*.

        Parameters
        ----------
        kmer_alphabet : KmerAlphabet
            The reference *k-mer* alphabet to select the *k-mers* from.
        kmer : int
            The symbol code for the *k-mer* to find similar *k-mers* for.

        Returns
        -------
        similar_kmers : ndarray, dtype=np.int64
            The symbol codes for all similar *k-mers*.
        """
        if not self._matrix.get_alphabet1().extends(kmer_alphabet.base_alphabet):
            raise ValueError(
                "Substitution matrix is incompatible with k-mer base alphabet"
            )

        if not 0 <= kmer < len(kmer_alphabet):
            raise AlphabetError("Given k-mer symbol code is invalid for this alphabet")
        return rust_similar_kmers(
            self._score_matrix,
            self._max_scores,
            int(kmer),
            kmer_alphabet.k,
            len(kmer_alphabet.base_alphabet),
            self._threshold,
        )


class HammingRule(SimilarityRule):
    """
    __init__(max_mismatches)

    This similarity rule calculates all *k-mers* that differ from a
    given *k-mer* in at most a defined number of positions, i.e. all
    *k-mers* within a maximum *Hamming distance*.

    In contrast to :class:`ScoreThresholdRule`, each symbol may be
    substituted by any other symbol of the base alphabet.

    Parameters
    ----------
    max_mismatches : int
        The maximum number of positions, where a similar *k-mer* may
        differ from the given *k-mer*.

    Notes
    -----
    The number of similar *k-mers* is

    .. math::

        \\sum_{d=0}^{m} \\binom{k}{d} (n-1)^d,

    where :math:`m` is `max_mismatches` and :math:`n` is the number of
    symbols in the base alphabet.

    Examples
    --------

    >>> kmer_alphabet = KmerAlphabet(NucleotideSequence.alphabet_unambiguous, k=3)
    >>> rule = HammingRule(max_mismatches=1)
    >>> similars = rule.similar_kmers(kmer_alphabet, kmer_alphabet.encode("ACG"))
    >>> print(["".join(s) for s in kmer_alphabet.decode_multiple(similars)])
    ['AAG', 'ACA', 'ACC', 'ACG', 'ACT', 'AGG', 'ATG', 'CCG', 'GCG', 'TCG']
    """

    def __init__(self, max_mismatches: int) -> None:
        if max_mismatches < 0:
            raise ValueError("The number of mismatches must not be negative")
        self._max_mismatches = max_mismatches

    def similar_kmers(
        self, kmer_alphabet: KmerAlphabet[Any], kmer: int
    ) -> NDArray1[N, np.int64]:
        """
        Calculate all similar *k-mers* for a given *k-mer*.

        Parameters
        ----------
        kmer_alphabet : KmerAlphabet
            The reference *k-mer* alphabet to select the *k-mers* from.
        kmer : int
            The symbol code for the *k-mer* to find similar *k-mers* for.

        Returns
        -------
        similar_kmers : ndarray, dtype=np.int64
            The symbol codes for all similar *k-mers* in ascending order.
        """
        if not 0 <= kmer < len(kmer_alphabet):
            raise AlphabetError("Given k-mer symbol code is invalid for this alphabet")
        k = kmer_alphabet.k
        n_symbols = len(kmer_alphabet.base_alphabet)
        split_kmer = kmer_alphabet.split(kmer).astype(np.int64)[:, np.newaxis]
        # The amount the k-mer code changes, if the symbol at a position (row)
        # is substituted by each of the other symbols (column)
        substitutes = (split_kmer + np.arange(1, n_symbols)) % n_symbols
        radix = n_symbols ** np.arange(k - 1, -1, -1, dtype=np.int64)
        code_changes = (substitutes - split_kmer) * radix[:, np.newaxis]

        similar_kmers = [np.array([kmer], dtype=np.int64)]
        for n_mismatches in range(1, min(self._max_mismatches, k) + 1):
            for positions in itertools.combinations(range(k), n_mismatches):
                # All combinations of substitutions at the chosen positions
                combined_changes = functools.reduce(
                    np.add.outer, code_changes[list(positions)]
                )
                similar_kmers.append(kmer + combined_changes.ravel())
        return np.sort(np.concatenate(similar_kmers))
