from __future__ import annotations

__name__ = "biotite.sequence.align"
__author__ = "Patrick Kunzmann"
__all__ = ["SimilarityRule", "ScoreThresholdRule"]

import abc
from typing import Any, Generic
import numpy as np
from biotite.rust.sequence.align import similar_kmers as rust_similar_kmers
from biotite.sequence.align.kmeralphabet import KmerAlphabet
from biotite.sequence.align.matrix import SubstitutionMatrix
from biotite.sequence.alphabet import AlphabetError
from biotite.typing import N, NDArray1, NDArray2, S

# Substitutions of symbol pairs are only tabulated up to this number of
# pairs of pairs, as the memory of the table grows with it (12 bytes each)
_MAX_PAIR_SUBSTITUTIONS = 1_000_000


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
    __init__(matrix, threshold, max_kmers=None)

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
        The matrix must be symmetric, unless its two alphabets are
        different (see *Notes*).
    threshold : int
        The threshold score.
        A *k-mer* :math:`b` is regarded as similar to a *k-mer*
        :math:`a`, if the similarity score between :math:`a` and
        :math:`b` is greater than or equal to the threshold.
    max_kmers : int, optional
        If more than this number of *k-mers* reach the threshold, only
        the `max_kmers` *k-mers* with the highest similarity score are
        returned.
        Among *k-mers* with equal score, the ones with the lower *k-mer*
        code are preferred.
        If the input *k-mer* itself reaches the threshold, it is always
        returned: if necessary, it replaces the lowest-scoring *k-mer*
        that would be returned otherwise.
        By default, the number of *k-mers* is not limited.

    Notes
    -----
    For efficient generation of similar *k-mers* an implementation of
    the *branch-and-bound* algorithm :footcite:`Hauser2013` is used.

    If the two alphabets of `matrix` are different, the input *k-mer*
    and the similar *k-mers* come from different alphabets:
    The `kmer` given to :meth:`similar_kmers()` is a code of the
    :class:`KmerAlphabet` built from the first alphabet of the matrix
    with the *k* and spacing of the given `kmer_alphabet`.
    The returned *k-mers* are codes of the given `kmer_alphabet`,
    whose base alphabet must be extended by the second alphabet of the
    matrix.
    For example, this allows finding the *k-mers* of a reduced alphabet
    that are similar to a *k-mer* of the full amino acid alphabet.
    As the input *k-mer* is not part of `kmer_alphabet` in this case,
    it is not included in the returned *k-mers*.
    Hence, such a rule is not applicable to :meth:`KmerTable.match()`
    and :meth:`KmerTable.match_table()`.
    Instead the returned *k-mers* can be looked up manually, e.g. via
    :meth:`KmerTable.match_kmer_selection()`.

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
    ['AIW', 'AVW', 'AJW', 'ALW', 'AMW', 'AFW', 'SIW', 'SVW', 'SJW', 'CIW', 'GIW', 'TIW', 'VIW', 'XIW']
    """

    def __init__(
        self,
        matrix: SubstitutionMatrix[Any, S],
        threshold: int,
        max_kmers: int | None = None,
    ) -> None:
        self._is_rectangular = matrix.get_alphabet1() != matrix.get_alphabet2()
        if not self._is_rectangular and not matrix.is_symmetric():
            raise ValueError("A symmetric substitution matrix is required")
        if max_kmers is not None and max_kmers < 1:
            raise ValueError("The maximum number of k-mers must be at least 1")
        self._matrix = matrix
        self._threshold = int(threshold)
        self._max_kmers = max_kmers
        # The contiguous score matrix only depends on the matrix, so it is
        # computed once here instead of on every `similar_kmers()` call
        self._score_matrix = np.ascontiguousarray(matrix.score_matrix(), dtype=np.int32)
        # The sorted substitutions, for each length of a base alphabet of
        # similar k-mers: the matrix may contain further symbols, which are not
        # part of the similar k-mers
        self._substitution_tables: dict[int, list[tuple[Any, Any]]] = {}
        # The k-mer alphabet of the given k-mer for each k-mer alphabet of
        # similar k-mers; only used for matrices with two different alphabets
        self._query_alphabets: dict[KmerAlphabet[S], KmerAlphabet[Any]] = {}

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
            Their order is not defined.
        """
        query_alphabet = self._query_alphabet(kmer_alphabet)
        if not 0 <= kmer < len(query_alphabet):
            raise AlphabetError("Given k-mer symbol code is invalid for this alphabet")
        similar_kmers, scores = rust_similar_kmers(
            self._substitutions(len(kmer_alphabet.base_alphabet)),
            int(kmer),
            kmer_alphabet.k,
            self._threshold,
            len(query_alphabet.base_alphabet),
            # The scores are only required to choose the best k-mers
            with_scores=self._max_kmers is not None,
        )
        if self._max_kmers is None or len(similar_kmers) <= self._max_kmers:
            return similar_kmers
        best_kmers = _highest_scoring(similar_kmers, scores, self._max_kmers)
        # For a matrix with two different alphabets
        # the given k-mer is not one of the similar k-mers
        if (
            not self._is_rectangular
            and (similar_kmers == kmer).any()
            and not (best_kmers == kmer).any()
        ):
            best_kmers[-1] = kmer
        return best_kmers

    def _query_alphabet(self, kmer_alphabet: KmerAlphabet[S]) -> KmerAlphabet[Any]:
        """
        Get the *k-mer* alphabet of the *k-mer* given to
        :meth:`similar_kmers()`.
        """
        if not self._matrix.get_alphabet2().extends(kmer_alphabet.base_alphabet):
            raise ValueError(
                "Substitution matrix is incompatible with k-mer base alphabet"
            )
        if not self._is_rectangular:
            return kmer_alphabet
        query_alphabet = self._query_alphabets.get(kmer_alphabet)
        if query_alphabet is None:
            query_alphabet = KmerAlphabet(
                self._matrix.get_alphabet1(), kmer_alphabet.k, kmer_alphabet.spacing
            )
            self._query_alphabets[kmer_alphabet] = query_alphabet
        return query_alphabet

    def _substitutions(
        self, n_symbols: int
    ) -> list[tuple[NDArray2[Any, Any, np.int64], NDArray2[Any, Any, np.int32]]]:
        """
        Get the substitutions of chunks of one and, if their number is not
        too large, of two consecutive symbols:
        for each chunk of the first alphabet of the matrix, the chunks of the
        first `n_symbols` symbols of its second alphabet in the order of
        descending score, and these scores.
        """
        tables = self._substitution_tables.get(n_symbols)
        if tables is None:
            scores = self._score_matrix[:, :n_symbols]
            tables = [_sort_substitutions(scores)]
            if scores.size**2 <= _MAX_PAIR_SUBSTITUTIONS:
                pair_scores = scores[:, None, :, None] + scores[None, :, None, :]
                tables.append(
                    _sort_substitutions(
                        pair_scores.reshape(scores.shape[0] ** 2, n_symbols**2)
                    )
                )
            self._substitution_tables[n_symbols] = tables
        return tables


def _sort_substitutions(
    scores: NDArray2[Any, Any, np.int32],
) -> tuple[NDArray2[Any, Any, np.int64], NDArray2[Any, Any, np.int32]]:
    """
    Get the column indices of each row in the order of descending score and
    these scores.
    """
    order = np.argsort(-scores, axis=-1, kind="stable")
    return (
        np.ascontiguousarray(order, dtype=np.int64),
        np.ascontiguousarray(np.take_along_axis(scores, order, axis=-1)),
    )


def _highest_scoring(
    kmers: NDArray1[N, np.int64], scores: NDArray1[N, np.int32], max_kmers: int
) -> NDArray1[Any, np.int64]:
    """
    Get the `max_kmers` *k-mers* with the highest scores in the order of
    descending score, where a lower *k-mer* code decides between equal scores.
    """
    # Only k-mers with at least the score of the last returned k-mer need
    # to be sorted, which are far fewer than all k-mers
    lowest_score = np.partition(scores, len(scores) - max_kmers)[
        len(scores) - max_kmers
    ]
    candidates = np.flatnonzero(scores >= lowest_score)
    order = np.lexsort((kmers[candidates], -scores[candidates]))[:max_kmers]
    return kmers[candidates[order]]
