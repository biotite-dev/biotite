"""
Reduced amino acid alphabets, which merge similar amino acids into groups.
"""

from __future__ import annotations

__name__ = "biotite.sequence"
__author__ = "Patrick Kunzmann"
__all__ = ["ReducedAlphabet"]

import functools
import itertools
from collections.abc import Callable
from enum import StrEnum
from typing import Any, Literal
import numpy as np
from biotite.sequence.align.matrix import SubstitutionMatrix
from biotite.sequence.alphabet import AlphabetError, LetterAlphabet
from biotite.sequence.seqtypes import GeneralSequence, ProteinSequence
from biotite.typing import N, NDArray1, NDArray2

# The range of the scale parameter that is scanned for the scale implied by
# a substitution matrix, relative to the reciprocal of its maximum score,
# and the number of scanned values
_SCALE_RANGE = (1e-3, 30)
_N_SCALES = 2000
# The maximum deviation of the summed background frequencies from 1
_FREQUENCY_TOLERANCE = 1e-6


class ReducedAlphabet(LetterAlphabet):
    """
    A reduced amino acid alphabet, in which each symbol represents a
    group of similar amino acids.

    Reduced alphabets are used for *k-mer* matching in sensitive
    homology searches: words match despite substitutions within a group.

    Each group is represented by its first amino acid.
    The last symbol ``X`` represents all ambiguous or nonstandard
    symbols of :attr:`ProteinSequence.alphabet_ambiguous`.

    Parameters
    ----------
    reduction : ReducedAlphabet.Reduction or str
        The groups of amino acids, separated by spaces, e.g.
        ``"KREDQN C G H ILV M F Y W P STA"``.
        Each of the 20 canonical amino acids must appear in exactly one
        group.
        A :class:`ReducedAlphabet.Reduction` gives a published reduction.

    Attributes
    ----------
    reduction : str
        The groups of amino acids, separated by spaces.
    groups : tuple of str
        The amino acids of each group, in the order of the symbol codes.

    Examples
    --------

    >>> alphabet = ReducedAlphabet(ReducedAlphabet.Reduction.MURPHY_10)
    >>> print(alphabet.groups)
    ('A', 'KR', 'EDNQ', 'C', 'G', 'H', 'ILVM', 'FYW', 'P', 'ST')
    >>> print(alphabet.get_symbols())
    ('A', 'K', 'E', 'C', 'G', 'H', 'I', 'F', 'P', 'S', 'X')
    >>> reduced = alphabet.reduce(ProteinSequence("MAKWVTFISLLB"))
    >>> print(reduced)
    IAKFISFISIIX
    """

    class Reduction(StrEnum):
        """
        Published reductions of the 20 canonical amino acids.

        - ``MURPHY_10``, ``MURPHY_5``: Derived from BLOSUM substitution
          data :footcite:`Murphy2000`.
        - ``LI_10``: The residue grouping of :footcite:`Li2003`.
        - ``LINCLUST_12``: The *Linclust* alphabet without its extra
          symbol ``X``, computed by mutual information merging on
          BLOSUM62 :footcite:`Steinegger2018`.
        - ``MINIPROT_13``: The alphabet of *miniprot* :footcite:`Li2023`.
        - ``DECIPHER_12``: The alphabet of the *DECIPHER* homology search
          :footcite:`Wright2025`.
        - ``TSSS_4`` to ``TSSS_18``: Nested alphabets derived by
          hierarchical clustering of BLOSUM62 correlations
          :footcite:`Takabatake2021`.
        - ``RAPSEARCH_*``: Alphabets compared in *RAPSearch*, derived
          from structural or substitution data :footcite:`Ye2011`.
        - ``DIAMOND_11``: The alphabet of the first *DIAMOND* version
          :footcite:`Buchfink2015`.
        - ``METABULI_15``: The amino acid alphabet of *Metabuli*
          :footcite:`Kim2026`.
        - ``SE_B_*``, ``SE_V_10``: Alphabets that maximize the entropy of
          the compressed BLOSUM62 or VTML240 substitution probabilities;
          ``LI_A_10``, ``DAYHOFF_6``: further published groupings, as
          listed by :footcite:`Edgar2004a`.
        - ``SHIRYEV_15``: ``SE_B_14`` with *F* and *Y* split, used for
          longer *BLAST* words :footcite:`Shiryev2007`.

        .. footbibliography::
        """

        MURPHY_10 = "A KR EDNQ C G H ILVM FYW P ST"
        MURPHY_5 = "LVIMC ASGTP FYW EDNQ KRH"
        LI_10 = "AST DEQ C FWY G HN IV LM KR P"
        LINCLUST_12 = "AST C DN EQ FY G H IV KR LM P W"
        MINIPROT_13 = "A RK ND C QE G H IV LM FY P ST W"
        DECIPHER_12 = "A C DE FWY G H ILMV N P Q RK ST"
        TSSS_4 = "ASTRKQENDHG P CLIVM FYW"
        TSSS_6 = "AST RKQENDH G P CLIVM FYW"
        TSSS_8 = "AST RKQEND H G P C LIVM FYW"
        TSSS_10 = "A ST RKQE ND H G P C LIVM FYW"
        TSSS_12 = "A S T RKQE ND H G P C LIVM FY W"
        TSSS_14 = "A S T RK QE ND H G P C LIV M FY W"
        TSSS_16 = "A S T RK QE N D H G P C LIV M F Y W"
        TSSS_18 = "A S T R K QE N D H G P C L IV M F Y W"
        RAPSEARCH_DSSP_5 = "AEHKQR FILMVWY CST DN GP"
        RAPSEARCH_DSSP_10 = "EKQR IV LY F AM W HT C DNS GP"
        RAPSEARCH_GBMR_4 = "G ADEKNQRST CFHILMVWY P"
        RAPSEARCH_GBMR_10 = "G D N AEFIKLMQRVW Y H C T S P"
        RAPSEARCH_HSDM_5 = "LIVFMY W C DNTSKEQRAGP H"
        RAPSEARCH_SDM_6 = "YFLIVM C W DNTSQKERAG H P"
        RAPSEARCH_TD_5 = "PG EKRQ DSNTHC IVWYF ALM"
        RAPSEARCH_TD_10 = "P G EKRQ DSN T HC IV WYF A LM"
        DIAMOND_11 = "KREDQN C G H ILV M F Y W P STA"
        METABULI_15 = "FYW ML IV QE A C D G H K N P R S T"
        SE_B_14 = "A C D EQ FY G H IV KR LM N P ST W"
        SE_B_10 = "AST C DN EQ FY G HW ILMV KR P"
        SE_V_10 = "AST C DEN FY G H ILMV KQR P W"
        SE_B_8 = "AST C DHN EKQR FWY G ILMV P"
        SE_B_6 = "AST CP DEHKNQR FWY G ILMV"
        LI_A_10 = "AC DE FWY G HN IV KQR LM P ST"
        DAYHOFF_6 = "AGPST C DENQ FWY HKR ILMV"
        SHIRYEV_15 = "ST IV LM KR EQ A G D P N F Y H C W"

    def __init__(self, reduction: ReducedAlphabet.Reduction | str) -> None:
        groups = tuple(str(reduction).split())
        canonical = ProteinSequence.alphabet_unambiguous.get_symbols()
        if sorted("".join(groups)) != sorted(canonical):
            raise ValueError(
                f"'{reduction}' does not partition the 20 canonical amino acids"
            )
        self._reduction = " ".join(groups)
        self._groups = groups
        super().__init__([group[0] for group in groups] + ["X"])
        # Unmapped ambiguous symbols fall back to the last symbol 'X'
        protein_alphabet = ProteinSequence.alphabet_ambiguous
        self._mapping = np.full(len(protein_alphabet), len(groups), dtype=np.uint8)
        for code, group in enumerate(groups):
            self._mapping[protein_alphabet.encode_multiple(group)] = code

    @property
    def reduction(self) -> str:
        return self._reduction

    @property
    def groups(self) -> tuple[str, ...]:
        return self._groups

    def reduce(self, sequence: ProteinSequence) -> GeneralSequence:
        """
        Convert a protein sequence into this reduced alphabet.

        Parameters
        ----------
        sequence : ProteinSequence
            The sequence to convert.
            It may use the ambiguous or the unambiguous alphabet.

        Returns
        -------
        reduced : GeneralSequence
            The sequence in this alphabet.
        """
        # The ambiguous alphabet extends the unambiguous one,
        # so the mapping is valid for codes of both
        reduced = GeneralSequence(self)
        reduced.code = self._mapping[sequence.code]
        return reduced

    def reduce_matrix(
        self, matrix: SubstitutionMatrix[str, str], rectangular: bool = False
    ) -> SubstitutionMatrix[str, str]:
        """
        Convert a substitution matrix for amino acids into a substitution
        matrix for this reduced alphabet.

        Parameters
        ----------
        matrix : SubstitutionMatrix
            The substitution matrix to convert.
            It must be symmetric and contain the 20 canonical amino acids.
        rectangular : bool, optional
            If true, only the second alphabet of the returned matrix is
            this reduced alphabet, while the first alphabet is
            :attr:`ProteinSequence.alphabet_unambiguous`.
            Hence, the matrix scores the substitution of an amino acid
            by a group of amino acids.

        Returns
        -------
        reduced_matrix : SubstitutionMatrix
            The substitution matrix for this alphabet.
            The symbol ``X`` scores ``-1`` with each symbol.

        Notes
        -----
        A substitution matrix contains the scaled and rounded logarithm
        of the odds ratio between the probability to find two amino acids
        aligned in related sequences and the probability to find them
        by chance, i.e. the product of their background frequencies.
        These probabilities and the scale are not known for a given
        matrix.
        However, they are implied by the scores, as the background
        frequencies need to be the marginal probabilities of the aligned
        pairs.

        Hence, the probabilities and the scale are estimated from the
        matrix at first.
        Then the probabilities of the amino acids in each group are
        summed and the scores are computed from them with the same scale
        as the original matrix.
        """
        scale, background, joint = _implied_probabilities(matrix)
        canonical_alphabet = ProteinSequence.alphabet_unambiguous
        n_groups = len(self._groups)
        membership = np.zeros((len(canonical_alphabet), n_groups))
        for code, group in enumerate(self._groups):
            membership[canonical_alphabet.encode_multiple(group), code] = 1
        group_background = background @ membership
        if rectangular:
            alphabet1 = canonical_alphabet
            row_background = background
            joint = joint @ membership
        else:
            alphabet1 = self
            row_background = group_background
            joint = membership.T @ joint @ membership

        scores = np.full((len(alphabet1), len(self)), -1, dtype=np.int32)
        scores[: len(row_background), :n_groups] = np.rint(
            np.log(joint / np.outer(row_background, group_background)) / scale
        )
        return SubstitutionMatrix(alphabet1, self, scores)

    @staticmethod
    def from_matrix(
        matrix: SubstitutionMatrix[str, str],
        n_groups: int,
        method: Literal[
            "mutual_information", "entropy", "correlation"
        ] = "mutual_information",
        linkage: Literal["single", "complete", "average"] = "average",
        n_best: int = 4,
    ) -> ReducedAlphabet:
        """
        Create a reduced alphabet by clustering the amino acids based on
        a substitution matrix.

        The clustering starts with each amino acid in its own group.
        Then the two groups that fit best according to the `method` are
        merged repeatedly, until the requested number of groups remains.

        Parameters
        ----------
        matrix : SubstitutionMatrix
            The substitution matrix to derive the groups from.
            It must be symmetric and contain the 20 canonical amino acids.
        n_groups : int
            The number of groups in the reduced alphabet, not including
            the symbol ``X``.
        method : {'mutual_information', 'entropy', 'correlation'}, optional
            The criterion for merging two groups:

            - ``'mutual_information'`` - The two groups are merged,
              whose merge keeps the highest mutual information between
              the aligned symbols of the reduced alphabet.
              The required probabilities are estimated from the matrix
              in the same way as in :meth:`reduce_matrix()`.
              This is the procedure of *MMseqs2* and *Linclust*.
            - ``'entropy'`` - The same measure as for
              ``'mutual_information'`` is maximized, which is also called
              the entropy of the reduced substitution matrix.
              However, not only the best merge is pursued:
              For each number of groups the `n_best` alphabets with the
              highest measure are retained and the merges of all of them
              are the candidates for the alphabets with one group less.
              Hence, the alphabets for different numbers of groups are
              not necessarily nested.
              This is the construction of the ``SE_*`` alphabets in
              :class:`ReducedAlphabet.Reduction`.
            - ``'correlation'`` - The two most similar groups are merged.
              The similarity of two amino acids is the Pearson
              correlation coefficient of their scores with the 20
              canonical amino acids.
              The similarity of two groups is computed from the
              similarities between their amino acids according to the
              `linkage`.
        linkage : {'single', 'complete', 'average'}, optional
            The similarity of two groups is the maximum (``'single'``),
            the minimum (``'complete'``) or the mean (``'average'``) of
            the similarities between each amino acid of one group and
            each amino acid of the other group.
            Only used, if `method` is ``'correlation'``.
        n_best : int, optional
            The number of alphabets that are retained for each number of
            groups.
            The default was reported to be sufficient for the ``SE_*``
            alphabets, i.e. larger values gave the same alphabets.
            With ``n_best=1`` the result is the same as for
            ``'mutual_information'``.
            Only used, if `method` is ``'entropy'``.

        Returns
        -------
        alphabet : ReducedAlphabet
            The reduced alphabet.
            The amino acids in each group are ordered as in
            :attr:`ProteinSequence.alphabet_unambiguous` and the groups
            are ordered by their first amino acid.

        Notes
        -----
        The methods ``'mutual_information'`` and ``'entropy'`` rely on the
        probabilities estimated from the substitution matrix.
        As the scores of a substitution matrix are usually rounded to
        integers, these probabilities deviate from the ones the matrix
        was computed from.
        Since the best merges often differ only slightly in their mutual
        information, this may change the resulting alphabet:
        For example, ``LINCLUST_12`` and ``SE_B_10`` in
        :class:`ReducedAlphabet.Reduction` were derived from the
        probabilities underlying *BLOSUM62* and are not reproduced from
        its integer scores.
        A matrix with scores in smaller units gives more accurate
        probabilities.
        """
        canonical_symbols = ProteinSequence.alphabet_unambiguous.get_symbols()
        if not 1 <= n_groups <= len(canonical_symbols):
            raise ValueError(
                f"The number of groups must be between 1 and {len(canonical_symbols)}"
            )
        if linkage == "single":
            link = np.max
        elif linkage == "complete":
            link = np.min
        elif linkage == "average":
            link = np.mean
        else:
            raise ValueError(f"Unknown linkage '{linkage}'")
        if n_best < 1:
            raise ValueError("At least one alphabet must be retained")

        if method in ("mutual_information", "entropy"):
            _, background, joint = _implied_probabilities(matrix)
            fit = functools.partial(_merged_mutual_information, background, joint)
        elif method == "correlation":
            correlation = np.corrcoef(_canonical_scores(matrix))
            fit = functools.partial(_group_similarity, correlation, link)  # pyright: ignore[reportArgumentType]
        else:
            raise ValueError(f"Unknown method '{method}'")

        membership = _cluster(
            len(canonical_symbols), n_groups, fit, n_best if method == "entropy" else 1
        )
        return ReducedAlphabet(
            " ".join(
                "".join(itertools.compress(canonical_symbols, is_member))
                for is_member in membership.T
            )
        )

    def __repr__(self) -> str:
        return f"ReducedAlphabet('{self._reduction}')"

    def __eq__(self, item: object) -> bool:
        # Different reductions may share the same representative symbols
        if not isinstance(item, ReducedAlphabet):
            return False
        return self._reduction == item._reduction

    def __hash__(self) -> int:
        return hash(self._reduction)


def _canonical_scores(matrix: SubstitutionMatrix[str, str]) -> NDArray2[N, N, np.int32]:
    """
    Get the scores between the 20 canonical amino acids from a symmetric
    substitution matrix.
    """
    if not matrix.is_symmetric():
        raise ValueError("A symmetric substitution matrix is required")
    try:
        codes = matrix.get_alphabet1().encode_multiple(
            ProteinSequence.alphabet_unambiguous.get_symbols()
        )
    except AlphabetError:
        raise ValueError(
            "The substitution matrix does not contain all canonical amino acids"
        )
    return matrix.score_matrix()[np.ix_(codes, codes)]


def _implied_probabilities(
    matrix: SubstitutionMatrix[str, str],
) -> tuple[float, NDArray1[N, np.float64], NDArray2[N, N, np.float64]]:
    """
    Estimate the probabilities and scale implied by a substitution matrix.

    Parameters
    ----------
    matrix : SubstitutionMatrix
        The symmetric substitution matrix containing the 20 canonical
        amino acids.

    Returns
    -------
    scale : float
        The positive factor :math:`\\lambda` that converts a score into
        the natural logarithm of an odds ratio.
    background : ndarray, shape=(20,), dtype=float
        The background frequency :math:`p_i` of each canonical amino acid.
    joint : ndarray, shape=(20,20), dtype=float
        The probability :math:`q_{ij}` of each pair of canonical amino
        acids to be aligned.

    Notes
    -----
    The score of a substitution matrix is
    :math:`s_{ij} = \\ln(q_{ij} / (p_i p_j)) / \\lambda`.
    As the background frequencies are the marginal probabilities of the
    aligned pairs, the equation

    .. math::

        \\sum_j p_j e^{\\lambda s_{ij}} = 1

    holds for each amino acid :math:`i`.
    Hence, the background frequencies for a given scale are the solution
    of a system of linear equations.
    The scale is the positive value, where these frequencies are positive
    and sum to 1.
    It is found by scanning increasing scales for a change in the sign of
    the deviation of this sum from 1, followed by a bisection.
    """
    scores = _canonical_scores(matrix)
    if scores.max() <= 0:
        raise ValueError("The substitution matrix contains no positive score")

    def frequencies(scale: float) -> NDArray1[Any, np.float64]:
        try:
            return np.linalg.solve(np.exp(scale * scores), np.ones(len(scores)))
        except np.linalg.LinAlgError:
            return np.full(len(scores), np.nan)

    def excess(scale: float) -> float:
        return np.sum(frequencies(scale)) - 1

    lower = None
    lower_excess = np.nan
    for upper in np.geomspace(*_SCALE_RANGE, _N_SCALES) / scores.max():
        upper_excess = excess(upper)
        if not np.isfinite(upper_excess):
            # The linear equations have no unique solution for this scale
            continue
        if lower is not None and (lower_excess > 0) != (upper_excess > 0):
            scale = _bisect(excess, lower, upper)
            background = frequencies(scale)
            # The sign also changes at scales that are no valid solution:
            # at poles and at roots where some frequencies are negative
            if (
                np.all(background > 0)
                and abs(np.sum(background) - 1) < _FREQUENCY_TOLERANCE
            ):
                joint = np.outer(background, background) * np.exp(scale * scores)
                return float(scale), background, joint
        lower = upper
        lower_excess = upper_excess
    raise ValueError(
        "The substitution matrix implies no valid amino acid background frequencies"
    )


def _bisect(function: Callable[[float], float], lower: float, upper: float) -> float:
    """
    Find the root of a function between two values, where the function
    has different signs.
    """
    is_lower_positive = function(lower) > 0
    while True:
        center = (lower + upper) / 2
        if center <= lower or center >= upper:
            # The interval cannot be divided further in floating point precision
            return center
        if (function(center) > 0) == is_lower_positive:
            lower = center
        else:
            upper = center


def _merged_mutual_information(
    background: NDArray1[N, np.float64],
    joint: NDArray2[N, N, np.float64],
    membership: NDArray2[N, Any, np.bool_],
    i: int,
    j: int,
) -> float:
    """
    Get the mutual information between the aligned symbols of a reduced
    alphabet after two of its groups are merged.

    `membership` is the boolean matrix that indicates whether an amino acid
    (row) is part of a group (column), `i` and `j` are the merged groups.
    """
    merged = np.delete(membership, j, axis=1)
    merged[:, i] |= membership[:, j]
    group_background = background @ merged
    group_joint = merged.T @ joint @ merged
    return np.sum(
        group_joint * np.log(group_joint / np.outer(group_background, group_background))
    )


def _group_similarity(
    similarity: NDArray2[N, N, np.float64],
    link: Callable[[NDArray2[Any, Any, np.float64]], float],
    membership: NDArray2[N, Any, np.bool_],
    i: int,
    j: int,
) -> float:
    """
    Get the similarity of two groups from the similarities between each
    amino acid of one group and each amino acid of the other group.

    `membership` is the boolean matrix that indicates whether an amino acid
    (row) is part of a group (column), `i` and `j` are the compared groups.
    """
    return link(similarity[np.ix_(membership[:, i], membership[:, j])])


def _cluster(
    n_elements: int,
    n_clusters: int,
    fit: Callable[[NDArray2[Any, Any, np.bool_], int, int], float],
    n_best: int = 1,
) -> NDArray2[Any, Any, np.bool_]:
    """
    Agglomerative clustering: Starting from one cluster per element,
    merge the two clusters with the highest fit, until the given
    number of clusters remains.

    If `n_best` is greater than 1, the merges with the highest fit are
    not only searched in one clustering:
    In each step the `n_best` different clusterings with the highest fit
    are retained and the merges of all of them are compared in the next
    step.
    This requires a fit that is comparable between different clusterings.

    `fit` takes the boolean matrix that indicates whether an element (row)
    is part of a cluster (column) and the indices of two clusters.
    This matrix is also returned for the final clusters, which are
    ordered by their first element.
    """
    retained = [np.identity(n_elements, dtype=bool)]
    for _ in range(n_elements - n_clusters):
        candidates: dict[bytes, tuple[float, NDArray2[Any, Any, np.bool_]]] = {}
        for membership in retained:
            for i, j in itertools.combinations(range(membership.shape[1]), 2):
                # Merging into the first of both clusters keeps the order of clusters
                merged = np.delete(membership, j, axis=1)
                merged[:, i] |= membership[:, j]
                # Merges in different clusterings may give the same clustering
                key = merged.tobytes()
                if key not in candidates:
                    candidates[key] = (fit(membership, i, j), merged)
        # In case of equal fit the first merges are kept, as the sort is stable
        retained = [
            merged
            for _, merged in sorted(
                candidates.values(), key=lambda candidate: candidate[0], reverse=True
            )[:n_best]
        ]
    return retained[0]
