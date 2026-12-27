import numpy as np
import pytest
import biotite.sequence as seq
import biotite.sequence.align as align


@pytest.fixture
def kmer_alphabet():
    return align.KmerAlphabet(seq.ProteinSequence.alphabet_ambiguous, 3)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("tabulate_pairs", [False, True])
@pytest.mark.parametrize("max_kmers", [None, 1, 5, 100])
@pytest.mark.parametrize("rectangular", [False, True])
def test_score_threshold_rule(
    monkeypatch, seed, k, tabulate_pairs, max_kmers, rectangular
):
    """
    Test if the similar *k-mers* given by :class:`ScoreThresholdRule` are equal
    to the *k-mers* obtained from sorting the scores of all *k-mers*.
    For the rectangular matrix the input *k-mer* stems from the amino acid
    alphabet, while the similar *k-mers* are from a smaller alphabet.
    The substitutions of symbol pairs are tabulated only for small alphabets,
    so the test is also run without them.
    """
    if not tabulate_pairs:
        monkeypatch.setattr(align.kmersimilarity, "_MAX_PAIR_SUBSTITUTIONS", 0)
    rng = np.random.default_rng(seed)
    if rectangular:
        alphabet = seq.LetterAlphabet("ABCDEFGH")
        query_alphabet = seq.ProteinSequence.alphabet_ambiguous
        matrix = align.SubstitutionMatrix(
            query_alphabet,
            alphabet,
            rng.integers(-5, 10, size=(len(query_alphabet), len(alphabet))),
        )
    else:
        alphabet = query_alphabet = seq.ProteinSequence.alphabet_ambiguous
        matrix = align.SubstitutionMatrix.std_protein_matrix()
    kmer_alphabet = align.KmerAlphabet(alphabet, k)
    query_kmer_alphabet = align.KmerAlphabet(query_alphabet, k)
    kmer = rng.integers(len(query_kmer_alphabet))
    threshold = rng.integers(0, 15)

    all_kmers = kmer_alphabet.split(np.arange(len(kmer_alphabet)))
    scores = matrix.score_matrix()[query_kmer_alphabet.split(kmer), all_kmers].sum(
        axis=-1
    )
    # Sort by descending score and then by ascending k-mer code
    ref_kmers = [
        ref_kmer
        for ref_kmer in np.lexsort((np.arange(len(scores)), -scores)).tolist()
        if scores[ref_kmer] >= threshold
    ]
    if max_kmers is not None and len(ref_kmers) > max_kmers:
        # For the rectangular matrix the input k-mer is from another alphabet
        is_similar_to_itself = not rectangular and kmer in ref_kmers
        ref_kmers = ref_kmers[:max_kmers]
        if is_similar_to_itself and kmer not in ref_kmers:
            ref_kmers[-1] = kmer

    rule = align.ScoreThresholdRule(matrix, threshold, max_kmers)
    test_kmers = rule.similar_kmers(kmer_alphabet, kmer)

    assert test_kmers.dtype == np.int64
    # The order of the similar k-mers is not specified
    assert sorted(test_kmers.tolist()) == sorted(ref_kmers)


def test_invalid_matrix(kmer_alphabet):
    """
    Expect an error when the k-mer alphabet is incompatible with the
    substitution matrix.
    """
    test_rule = align.ScoreThresholdRule(
        align.SubstitutionMatrix.std_nucleotide_matrix(), 0
    )
    with pytest.raises(ValueError):
        test_rule.similar_kmers(kmer_alphabet, 0)


@pytest.mark.parametrize("invalid_kmer", [-1, 1000000])
def test_invalid_kmer(kmer_alphabet, invalid_kmer):
    """
    Expect an error when an invalid k-mer code is given as input.
    """
    test_rule = align.ScoreThresholdRule(
        align.SubstitutionMatrix.std_protein_matrix(), 0
    )
    with pytest.raises(seq.AlphabetError):
        test_rule.similar_kmers(kmer_alphabet, invalid_kmer)
