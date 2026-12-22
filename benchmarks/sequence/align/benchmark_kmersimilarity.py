import pytest
import biotite.sequence.align as align


@pytest.fixture(scope="module")
def matrix():
    return align.SubstitutionMatrix.std_protein_matrix()


@pytest.fixture(scope="module")
def score_threshold_rule(matrix):
    return align.ScoreThresholdRule(matrix, 10)


@pytest.mark.benchmark
def benchmark_similar_kmers(score_threshold_rule, protein_kmer_alphabet):
    """
    Find all k-mers similar to a reference k-mer using a score threshold.
    """
    KMER_CODE = 0

    score_threshold_rule.similar_kmers(protein_kmer_alphabet, KMER_CODE)


@pytest.mark.benchmark
def benchmark_score_threshold_rule(kmer_alphabet, kmer_code):
    SCORE_THRESHOLD = 10

    matrix = align.SubstitutionMatrix.std_nucleotide_matrix()
    rule = align.ScoreThresholdRule(matrix, SCORE_THRESHOLD)
    for kmer in kmer_code:
        rule.similar_kmers(kmer_alphabet, kmer)
