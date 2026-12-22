import pytest
import biotite.sequence.align as align
from benchmarks.sequence.align import kmer_data


@pytest.fixture(scope="module")
def matrix():
    return align.SubstitutionMatrix.std_protein_matrix()


@pytest.fixture(scope="module")
def score_threshold_rule(matrix):
    return align.ScoreThresholdRule(matrix, 10)


@pytest.mark.benchmark
def benchmark_similar_kmers(score_threshold_rule):
    """
    Find all k-mers similar to a reference k-mer using a score threshold.
    """
    KMER_CODE = 0

    score_threshold_rule.similar_kmers(kmer_data.PROTEIN_KMER_ALPHABET, KMER_CODE)


@pytest.fixture(scope="module", params=kmer_data.NUCLEOTIDE_KMER_ALPHABETS)
def nucleotide_kmers(request):
    alphabet = request.param
    return alphabet, alphabet.create_kmers(kmer_data.NUCLEOTIDE_CODE)


@pytest.mark.benchmark
def benchmark_score_threshold_rule(nucleotide_kmers):
    kmer_alphabet, kmer_code = nucleotide_kmers
    SCORE_THRESHOLD = 10

    matrix = align.SubstitutionMatrix.std_nucleotide_matrix()
    rule = align.ScoreThresholdRule(matrix, SCORE_THRESHOLD)
    for kmer in kmer_code:
        rule.similar_kmers(kmer_alphabet, kmer)
