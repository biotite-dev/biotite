import numpy as np
import pytest
import biotite.sequence as seq
from benchmarks.sequence.align import kmer_data

SEQ_LENGTH = 10_000


@pytest.fixture(scope="module")
def sequence():
    sequence = seq.ProteinSequence(ambiguous=True)
    sequence.code = np.random.default_rng(0).integers(
        len(seq.ProteinSequence.alphabet_ambiguous), size=SEQ_LENGTH
    )
    return sequence


@pytest.mark.benchmark
def benchmark_create_kmers(sequence):
    """
    Create k-mer codes from a sequence.
    """
    kmer_data.PROTEIN_KMER_ALPHABET.create_kmers(sequence.code)


@pytest.mark.parametrize("kmer_alphabet", kmer_data.NUCLEOTIDE_KMER_ALPHABETS)
@pytest.mark.benchmark
def benchmark_kmer_decomposition(kmer_alphabet):
    kmer_alphabet.create_kmers(kmer_data.NUCLEOTIDE_CODE)
