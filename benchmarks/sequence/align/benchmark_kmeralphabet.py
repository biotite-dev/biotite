import numpy as np
import pytest
import biotite.sequence as seq

SEQ_LENGTH = 10_000


@pytest.fixture(scope="module")
def sequence():
    sequence = seq.ProteinSequence(ambiguous=True)
    sequence.code = np.random.default_rng(0).integers(
        len(seq.ProteinSequence.alphabet_ambiguous), size=SEQ_LENGTH
    )
    return sequence


@pytest.mark.benchmark
def benchmark_create_kmers(protein_kmer_alphabet, sequence):
    """
    Create k-mer codes from a sequence.
    """
    protein_kmer_alphabet.create_kmers(sequence.code)


@pytest.mark.benchmark
def benchmark_kmer_decomposition(kmer_alphabet, seq_code):
    kmer_alphabet.create_kmers(seq_code)
