import numpy as np
import pytest
import biotite.sequence as seq
import biotite.sequence.align as align


@pytest.fixture(scope="module")
def protein_kmer_alphabet():
    return align.KmerAlphabet(seq.ProteinSequence.alphabet_ambiguous, k=3)


@pytest.fixture(scope="module", params=[None, "11*11*1*1***111"])
def kmer_alphabet(request):
    return align.KmerAlphabet(
        seq.NucleotideSequence.alphabet_unambiguous, k=9, spacing=request.param
    )


@pytest.fixture(scope="module")
def seq_code():
    LENGTH = 1000

    rng = np.random.default_rng(0)
    return rng.integers(
        len(seq.NucleotideSequence.alphabet_unambiguous), size=LENGTH, dtype=np.uint8
    )


@pytest.fixture(scope="module")
def kmer_code(kmer_alphabet, seq_code):
    return kmer_alphabet.create_kmers(seq_code)
