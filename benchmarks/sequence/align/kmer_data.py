"""
Share deterministic inputs across the k-mer benchmarks.

A ``conftest.py`` in this directory makes pytest filter hooks for benchmarks
outside this directory. CodSpeed includes that overhead in its measurements,
which can make unrelated benchmarks appear slower. Importing the inputs
directly avoids this overhead.
"""

import numpy as np
import pytest
import biotite.sequence as seq
import biotite.sequence.align as align

PROTEIN_KMER_ALPHABET = align.KmerAlphabet(seq.ProteinSequence.alphabet_ambiguous, k=3)

NUCLEOTIDE_ALPHABET = seq.NucleotideSequence.alphabet_unambiguous
NUCLEOTIDE_CODE = np.random.default_rng(0).integers(
    len(NUCLEOTIDE_ALPHABET), size=1000, dtype=np.uint8
)
NUCLEOTIDE_KMER_ALPHABETS = [
    pytest.param(
        align.KmerAlphabet(NUCLEOTIDE_ALPHABET, k=9, spacing=spacing), id=str(spacing)
    )
    for spacing in (None, "11*11*1*1***111")
]
