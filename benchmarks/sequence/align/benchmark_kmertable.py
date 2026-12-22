import pickle
from functools import partial
import numpy as np
import pytest
import biotite.sequence as seq
import biotite.sequence.align as align
from benchmarks.sequence.align import kmer_data

N_SEQUENCES = 100

indexing_tables = pytest.mark.parametrize(
    "table_type, kwargs",
    [
        pytest.param(align.KmerTable, {}, id="KmerTable"),
        pytest.param(
            align.BucketKmerTable, {"n_buckets": 100_000}, id="BucketKmerTable(100000)"
        ),
    ],
)


@pytest.fixture(scope="module", params=kmer_data.NUCLEOTIDE_KMER_ALPHABETS)
def kmer_alphabet(request):
    return request.param


@pytest.fixture(scope="module")
def kmer_code(kmer_alphabet):
    return kmer_alphabet.create_kmers(kmer_data.NUCLEOTIDE_CODE)


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(align.KmerTable.from_kmers, id="KmerTable"),
        pytest.param(
            partial(align.BucketKmerTable.from_kmers, n_buckets=10_000),
            id="BucketKmerTable(10000)",
        ),
    ],
)
def kmer_table(kmer_alphabet, request):
    seq_codes = np.random.default_rng(0).integers(
        len(kmer_data.NUCLEOTIDE_ALPHABET),
        size=(N_SEQUENCES, 1000),
        dtype=np.uint8,
    )
    kmers = [kmer_alphabet.create_kmers(code) for code in seq_codes]
    return request.param(kmer_alphabet, kmers)


@pytest.fixture(scope="module")
def query_code():
    return np.random.default_rng(1).integers(
        len(kmer_data.NUCLEOTIDE_ALPHABET), size=1000, dtype=np.uint8
    )


@pytest.fixture(scope="module")
def query_kmers(kmer_alphabet, query_code):
    return kmer_alphabet.create_kmers(query_code)


@indexing_tables
@pytest.mark.benchmark
def benchmark_indexing_from_sequences(kmer_alphabet, table_type, kwargs):
    sequence = seq.NucleotideSequence()
    sequence.code = kmer_data.NUCLEOTIDE_CODE
    sequences = [sequence] * N_SEQUENCES
    table_type.from_sequences(
        kmer_alphabet.k, sequences, spacing=kmer_alphabet.spacing, **kwargs
    )


@indexing_tables
@pytest.mark.benchmark
def benchmark_indexing_from_kmers(kmer_alphabet, table_type, kwargs):
    kmers = [kmer_alphabet.create_kmers(kmer_data.NUCLEOTIDE_CODE)] * N_SEQUENCES
    table_type.from_kmers(kmer_alphabet, kmers, **kwargs)


@indexing_tables
@pytest.mark.benchmark
def benchmark_indexing_from_kmer_selection(
    kmer_alphabet, kmer_code, table_type, kwargs
):
    kmers = [kmer_code] * N_SEQUENCES
    positions = [np.arange(len(kmer_code), dtype=np.uint32)] * N_SEQUENCES
    table_type.from_kmer_selection(kmer_alphabet, positions, kmers, **kwargs)


@pytest.mark.benchmark
def benchmark_match(query_code, kmer_table):
    # Independent target and query sequences avoid a full self-match and
    # reduce the cost of reallocating the match buffer.
    sequence = seq.NucleotideSequence()
    sequence.code = query_code
    kmer_table.match(sequence)


@pytest.mark.benchmark
def benchmark_match_kmer_selection(query_kmers, kmer_table):
    # As in benchmark_match(), the query is independent of the target sequences.
    positions = np.arange(len(query_kmers), dtype=np.uint32)
    kmer_table.match_kmer_selection(positions, query_kmers)


@pytest.mark.benchmark
def benchmark_match_table(kmer_table):
    kmer_table.match_table(kmer_table)


@pytest.mark.benchmark
def benchmark_pickle_and_unpickle(kmer_table):
    pickle.loads(pickle.dumps(kmer_table))
