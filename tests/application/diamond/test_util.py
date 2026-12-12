import numpy as np
import pytest
import biotite.sequence as seq
import biotite.sequence.align as align
from biotite.application.diamond import (
    AlignmentArchive,
    DiamondApp,
    SequenceDatabase,
    create_database_from_sequences,
    get_alignment_table,
    get_alignments,
    get_clusters,
    get_sequences_from_database,
    search_sequences,
)

AMINO_ACIDS = list(seq.ProteinSequence.alphabet_unambiguous.get_symbols())


def _random_protein_sequence(rng, length):
    return "".join(rng.choice(AMINO_ACIDS, size=length))


def _mutate(rng, sequence, rate, indel_length=0):
    """
    Randomize each position of the given sequence string with probability `rate`
    and optionally remove a segment and insert a random one elsewhere.
    """
    symbols = np.array(list(sequence))
    mutation_mask = rng.random(len(symbols)) < rate
    symbols[mutation_mask] = rng.choice(
        AMINO_ACIDS, size=np.count_nonzero(mutation_mask)
    )
    mutant = "".join(symbols)
    if indel_length > 0:
        deletion_start = len(mutant) // 3
        insertion_start = 2 * len(mutant) // 3
        mutant = (
            mutant[:deletion_start]
            + mutant[deletion_start + indel_length : insertion_start]
            + _random_protein_sequence(rng, indel_length)
            + mutant[insertion_start:]
        )
    return mutant


def _reverse_translate(rng, sequence):
    """
    Get a random nucleotide sequence that is translated into the given protein
    sequence.
    """
    codon_table = seq.CodonTable.default_table()
    return "".join(rng.choice(codon_table[symbol]) for symbol in sequence)


@pytest.mark.parametrize("seed", range(5))
def test_sequence_roundtrip(diamond_app, seed):
    """
    Arbitrary protein sequences survive a database roundtrip unchanged.
    """
    rng = np.random.default_rng(seed)
    sequences = {
        f"sequence_{i}": _random_protein_sequence(rng, int(rng.integers(1, 200)))
        for i in range(int(rng.integers(1, 10)))
    }

    database = create_database_from_sequences(
        diamond_app,
        {name: seq.ProteinSequence(sequence) for name, sequence in sequences.items()},
    )

    assert get_sequences_from_database(diamond_app, database) == sequences


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("identifier", ["query", "sp|P12345|TEST_HUMAN"])
def test_self_search(diamond_app, seed, identifier):
    """
    A sequence searched against itself gives a single ungapped identity
    alignment and the identifier is kept as it is.
    """
    sequence = seq.ProteinSequence(
        _random_protein_sequence(np.random.default_rng(seed), 100)
    )
    database = create_database_from_sequences(diamond_app, {identifier: sequence})

    archive = search_sequences(diamond_app, {identifier: sequence}, database, threads=1)
    table = get_alignment_table(diamond_app, archive, ["qseqid", "sseqid", "pident"])
    alignments = get_alignments(diamond_app, archive)

    assert table == {"qseqid": [identifier], "sseqid": [identifier], "pident": ["100"]}
    assert list(alignments.keys()) == [(identifier, identifier)]
    alignment = alignments[identifier, identifier]
    assert alignment.sequences == [sequence, sequence]
    assert alignment.trace.tolist() == [[i, i] for i in range(len(sequence))]


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(
    ["matrix_name", "gap_penalty"],
    [
        (None, None),
        ("BLOSUM62", (-12, -1)),
        ("BLOSUM62", (-8, -2)),
        ("BLOSUM50", (-15, -2)),
        ("PAM250", (-17, -2)),
    ],
)
def test_alignment_scores(diamond_app, seed, matrix_name, gap_penalty):
    """
    Homologs of the queries are found, while unrelated sequences are not, and
    the returned alignments reproduce the reported scores, i.e. the alignments
    and the scoring scheme are passed correctly.
    Also the hits must be ordered by E-value.
    """
    N_QUERIES = 2
    N_HOMOLOGS = 3
    SEQUENCE_LENGTH = 200
    MUTATION_RATE = 0.2
    INDEL_LENGTH = 5
    # The default scoring scheme of DIAMOND
    DEFAULT_MATRIX = "BLOSUM62"
    DEFAULT_GAP_PENALTY = (-12, -1)

    rng = np.random.default_rng(seed)
    queries = {
        f"query_{i}": _random_protein_sequence(rng, SEQUENCE_LENGTH)
        for i in range(N_QUERIES)
    }
    targets = {
        f"homolog_{i}_{j}": _mutate(rng, query, MUTATION_RATE, INDEL_LENGTH)
        for i, query in enumerate(queries.values())
        for j in range(N_HOMOLOGS)
    }
    targets["unrelated"] = _random_protein_sequence(rng, SEQUENCE_LENGTH)
    database = create_database_from_sequences(diamond_app, targets)
    alphabet = seq.ProteinSequence.alphabet_ambiguous
    kwargs = {}
    if matrix_name is not None:
        kwargs["matrix"] = matrix_name
        kwargs["gap_penalty"] = gap_penalty

    archive = search_sequences(
        diamond_app,
        queries,
        database,
        # Avoid scores that are not solely based on the scoring scheme
        comp_based_stats=0,
        masking="none",
        threads=1,
        **kwargs,
    )
    table = get_alignment_table(
        diamond_app, archive, ["qseqid", "sseqid", "score", "evalue"]
    )
    alignments = get_alignments(diamond_app, archive)

    assert set(alignments.keys()) == {
        (f"query_{i}", f"homolog_{i}_{j}")
        for i in range(N_QUERIES)
        for j in range(N_HOMOLOGS)
    }
    matrix = align.SubstitutionMatrix(alphabet, alphabet, matrix_name or DEFAULT_MATRIX)
    ref_scores = {
        (query, target): int(score)
        for query, target, score in zip(
            table["qseqid"], table["sseqid"], table["score"]
        )
    }
    for (query_id, target_id), alignment in alignments.items():
        assert str(alignment.sequences[0]) == queries[query_id]
        assert str(alignment.sequences[1]) == targets[target_id]
        # The alignment must contain the introduced indels
        assert np.count_nonzero(alignment.trace == -1) > 0
        score = align.score(
            alignment,
            matrix,
            gap_penalty or DEFAULT_GAP_PENALTY,
            terminal_penalty=False,
        )
        assert score == ref_scores[query_id, target_id]
    e_values = {
        (query, target): float(e_value)
        for query, target, e_value in zip(
            table["qseqid"], table["sseqid"], table["evalue"]
        )
    }
    ordered_e_values = [e_values[key] for key in alignments]
    assert ordered_e_values == sorted(ordered_e_values)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("offset", [0, 1, 2])
def test_translated_search(diamond_app, seed, reverse, offset):
    """
    A translated search gives the same alignment as the search with the
    translated query, irrespective of the strand and reading frame the protein
    is encoded in.
    """
    SEQUENCE_LENGTH = 150
    MUTATION_RATE = 0.2
    INDEL_LENGTH = 5
    FLANK_LENGTH = 30

    rng = np.random.default_rng(seed)
    protein = _random_protein_sequence(rng, SEQUENCE_LENGTH)
    target = _mutate(rng, protein, MUTATION_RATE, INDEL_LENGTH)
    database = create_database_from_sequences(diamond_app, {"target": target})
    # Embed the gene into flanking regions,
    # which do not start with a complete codon
    gene = seq.NucleotideSequence(
        "".join(rng.choice(list("ACGT"), size=FLANK_LENGTH * 3 + offset))
        + _reverse_translate(rng, protein)
        + "".join(rng.choice(list("ACGT"), size=FLANK_LENGTH * 3))
    )
    if reverse:
        gene = gene.reverse().complement()

    ref_archive = search_sequences(
        diamond_app, {"query": seq.ProteinSequence(protein)}, database, threads=1
    )
    ref_alignment = get_alignments(diamond_app, ref_archive)["query", "target"]
    archive = search_sequences(diamond_app, {"query": gene}, database, threads=1)
    table = get_alignment_table(diamond_app, archive, ["qframe", "qseq_translated"])
    alignment = get_alignments(diamond_app, archive)["query", "target"]

    assert archive.genetic_code == 1
    assert ref_archive.genetic_code is None
    assert table["qframe"] == [str(-(offset + 1) if reverse else offset + 1)]
    translated_query, aligned_target = alignment.sequences
    assert isinstance(translated_query, seq.ProteinSequence)
    assert str(aligned_target) == target
    # The query is the translation of the complete reading frame...
    assert len(translated_query) == len(gene) // 3
    assert str(translated_query)[FLANK_LENGTH : FLANK_LENGTH + len(protein)] == protein
    # ...of which DIAMOND reports the aligned part
    query_indices = alignment.trace[:, 0]
    query_indices = query_indices[query_indices != -1]
    assert (
        str(translated_query[query_indices[0] : query_indices[-1] + 1])
        == table["qseq_translated"][0]
    )
    # The flanking regions shift the position of the protein in the query
    ref_trace = ref_alignment.trace.copy()
    ref_trace[ref_trace[:, 0] != -1, 0] += FLANK_LENGTH
    assert alignment.trace.tolist() == ref_trace.tolist()


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("linear", [False, True])
def test_clusters(diamond_app, seed, linear):
    """
    Clustering families of mutated sequences recovers the families.
    """
    N_FAMILIES = 3
    N_MEMBERS = 3
    SEQUENCE_LENGTH = 150
    MUTATION_RATE = 0.1
    # By default, linear clustering expects a higher sequence identity than
    # the one between the family members
    MIN_IDENTITY = 50

    rng = np.random.default_rng(seed)
    sequences = {}
    for i in range(N_FAMILIES):
        ancestor = _random_protein_sequence(rng, SEQUENCE_LENGTH)
        for j in range(N_MEMBERS):
            sequences[f"family_{i}_member_{j}"] = _mutate(rng, ancestor, MUTATION_RATE)
    database = create_database_from_sequences(diamond_app, sequences)

    command = diamond_app.cluster_linear if linear else diamond_app.cluster
    clusters = get_clusters(
        command(database, approx_id=MIN_IDENTITY, threads=1).result()
    )

    assert len(clusters) == N_FAMILIES
    for representative, members in clusters.items():
        family = representative.split("_member_")[0]
        assert representative in members
        assert sorted(members) == [f"{family}_member_{j}" for j in range(N_MEMBERS)]


@pytest.mark.parametrize("as_path", [False, True])
def test_cluster_file(tmp_path, as_path):
    """
    Clusters can be read from a path as well as from an open file.
    """
    cluster_path = tmp_path / "clusters.tsv"
    cluster_path.write_text("a\ta\na\tb\nc\tc\n")

    if as_path:
        clusters = get_clusters(cluster_path)
    else:
        clusters = get_clusters(cluster_path.open("rb"))

    assert clusters == {"a": ["a", "b"], "c": ["c"]}


@pytest.mark.parametrize(
    ["sequences", "exception"],
    [
        ({}, ValueError),
        ({"with space": "BIQTITE"}, ValueError),
        ({"": "BIQTITE"}, ValueError),
        ({"nucleotide": seq.NucleotideSequence("ACGT")}, TypeError),
    ],
)
def test_invalid_database_sequences(sequences, exception):
    """
    Unusable identifiers and nucleotide sequences are rejected without launching
    a process.
    """
    with pytest.raises(exception):
        create_database_from_sequences(DiamondApp("true"), sequences)


@pytest.mark.parametrize(
    "queries",
    [
        {
            "protein": seq.ProteinSequence("BIQTITE"),
            "nucleotide": seq.NucleotideSequence("ACGT"),
        },
        {"with space": seq.ProteinSequence("BIQTITE")},
        # DIAMOND would not terminate for a query without a complete codon
        {"short": seq.NucleotideSequence("AC")},
    ],
    ids=["mixed_types", "identifier", "no_codon"],
)
def test_invalid_queries(queries):
    """
    Queries that cannot be searched are rejected without launching a process.
    """
    app = DiamondApp("true")
    with pytest.raises(ValueError):
        search_sequences(app, queries, SequenceDatabase(app))


@pytest.mark.parametrize("columns", [[], ["qseqid", "qseqid"]])
def test_invalid_alignment_columns(columns):
    """
    Empty or duplicate table schemas are rejected without launching a process.
    """
    app = DiamondApp("true")
    archive = AlignmentArchive(app, SequenceDatabase(app))
    with pytest.raises(ValueError):
        get_alignment_table(app, archive, columns)
