import numpy as np
import pytest
import biotite.sequence as seq
import biotite.sequence.align as align
import biotite.structure.alphabet as strucalph


@pytest.mark.parametrize(
    "db_entry",
    [
        entry
        for entry in align.SubstitutionMatrix.list_db()
        if entry not in ["NUC", "3Di", "PB", "CLESUM"]
        and not entry.startswith("RIBOSUM")
    ],
)
@pytest.mark.parametrize(
    ["ambiguous_symbol", "member_symbols"],
    [("B", ["D", "N"]), ("Z", ["E", "Q"]), ("J", ["I", "L"])],
)
def test_protein_matrices(db_entry, ambiguous_symbol, member_symbols):
    """
    Test for exceptions when reading matrix files.
    Furthermore, check that the scores of ambiguous amino acids against the
    standard amino acids lie between the scores of the amino acids they
    represent.
    """
    alph = seq.ProteinSequence.alphabet_ambiguous
    matrix = align.SubstitutionMatrix(alph, alph, db_entry)

    scores = matrix.score_matrix()
    standard = alph.encode_multiple(list("ACDEFGHIKLMNPQRSTVWY"))
    ambiguous_scores = scores[alph.encode(ambiguous_symbol), standard]
    member_scores = scores[alph.encode_multiple(member_symbols)][:, standard]
    assert np.all(ambiguous_scores >= np.min(member_scores, axis=0))
    assert np.all(ambiguous_scores <= np.max(member_scores, axis=0))


@pytest.mark.parametrize(
    "db_entry",
    [
        entry
        for entry in align.SubstitutionMatrix.list_db()
        if entry == "NUC" or entry.startswith("RIBOSUM")
    ],
)
@pytest.mark.parametrize(
    ["ambiguous_symbol", "member_symbols"],
    [
        ("R", ["A", "G"]),
        ("Y", ["C", "T"]),
        ("W", ["A", "T"]),
        ("S", ["C", "G"]),
        ("M", ["A", "C"]),
        ("K", ["G", "T"]),
        ("H", ["A", "C", "T"]),
        ("B", ["C", "G", "T"]),
        ("V", ["A", "C", "G"]),
        ("D", ["A", "G", "T"]),
        ("N", ["A", "C", "G", "T"]),
    ],
)
def test_nucleotide_matrices(db_entry, ambiguous_symbol, member_symbols):
    """
    Test for exceptions when reading matrix files.
    Furthermore, check that the scores of ambiguous nucleotides against the
    standard nucleotides lie between the scores of the nucleotides they
    represent.
    """
    alph = seq.NucleotideSequence.alphabet_ambiguous
    matrix = align.SubstitutionMatrix(alph, alph, db_entry)

    scores = matrix.score_matrix()
    standard = alph.encode_multiple(list("ACGT"))
    ambiguous_scores = scores[alph.encode(ambiguous_symbol), standard]
    member_scores = scores[alph.encode_multiple(member_symbols)][:, standard]
    assert np.all(ambiguous_scores >= np.min(member_scores, axis=0))
    assert np.all(ambiguous_scores <= np.max(member_scores, axis=0))


@pytest.mark.parametrize(
    ["matrix_name", "alphabet"],
    [
        ("3Di", strucalph.I3DSequence.alphabet),
        ("PB", strucalph.ProteinBlocksSequence.alphabet),
        ("CLESUM", strucalph.ClepapsSequence.alphabet),
    ],
)
def test_structural_alphabet_matrices(matrix_name, alphabet):
    """
    Test for exceptions when reading structural alphabet matrix files.
    """
    align.SubstitutionMatrix(alphabet, alphabet, matrix_name)


@pytest.mark.parametrize(
    "method_name",
    [
        "std_protein_matrix",
        "std_nucleotide_matrix",
        "std_3di_matrix",
        "std_protein_blocks_matrix",
        "std_clepaps_matrix",
    ],
)
def test_default_matrices(method_name):
    """
    Test for exceptions when using the static methods for getting default matrices.
    """
    matrix = getattr(align.SubstitutionMatrix, method_name)()
    assert isinstance(matrix, align.SubstitutionMatrix)


def test_matrix_str():
    """
    Test conversion of substitution matrix to string via a small
    constructed test case.
    """
    alph1 = seq.Alphabet("abc")
    alph2 = seq.Alphabet("def")
    score_matrix = np.arange(9).reshape((3, 3))
    matrix = align.SubstitutionMatrix(alph1, alph2, score_matrix)
    assert str(matrix) == "\n".join(
        ["    d   e   f",
         "a   0   1   2",
         "b   3   4   5",
         "c   6   7   8"]
    )  # fmt: skip


@pytest.mark.parametrize("seed", range(10))
def test_as_positional(seed):
    """
    Check if the score from a positional substitution matrix for symbols from
    positional sequences is equal to the score from the original matrix for the
    corresponding symbols from the original sequences.
    """
    MAX_SEQ_LENGTH = 10

    rng = np.random.default_rng(seed)
    matrix = align.SubstitutionMatrix.std_protein_matrix()
    sequences = []
    for _ in range(2):
        seq_length = rng.integers(1, MAX_SEQ_LENGTH)
        sequence = seq.ProteinSequence()
        sequence.code = rng.integers(0, len(sequence.alphabet), size=seq_length)
        sequences.append(sequence)
    pos_matrix, *pos_sequences = matrix.as_positional(*sequences)

    # Sanity check if the positional sequences do correspond to the original sequences
    for i in range(2):
        assert str(pos_sequences[i]) == str(sequences[i])
    for i in range(len(sequences[0])):
        for j in range(len(sequences[1])):
            ref_score = matrix.get_score(sequences[0][i], sequences[1][j])
            test_score = pos_matrix.get_score(pos_sequences[0][i], pos_sequences[1][j])
            assert test_score == ref_score
