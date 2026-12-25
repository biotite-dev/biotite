import numpy as np
import pytest
import biotite.application.muscle as muscle
import biotite.sequence as seq
import biotite.sequence.align as align
from biotite.application import VersionError
from tests.util import is_not_installed


def test_align_ungapped():
    """
    Test `align_ungapped()` function via a known test case.
    """
    seq1 = seq.NucleotideSequence("ACCTGA")
    seq2 = seq.NucleotideSequence("ACTGGT")
    matrix = align.SubstitutionMatrix.std_nucleotide_matrix()
    ali = align.align_ungapped(seq1, seq2, matrix)
    assert ali.score == 3
    assert str(ali) == "ACCTGA\nACTGGT"


# [local, gap_penalty, input1, input2, expect]
align_cases = [
    (False,True, -7,      "TATGGGTATCC","TATGTATAA",
        ("TATGGGTATCC\nTATG--TATAA",
         "TATGGGTATCC\nTAT-G-TATAA",
         "TATGGGTATCC\nTAT--GTATAA",)),
    (True, True, -6,      "TATGGGTATCC","TATGTATAA",
        ("TATGGGTAT\nTATG--TAT",
         "TATGGGTAT\nTAT-G-TAT",
         "TATGGGTAT\nTAT--GTAT",)),
    (False,True, (-7,-1), "TACTATGGGTATCC","TCATATGTATAA",
        ("TACTATGGGTATCC\nTCATATG--TATAA",
         "TACTATGGGTATCC\nTCATAT--GTATAA",)),
    (True, True, (-7,-1), "TACTATGGGTATCC","TCATATGTATAA",
        ("TATGGGTAT\nTATG--TAT",
         "TATGGGTAT\nTAT--GTAT",)),
    (False,True, (-7,-1), "T","TTT",
        ("T--\nTTT",
         "--T\nTTT",)),
    (False,True, -7, "TAAAGCGAAAT","TGCGT",
        ("TAAAGCGAAAT\nT---GCG---T")),
    (False,False,-7, "TAAAGCGAAAT","TGCGT",
        ("TAAAGCGAAAT\n---TGCGT---")),
    (False,False,(-2,-1), "GAAAA","TAAAAC",
        ("-GAAAA-\nT-AAAAC",
         "G-AAAA-\n-TAAAAC",)),
]  # fmt: skip


@pytest.mark.parametrize(
    ["local", "term", "gap_penalty", "input1", "input2", "expect"], align_cases
)
def test_align_optimal_simple(local, term, gap_penalty, input1, input2, expect):
    """
    Test `align_optimal()` function using constructed test cases.
    """
    seq1 = seq.NucleotideSequence(input1)
    seq2 = seq.NucleotideSequence(input2)
    matrix = align.SubstitutionMatrix.std_nucleotide_matrix()
    # Test alignment function
    alignments = align.align_optimal(
        seq1, seq2, matrix, gap_penalty=gap_penalty, terminal_penalty=term, local=local
    )

    for ali in alignments:
        assert str(ali) in expect
    # Test if separate score function calculates the same score
    for ali in alignments:
        score = align.score(ali, matrix, gap_penalty=gap_penalty, terminal_penalty=term)
        assert score == ali.score


@pytest.mark.skipif(is_not_installed("muscle"), reason="MUSCLE is not installed")
# Ignore warning about MUSCLE writing no second guide tree
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("gap_penalty", [-10, (-10, -1)])
@pytest.mark.parametrize(
    "seq_indices",
    [(i, j) for i in range(10) for j in range(i + 1)],
    ids=lambda indices: f"{indices[0]}-{indices[1]}",
)
def test_align_optimal_complex(sequences, gap_penalty, seq_indices):
    """
    Test `align_optimal()` function using real world sequences,
    compared to the output of MUSCLE.
    """
    matrix = align.SubstitutionMatrix.std_protein_matrix()
    index1, index2 = seq_indices
    seq1 = sequences[index1]
    seq2 = sequences[index2]
    test_alignment = align.align_optimal(
        seq1, seq2, matrix, gap_penalty=gap_penalty, terminal_penalty=True, max_number=1
    )[0]

    try:
        ref_alignment = (
            muscle.Muscle3App()
            .run([seq1, seq2], matrix=matrix, gap_penalty=gap_penalty)
            .result()
            .alignment
        )
    except VersionError:
        pytest.skip("Invalid Muscle software version")

    # Check whether the score of the optimal alignments is the same as
    # or higher than the MUSCLE alignment
    # Direct alignment comparison is not feasible,
    # since the treatment of terminal gaps is different in MUSCLE
    test_score = align.score(test_alignment, matrix, gap_penalty, terminal_penalty=True)
    ref_score = align.score(ref_alignment, matrix, gap_penalty, terminal_penalty=True)
    try:
        assert test_score >= ref_score
    except AssertionError:
        print("Alignment:")
        print()
        print(test_alignment)
        print("\n")
        print("Reference alignment:")
        print()
        print(ref_alignment)
        raise


@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("term", [True, False])
@pytest.mark.parametrize("gap_penalty", [-1, -2, -3, -5, -8, -10, -15])
@pytest.mark.parametrize("seed", range(10))
def test_affine_gap_penalty(local, term, gap_penalty, seed):
    """
    Expect the same alignment results for a linear gap penalty and an
    affine gap penalty with the same gap open and extension penalty.
    """
    LENGTH_RANGE = (10, 100)
    MAX_NUMBER = 1000

    rng = np.random.default_rng(seed)
    sequences = []
    for _ in range(2):
        sequence = seq.NucleotideSequence()
        length = rng.integers(*LENGTH_RANGE)
        sequence.code = rng.integers(len(sequence.alphabet), size=length)
        sequences.append(sequence)

    matrix = align.SubstitutionMatrix.std_nucleotide_matrix()

    ref_alignments = align.align_optimal(
        *sequences, matrix, gap_penalty, term, local, MAX_NUMBER
    )

    test_alignments = align.align_optimal(
        *sequences, matrix, (gap_penalty, gap_penalty), term, local, MAX_NUMBER
    )

    assert test_alignments[0].score == ref_alignments[0].score
    assert len(test_alignments) == len(ref_alignments)
    # We can only expect to get the same alignments in the test and
    # reference, if we get all optimal alignments
    if len(test_alignments) < MAX_NUMBER:
        for alignment in test_alignments:
            try:
                assert alignment in ref_alignments
            except:
                print("Test alignment:")
                print(alignment)
                print()
                print("First reference alignment")
                print(ref_alignments[0])
                raise


@pytest.mark.parametrize("gap_penalty", [-10, (-10, -1)])
@pytest.mark.parametrize("term", [False, True])
@pytest.mark.parametrize(
    "seq_indices",
    [(i, j) for i in range(10) for j in range(i + 1)],
    ids=lambda indices: f"{indices[0]}-{indices[1]}",
)
def test_scoring_terminal_penalty(sequences, gap_penalty, term, seq_indices):
    """
    The result of the :func:`score()` function should be equal to the
    score calculated in :func:`align_optimal()`.

    The general score consistency is already covered by the common
    :func:`test_align.test_scoring`; this variant additionally exercises
    ``terminal_penalty``, which only :func:`align_optimal()` supports.
    """
    matrix = align.SubstitutionMatrix.std_protein_matrix()
    index1, index2 = seq_indices
    seq1 = sequences[index1]
    seq2 = sequences[index2]
    alignment = align.align_optimal(
        seq1, seq2, matrix, gap_penalty=gap_penalty, terminal_penalty=term, max_number=1
    )[0]
    try:
        assert align.score(alignment, matrix, gap_penalty, term) == alignment.score
    except AssertionError:
        print(alignment)
        raise


def test_affine_adjacent_opposing_gaps():
    """
    Regression test for issue #1242: affine gap alignment must allow direct
    transitions between a gap in sequence 1 and a gap in sequence 2 when two
    opposing gaps score better than aligning severe mismatches.
    """
    seq1 = seq.ProteinSequence("CCCCC" + "W" * 10 + "CCCCC")
    seq2 = seq.ProteinSequence("CCCCC" + "P" * 10 + "CCCCC")
    matrix = align.SubstitutionMatrix.std_protein_matrix()
    gap_penalty = (-10, -1)

    expected = {
        "CCCCCWWWWWWWWWW----------CCCCC\nCCCCC----------PPPPPPPPPPCCCCC",
        "CCCCC----------WWWWWWWWWWCCCCC\nCCCCCPPPPPPPPPP----------CCCCC",
    }
    for local in (False, True):
        alignments = align.align_optimal(
            seq1, seq2, matrix, gap_penalty=gap_penalty, local=local
        )
        assert {str(ali) for ali in alignments} == expected
        assert all(ali.score == 52 for ali in alignments)
        assert all(align.score(ali, matrix, gap_penalty) == 52 for ali in alignments)
        assert (
            align.align_optimal(
                seq1,
                seq2,
                matrix,
                gap_penalty=gap_penalty,
                local=local,
                score_only=True,
            )
            == 52
        )

    banded = align.align_banded(seq1, seq2, (-10, 10), matrix, gap_penalty=gap_penalty)
    assert {str(ali) for ali in banded} == expected
    assert (
        align.align_banded(
            seq1,
            seq2,
            (-10, 10),
            matrix,
            gap_penalty=gap_penalty,
            score_only=True,
        )
        == 52
    )

    local_gapped = align.align_local_gapped(
        seq1,
        seq2,
        (0, 0),
        100,
        matrix,
        gap_penalty=gap_penalty,
        max_number=10,
    )
    assert {str(ali) for ali in local_gapped} == expected
    assert (
        align.align_local_gapped(
            seq1,
            seq2,
            (0, 0),
            100,
            matrix,
            gap_penalty=gap_penalty,
            score_only=True,
        )
        == 52
    )
