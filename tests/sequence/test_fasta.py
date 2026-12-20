import io
import numpy as np
import pytest
import biotite
import biotite.sequence as seq
import biotite.sequence.io.fasta as fasta
from tests.util import data_dir


@pytest.mark.parametrize("chars_per_line", [None, 80])
@pytest.mark.parametrize("empty_sequence", ["", "   "])
def test_reject_empty_sequence(chars_per_line, empty_sequence):
    file = fasta.FastaFile(chars_per_line)
    file["existing"] = "ACGT"
    with pytest.raises(ValueError, match="Sequence must not be empty"):
        file["empty"] = empty_sequence
    with pytest.raises(ValueError, match="Sequence must not be empty"):
        file["existing"] = empty_sequence
    assert dict(file.items()) == {"existing": "ACGT"}

    stream = io.StringIO()
    with pytest.raises(ValueError, match="Sequence must not be empty"):
        fasta.FastaFile.write_iter(
            stream, [("empty", empty_sequence)], chars_per_line
        )
    assert stream.getvalue() == ""


def test_access_low_level():
    path = data_dir("sequence") / "nuc.fasta"
    file = fasta.FastaFile.read(path)
    assert file["dna sequence"] == "ACGCTACGT"
    assert file["another dna sequence"] == "A"
    assert file["third dna sequence"] == "ACGT"
    assert dict(file.items()) == {
        "dna sequence": "ACGCTACGT",
        "another dna sequence": "A",
        "third dna sequence": "ACGT",
        "rna sequence": "ACGU",
        "ambiguous rna sequence": "ACGUNN",
    }
    file["another dna sequence"] = "AA"
    del file["dna sequence"]
    file["yet another sequence"] = "ACGT"
    assert dict(file.items()) == {
        "another dna sequence": "AA",
        "third dna sequence": "ACGT",
        "rna sequence": "ACGU",
        "ambiguous rna sequence": "ACGUNN",
        "yet another sequence": "ACGT",
    }


@pytest.mark.parametrize("seq_type", (None, seq.NucleotideSequence))
def test_access_high_level(seq_type):
    path = data_dir("sequence") / "nuc.fasta"
    file = fasta.FastaFile.read(path)
    sequences = fasta.get_sequences(file, seq_type=seq_type)
    assert sequences == {
        "dna sequence": seq.NucleotideSequence("ACGCTACGT", False),
        "another dna sequence": seq.NucleotideSequence("A", False),
        "third dna sequence": seq.NucleotideSequence("ACGT", False),
        "rna sequence": seq.NucleotideSequence("ACGT", False),
        "ambiguous rna sequence": seq.NucleotideSequence("ACGTNN", True),
    }


@pytest.mark.parametrize(
    "seq_type", (None, seq.NucleotideSequence, seq.ProteinSequence)
)
def test_sequence_conversion_ambiguous(seq_type):
    path = data_dir("sequence") / "nuc.fasta"
    file = fasta.FastaFile.read(path)
    sequence = "ACGCTACGT"

    if seq_type is None:
        # By default a nucleotide sequence is guessed
        assert seq.NucleotideSequence(sequence) == fasta.get_sequence(
            file, seq_type=None
        )
    else:
        assert seq_type(sequence) == fasta.get_sequence(file, seq_type=seq_type)

    seq_dict = fasta.get_sequences(file)
    file2 = fasta.FastaFile()
    fasta.set_sequences(file2, seq_dict)
    seq_dict2 = fasta.get_sequences(file2, seq_type=seq_type)

    if seq_type == seq.ProteinSequence:
        # Cannot compare dicts directly as a nucleotide sequence is automatically
        #  guessed
        assert seq_dict != seq_dict2
        for seq1, seq2 in zip(seq_dict.values(), seq_dict2.values()):
            assert str(seq1) == str(seq2)
    else:
        assert seq_dict == seq_dict2

    if seq_type is not None:
        sequence = "AACCTTGG"
        file3 = fasta.FastaFile()
        fasta.set_sequence(file3, seq_type(sequence))
        assert file3["sequence"] == sequence


@pytest.mark.parametrize(
    "seq_type", (None, seq.NucleotideSequence, seq.ProteinSequence)
)
def test_sequence_conversion_protein(seq_type):
    path = data_dir("sequence") / "prot.fasta"
    file4 = fasta.FastaFile.read(path)

    if seq_type != seq.NucleotideSequence:
        # Expect a warning for selenocysteine conversion
        with pytest.warns(UserWarning):
            assert seq.ProteinSequence("YAHCGFRTGS") == fasta.get_sequence(
                file4, seq_type=seq_type
            )
    else:
        # Manually forcing a NucleotideSequence should raise an error
        with pytest.raises(seq.AlphabetError):
            fasta.get_sequence(file4, seq_type=seq_type)


@pytest.mark.parametrize(
    "seq_type", (None, seq.NucleotideSequence, seq.ProteinSequence)
)
def test_sequence_conversion_invalid(seq_type):
    path = data_dir("sequence") / "invalid.fasta"
    file = fasta.FastaFile.read(path)
    with pytest.raises(ValueError):
        seq.NucleotideSequence(fasta.get_sequence(file), seq_type=seq_type)


def test_rna_conversion():
    sequence = seq.NucleotideSequence("ACGT")
    fasta_file = fasta.FastaFile()
    fasta.set_sequence(fasta_file, sequence, "seq1", as_rna=False)
    fasta.set_sequence(fasta_file, sequence, "seq2", as_rna=True)
    assert fasta_file["seq1"] == "ACGT"
    assert fasta_file["seq2"] == "ACGU"


def test_alignment_conversion():
    path = data_dir("sequence") / "alignment.fasta"
    file = fasta.FastaFile.read(path)
    alignment = fasta.get_alignment(file)
    assert str(alignment) == (
        "ADTRCGTARDCGTR-DRTCGRAGD\n"
        "ADTRCGT---CGTRADRTCGRAGD\n"
        "ADTRCGTARDCGTRADR--GRAGD"
    )  # fmt: skip

    file2 = fasta.FastaFile()
    fasta.set_alignment(file2, alignment, seq_names=["seq1", "seq2", "seq3"])
    alignment2 = fasta.get_alignment(file2)
    assert str(alignment) == str(alignment2)


def test_a3m_alignment_conversion():
    """
    Check if reading alignments from file and writing them again gives the same file
    content.
    """
    a3m_file = fasta.FastaFile.read(data_dir("sequence") / "1a00_A_uniref90.a3m")
    ref_content = a3m_file.lines

    labels = list(a3m_file.keys())
    alignments = fasta.get_a3m_alignments(a3m_file)

    a3m_file = fasta.FastaFile()
    fasta.set_a3m_alignments(a3m_file, alignments, labels[0], labels[1:])
    test_content = a3m_file.lines
    assert test_content == ref_content


@pytest.mark.parametrize(
    "file_name",
    sorted(data_dir("sequence").glob("*.fasta")),
    ids=lambda path: path.name,
)
def test_read_iter(file_name):
    ref_dict = dict(fasta.FastaFile.read(file_name).items())

    test_dict = dict(fasta.FastaFile.read_iter(file_name))

    assert test_dict == ref_dict


@pytest.mark.parametrize("chars_per_line", [None, 80, 200])
@pytest.mark.parametrize("n_sequences", [1, 10])
def test_write_iter(chars_per_line, n_sequences):
    """
    Test whether :class:`FastaFile.write()` and
    :class:`FastaFile.write_iter()` produce the same output file for
    random sequences.
    """
    LENGTH_RANGE = (50, 150)

    # Generate random sequences and scores
    rng = np.random.default_rng(0)
    sequences = []
    for i in range(n_sequences):
        seq_length = rng.integers(*LENGTH_RANGE)
        code = rng.integers(
            len(seq.NucleotideSequence.alphabet_unambiguous), size=seq_length
        )
        sequence = seq.NucleotideSequence()
        sequence.code = code
        sequences.append(sequence)

    fasta_file = fasta.FastaFile(chars_per_line)
    for i, sequence in enumerate(sequences):
        header = f"seq_{i}"
        fasta_file[header] = str(sequence)
    ref_file = io.StringIO()
    fasta_file.write(ref_file)

    test_file = io.StringIO()
    fasta.FastaFile.write_iter(
        test_file,
        ((f"seq_{i}", str(sequence)) for i, sequence in enumerate(sequences)),
        chars_per_line,
    )

    assert test_file.getvalue() == ref_file.getvalue()


@pytest.mark.parametrize(
    ["original_headers", "deduplicated_headers", "has_duplicates"],
    [
        (["A", "B", "C"], ["A", "B", "C"], False),
        (["A", "A", "A"], ["A", "A_1", "A_2"], True),
        (["A", "B", "A"], ["A", "B", "A_1"], True),
        (["A", "A", "A_1"], ["A", "A_1", "A_1_1"], True),
        (["A", "A_1", "A"], ["A", "A_1", "A_2"], True),
        (
            ["A", "A", "A_3", "A", "A", "A_1", "A_1"],
            ["A", "A_1", "A_3", "A_2", "A_4", "A_1_1", "A_1_2"],
            True,
        ),
    ],
)
@pytest.mark.parametrize("allow_duplicates", [False, True])
def test_duplicate_headers(
    allow_duplicates, original_headers, deduplicated_headers, has_duplicates
):
    """
    Check that reading a file with duplicate headers either raises an
    exception or appends ``_<number>`` suffixes to the duplicates,
    depending on `allow_duplicates`.
    """
    file = io.StringIO("".join(f">{header}\nSEQ\n" for header in original_headers))

    if allow_duplicates:
        fasta_file = fasta.FastaFile.read(file, allow_duplicates=True)
        assert list(fasta_file.keys()) == deduplicated_headers
    elif has_duplicates:
        with pytest.raises(biotite.InvalidFileError, match="Duplicate header"):
            fasta.FastaFile.read(file)
    else:
        fasta_file = fasta.FastaFile.read(file)
        assert list(fasta_file.keys()) == deduplicated_headers
