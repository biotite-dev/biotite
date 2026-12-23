import io
from tempfile import TemporaryFile
import numpy as np
import pytest
import biotite.sequence as seq
import biotite.sequence.io.genbank as gb
from tests.util import data_dir


@pytest.mark.parametrize(
    "path",
    sorted(data_dir("sequence").glob("*.gb"))
    + sorted(data_dir("sequence").glob("[!multifile]*.gp")),
    ids=lambda path: path.name,
)
def test_contiguous_field_pos(path):
    """
    Check whether the internal index of a GenBankFile is contiguous
    """
    gb_file = gb.GenBankFile.read(path)
    assert gb_file._field_pos[0][0] == 0
    for i in range(1, len(gb_file._field_pos)):
        start, _, _ = gb_file._field_pos[i]
        _, stop, _ = gb_file._field_pos[i - 1]
        assert start == stop


def test_file_access():
    """
    Test getting, setting, deleting and inserting fields in a GenBank
    file.
    """
    gb_file = gb.GenBankFile()
    gb_file.append(
        gb.GenBankRecord("SOMEFIELD", ["Some content", "some other content"])
    )
    gb_file.insert(0, gb.GenBankRecord("OTHERFIELD", ["Additional content"]))
    assert gb_file[1] == gb.GenBankRecord(
        "SOMEFIELD", ["Some content", "some other content"], {}
    )
    gb_file[1] = gb.GenBankRecord(
        "NEWFIELD", ["Extra content"], {"SUBFIELD": ["L 1", "L 2"]}
    )
    gb_file.append(gb.GenBankRecord("THIRDFIELD", ["Supplementary content"]))
    assert len(gb_file) == 3
    assert gb_file[0] == gb.GenBankRecord("OTHERFIELD", ["Additional content"], {})
    del gb_file[0]
    assert gb_file[0] == gb.GenBankRecord(
        "NEWFIELD", ["Extra content"], {"SUBFIELD": ["L 1", "L 2"]}
    )
    del gb_file[0]
    assert gb_file[0] == gb.GenBankRecord("THIRDFIELD", ["Supplementary content"], {})
    del gb_file[0]
    assert len(gb_file) == 0
    with pytest.raises(TypeError):
        # Only records are accepted
        gb_file.append(("SOMEFIELD", ["Some content"], {}))


@pytest.mark.parametrize(
    "path",
    sorted(data_dir("sequence").glob("*.gb"))
    + sorted(data_dir("sequence").glob("[!multifile]*.gp")),
    ids=lambda path: path.name,
)
def test_conversion_lowlevel(path):
    """
    Test whether the low-level GenBank interface can properly read
    a GenBank file and write a file, without data changing.
    """
    gb_file = gb.GenBankFile.read(path)
    ref_parsed_fields = [field for field in gb_file]

    gb_file = gb.GenBankFile()
    for record in ref_parsed_fields:
        gb_file.append(record)
    temp = TemporaryFile("w+")
    gb_file.write(temp)

    temp.seek(0)
    gb_file = gb.GenBankFile.read(temp)
    temp.close()
    test_parsed_fields = [field for field in gb_file]
    assert test_parsed_fields == ref_parsed_fields


@pytest.mark.parametrize(
    "path",
    sorted(data_dir("sequence").glob("*.gb"))
    + sorted(data_dir("sequence").glob("[!multifile]*.gp")),
    ids=lambda path: path.name,
)
def test_conversion_highlevel(path):
    """
    Test whether the high-level GenBank interface can properly read
    the locus, annotation and sequence from a GenBank file and write
    these properties to a file, without data changing.
    """
    suffix = path.suffix[1:]
    gb_file = gb.GenBankFile.read(path)
    ref_locus = gb.get_locus(gb_file)
    ref_annot_seq = gb.get_annotated_sequence(gb_file, format=suffix)

    gb_file = gb.GenBankFile()
    gb.set_locus(gb_file, ref_locus)
    gb.set_annotated_sequence(gb_file, ref_annot_seq)
    temp = TemporaryFile("w+")
    gb_file.write(temp)

    temp.seek(0)
    gb_file = gb.GenBankFile.read(temp)
    temp.close()
    test_locus = gb.get_locus(gb_file)
    test_annot_seq = gb.get_annotated_sequence(gb_file, format=suffix)
    assert test_locus == ref_locus
    assert test_annot_seq.sequence == ref_annot_seq.sequence
    assert test_annot_seq.annotation == ref_annot_seq.annotation
    assert test_annot_seq.sequence_start == ref_annot_seq.sequence_start


def test_genbank_utility_gb():
    """
    Check whether the high-level utility functions return the expected
    content of a known GenBank file.
    """
    gb_file = gb.GenBankFile.read(data_dir("sequence") / "ec_bl21.gb")
    assert gb.get_locus(gb_file) == gb.GenBankLocus(
        "CP001509",
        4558953,
        "DNA",
        True,
        "BCT",
        "16-FEB-2017",
    )
    assert gb.get_definition(gb_file) == (
        "Escherichia coli BL21(DE3), complete genome."
    )
    assert gb.get_version(gb_file) == "CP001509.3"
    assert gb.get_gi(gb_file) == 296142109
    assert gb.get_db_link(gb_file) == {
        "BioProject": "PRJNA20713",
        "BioSample": "SAMN02603478",
    }
    annotation = gb.get_annotation(gb_file, include_only=["CDS"])
    feature = seq.Feature(
        "CDS",
        [seq.Location(5681, 6457, seq.Location.Strand.REVERSE)],
        {"gene": "yaaA", "transl_table": "11"},
    )
    in_annotation = False
    for f in annotation:
        if (
            f.key == feature.key
            and f.locs == feature.locs
            and all([(key, val in f.qual.items()) for key, val in feature.qual.items()])
        ):
            in_annotation = True
    assert in_annotation
    assert len(gb.get_sequence(gb_file, format="gb")) == 4558953


def test_db_link_continuation_lines():
    """
    A long list of IDs in the *DBLINK* field is wrapped into multiple lines.
    Check whether such continuation lines are appended to the value of the
    preceding database, based on an excerpt of the entry ``GBYX00000000``.
    """
    content = (
        "LOCUS       GBYX01000000          478065 rc    RNA     linear   TSA 02-DEC-2015\n"
        "DBLINK      BioProject: PRJNA266248\n"
        "            BioSample: SAMN03160514, SAMN03160515, SAMN03160538, SAMN03160543,\n"
        "            SAMN03160544, SAMN03160545, SAMN03160546\n"
        "            Sequence Read Archive: SRR1639275, SRR1640127, SRR1640137,\n"
        "            SRR1640160, SRR1640171, SRR1640200, SRR1640216, SRR1640219\n"
        "KEYWORDS    TSA; Transcriptome Shotgun Assembly.\n"
        "//\n"
    )
    gb_file = gb.GenBankFile.read(io.StringIO(content))

    assert gb.get_db_link(gb_file) == {
        "BioProject": "PRJNA266248",
        "BioSample": (
            "SAMN03160514, SAMN03160515, SAMN03160538, SAMN03160543, "
            "SAMN03160544, SAMN03160545, SAMN03160546"
        ),
        "Sequence Read Archive": (
            "SRR1639275, SRR1640127, SRR1640137, "
            "SRR1640160, SRR1640171, SRR1640200, SRR1640216, SRR1640219"
        ),
    }


def test_genbank_utility_gp():
    """
    Check whether the high-level utility functions return the expected
    content of a known GenPept file.
    """
    gp_file = gb.GenBankFile.read(data_dir("sequence") / "bt_lysozyme.gp")
    # [print(e) for e in gp_file._field_pos]
    assert gb.get_locus(gp_file) == gb.GenBankLocus(
        "AAC37312", 147, None, False, "MAM", "27-APR-1993"
    )
    assert gb.get_definition(gp_file) == "lysozyme [Bos taurus]."
    assert gb.get_version(gp_file) == "AAC37312.1"
    assert gb.get_gi(gp_file) == 163334
    annotation = gb.get_annotation(gp_file)
    feature = seq.Feature(
        "Site",
        [
            seq.Location(start, stop)
            for start, stop in zip(
                [52, 55, 62, 76, 78, 81, 117, 120, 125],
                [53, 55, 62, 76, 78, 81, 117, 120, 126],
            )
        ],
        {"note": "lysozyme catalytic cleft [active]", "site_type": "active"},
    )
    in_annotation = False
    for f in annotation:
        if (
            f.key == feature.key
            and f.locs == feature.locs
            and all([(key, val in f.qual.items()) for key, val in feature.qual.items()])
        ):
            in_annotation = True
    assert in_annotation
    assert len(gb.get_sequence(gp_file, format="gp")) == 147


def test_multi_file():
    multi_file = gb.MultiFile.read(data_dir("sequence") / "multifile.gp")
    accessions = [gb.get_accession(f) for f in multi_file]
    assert accessions == ["1L2Y_A", "3O5R_A", "5UGO_A"]


@pytest.mark.parametrize(
    ["locus_content", "expected_result"],
    [
        (
            "AJ311647LOOOOOOOOOOOOOOOOOOOOOOOOOONGID                1224 bp    DNA     linear   VRT 14-NOV-2006",
            gb.GenBankLocus(
                "AJ311647LOOOOOOOOOOOOOOOOOOOOOOOOOONGID",
                1224,
                "DNA",
                False,
                "VRT",
                "14-NOV-2006",
            ),
        ),
        (
            "SCU49845     5028 bp    DNA             PLN       21-JUN-1999",
            gb.GenBankLocus("SCU49845", 5028, "DNA", False, "PLN", "21-JUN-1999"),
        ),
        (
            "123MissingMolTypeAndCircular     5028 bp                 PLN       21-JUN-1999",
            gb.GenBankLocus(
                "123MissingMolTypeAndCircular", 5028, None, False, "PLN", "21-JUN-1999"
            ),
        ),
    ],
)
def test_parse_locus(locus_content, expected_result):
    gb_file = gb.GenBankFile()
    gb_file.append(gb.GenBankRecord("LOCUS", [locus_content]))
    assert gb.get_locus(gb_file) == expected_result


def _random_qualifier_value(seed):
    """
    Create a random qualifier value that is rich in characters with a special
    meaning in the feature table.
    """
    rng = np.random.default_rng(seed)
    return "".join(rng.choice(list('ab"/= '), size=rng.integers(1, 30))).strip()


@pytest.mark.parametrize(
    "qual",
    [
        {"note": 'the "abc" gene'},
        {"note": '"quoted from start to end"'},
        {"note": '"'},
        {"note": '""'},
        {"note": ""},
        {"note": 'first "value"\nsecond "value"'},
        {"note": 'not a /gene="abc" qualifier'},
        {"pseudo": None, "note": 'the "abc" gene', "gene": "abc"},
        {"translation": "MATLTAKNLAKAYKGRRVVEDVSLTVNSGEIVGLLGPNGAGKTT"},
    ]
    + [{"note": _random_qualifier_value(seed)} for seed in range(20)],
)
def test_qualifier_roundtrip(qual):
    """
    Writing an annotation into a GenBank file and reading it again should
    restore the original qualifiers, including values that require escaping.
    """
    ref_annotation = seq.Annotation(
        [seq.Feature("CDS", [seq.Location(1, 10)], qual)],
    )

    gb_file = gb.GenBankFile()
    gb.set_annotation(gb_file, ref_annotation)
    temp = io.StringIO()
    gb_file.write(temp)
    temp.seek(0)
    test_annotation = gb.get_annotation(gb.GenBankFile.read(temp))

    assert test_annotation == ref_annotation


@pytest.mark.parametrize(
    ["qualifier_lines", "expected_qual"],
    [
        # Escaped quotes
        (['/note="the ""abc"" gene"'], {"note": 'the "abc" gene'}),
        (['/note="""abc"""'], {"note": '"abc"'}),
        (['/note=""""'], {"note": '"'}),
        # Escaped quotes in a value spanning multiple lines
        (['/note="the ""abc""', 'gene ""def"""'], {"note": 'the "abc" gene "def"'}),
        # Escaped quotes in combination with other qualifiers
        (
            ["/pseudo", '/note="the ""abc"" gene"', '/gene="abc"', "/codon_start=1"],
            {
                "pseudo": None,
                "note": 'the "abc" gene',
                "gene": "abc",
                "codon_start": "1",
            },
        ),
        # Qualifier-like text within a value
        (
            ['/note="not a /gene=""abc"" qualifier"'],
            {"note": 'not a /gene="abc" qualifier'},
        ),
        # Line breaks in free text represent spaces...
        (['/note="some free', 'text"'], {"note": "some free text"}),
        # ...but not in amino acid sequences
        (
            [
                '/translation="MATLTAKNLAKAYKGRRVVEDVSLTVNSGEIVGLLGPNGAGKTT',
                "TFYMVVGIVPRDAGNIIIDDDDISLLPLHARARRGIGYLPQEASIFRRLSVYDNLMAV",
                'KLA"',
            ],
            {
                "translation": "MATLTAKNLAKAYKGRRVVEDVSLTVNSGEIVGLLGPNGAGKTT"
                "TFYMVVGIVPRDAGNIIIDDDDISLLPLHARARRGIGYLPQEASIFRRLSVYDNLMAV"
                "KLA"
            },
        ),
    ],
)
def test_parse_qualifiers(qualifier_lines, expected_qual):
    """
    Check whether qualifiers in the content of a GenBank file are parsed into
    the expected qualifier values.
    """
    content = (
        "LOCUS       X                         10 bp    DNA     linear   BCT 01-JAN-2000\n"
        "FEATURES             Location/Qualifiers\n"
        "     CDS             1..10\n"
        + "".join(" " * 21 + line + "\n" for line in qualifier_lines)
        + "ORIGIN\n"
        "        1 acgtacgtac\n"
        "//\n"
    )
    gb_file = gb.GenBankFile.read(io.StringIO(content))

    annotation = gb.get_annotation(gb_file)

    assert list(annotation) == [
        seq.Feature("CDS", [seq.Location(1, 10)], expected_qual)
    ]
