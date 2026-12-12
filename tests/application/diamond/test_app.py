import gc
from pathlib import Path
import numpy as np
import pytest
import biotite.application.diamond.app as app_module
import biotite.application.mmseqs as mmseqs
from biotite.application.diamond import (
    AlignmentArchive,
    DiamondApp,
    OutputFormat,
    Sensitivity,
    SequenceDatabase,
    create_database_from_sequences,
    get_sequences_from_database,
)

COLUMNS = ["qseqid", "sseqid", "pident", "evalue", "bitscore", "cigar", "qlen"]


@pytest.fixture
def sequences():
    """
    Two families of two similar protein sequences each.
    """
    return {
        "first": "MDKKYSIGLDIGTNSVGWAVITDEYKVPSKKFKVLGNTDRHSIKKNLIGALLF",
        "second": "MDKKYSIGLDIGTNSVGWAVITDEYKVPSKKFKVLGNTDRHSIKKNLIGALLW",
        "third": "RICYLQEIFSNEMAKVDDSFFHRLEESFLVEEDKKHERHPIFGNIVDEVAYHE",
        "fourth": "RICYLQEIFSNEMAKVDDSFFHRLEESFLVEEDKKHERHPIFGNIVDEVAYHW",
    }


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("output_format", [OutputFormat.BLAST_TABLE, OutputFormat.JSON])
def test_output_columns(seed, output_format):
    """
    Each selected column becomes a separate value of the ``--outfmt`` option.
    """
    rng = np.random.default_rng(seed)
    columns = list(rng.permutation(COLUMNS)[: int(rng.integers(1, len(COLUMNS)))])
    app = DiamondApp("true")
    archive = AlignmentArchive(app, SequenceDatabase(app))

    future = app.view(archive, "output.tsv", output_format, columns)

    start = future.command.split().index("--outfmt")
    values = future.command.split()[start + 1 : start + 2 + len(columns)]
    assert values == [str(int(output_format)), *columns]
    future.result()


@pytest.mark.parametrize(
    ["output_format", "columns"],
    [
        (OutputFormat.BLAST_TABLE, []),
        (OutputFormat.BLAST_TABLE, ["qseqid", "qseqid"]),
        (OutputFormat.SAM, ["qseqid"]),
    ],
)
def test_invalid_output_columns(output_format, columns):
    """
    Empty or duplicate columns and columns for a format without customizable
    columns are rejected without launching a process.
    """
    app = DiamondApp("true")
    archive = AlignmentArchive(app, SequenceDatabase(app))
    with pytest.raises(ValueError):
        app.view(archive, output_format=output_format, columns=columns)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("command", ["blastp", "blastx", "cluster", "cluster_linear"])
def test_gap_penalty(command, seed, affine):
    """
    Biotite gap penalties are converted into the *BLAST* convention, where
    opening a gap already includes the penalty for its first symbol.
    """
    rng = np.random.default_rng(seed)
    gap_open = -int(rng.integers(5, 20))
    gap_extend = -int(rng.integers(1, 5))
    app = DiamondApp("true")
    database = SequenceDatabase(app)
    inputs = [database] if command.startswith("cluster") else ["query.fasta", database]

    future = getattr(app, command)(
        *inputs, gap_penalty=(gap_open, gap_extend) if affine else gap_open
    )

    if affine:
        assert f"--gapopen {gap_extend - gap_open} " in future.command + " "
        assert f"--gapextend {-gap_extend} " in future.command + " "
    else:
        assert f"--gapopen 0 --gapextend {-gap_open} " in future.command + " "
    future.result()


@pytest.mark.parametrize("sensitivity", Sensitivity)
@pytest.mark.parametrize("command", ["blastp", "blastx"])
def test_sensitivity(command, sensitivity):
    """
    Each sensitivity mode is passed as the corresponding flag.
    """
    app = DiamondApp("true")
    database = SequenceDatabase(app)

    future = getattr(app, command)("query.fasta", database, sensitivity=sensitivity)

    flag = "--" + sensitivity.name.lower().replace("_", "-")
    assert flag in future.command.split()
    future.result()


def test_temporary_output():
    """
    Omitting an output path returns a readable temporary binary file, that is
    deleted once it is discarded.
    """
    app = DiamondApp("true")
    sequence_db = SequenceDatabase(app)
    archive = AlignmentArchive(app, sequence_db)

    futures = [
        app.get_sequences(sequence_db),
        app.view(archive),
        app.cluster(sequence_db),
        app.cluster_linear(sequence_db),
        app.realign(sequence_db, "clusters.tsv"),
    ]
    while futures:
        # The future references the file, so it must not be retained
        future = futures.pop()
        output_file = future.result()
        output_path = Path(output_file.name)

        assert output_file.readable()
        assert "b" in output_file.mode
        assert f"--out {output_path}" in future.command
        assert output_path.is_file()

        # Closing must not delete the file, as the application may still need
        # to open it on Windows, but discarding the file object must
        output_file.close()
        assert output_path.is_file()
        del output_file, future
        gc.collect()
        assert not output_path.exists()


def test_reserved_options():
    """
    Options that are set by the interface or would redirect its output cannot be
    given as keyword argument.
    """
    RESERVED = {"db", "query", "out", "outfmt", "daa", "in", "tmpdir", "quiet"}
    RESERVED |= {"custom_matrix", "gapopen", "gapextend", "query_gencode"}
    RESERVED |= {"un", "al", "aln_out", "reps", "header", "compress"}
    RESERVED |= {sensitivity.value for sensitivity in Sensitivity}

    option_lists = {
        name: value
        for name, value in vars(app_module).items()
        if name.endswith("_OPTIONS")
    }
    assert len(option_lists) > 0
    for options in option_lists.values():
        assert RESERVED.isdisjoint(options)
        assert len(set(options)) == len(options)


def test_incompatible_database():
    """
    A database of another application is rejected.
    """
    database = mmseqs.SequenceDatabase(mmseqs.MMseqsApp("true"))
    with pytest.raises(ValueError, match="not compatible"):
        DiamondApp("true").get_sequences(database, "output.fasta")


def test_merge_archives_validation():
    """
    Only archives of the same target database and query type can be merged.
    """
    app = DiamondApp("true")
    database = SequenceDatabase(app)

    with pytest.raises(ValueError, match="At least one"):
        app.merge_archives([])
    with pytest.raises(ValueError, match="same target database"):
        app.merge_archives(
            [
                AlignmentArchive(app, database),
                AlignmentArchive(app, SequenceDatabase(app)),
            ]
        )
    with pytest.raises(ValueError, match="same type of query"):
        app.merge_archives(
            [AlignmentArchive(app, database), AlignmentArchive(app, database, 1)]
        )


@pytest.mark.parametrize("command", ["blastp", "blastx", "cluster", "cluster_linear"])
def test_isolated_work_directories(command, tmp_path):
    """
    Concurrent runs use distinct work directories below the configured root, that
    are removed when the run is discarded.
    """
    app = DiamondApp("true")
    other_app = DiamondApp("true")
    app.tmp_dir = tmp_path / "diamond"
    database = SequenceDatabase(app)
    inputs = [database] if command.startswith("cluster") else ["query.fasta", database]

    assert other_app.tmp_dir != app.tmp_dir
    futures = [getattr(app, command)(*inputs) for _ in range(2)]
    work_dirs = [
        Path(future.command.split("--tmpdir ", 1)[1].split()[0]) for future in futures
    ]

    assert all(work_dir.parent == app.tmp_dir for work_dir in work_dirs)
    assert len(set(work_dirs)) == len(work_dirs)
    assert all(work_dir.is_dir() for work_dir in work_dirs)

    for future in futures:
        future.result()
    del future
    del futures
    gc.collect()
    assert all(not work_dir.exists() for work_dir in work_dirs)


def test_search_pipeline(diamond_app, sequences, tmp_path):
    """
    The database and search commands compose through their future results.
    """
    fasta_path = tmp_path / "sequences.fasta"
    fasta_path.write_text(
        "".join(f">{name}\n{sequence}\n" for name, sequence in sequences.items())
    )

    with fasta_path.open() as fasta_file:
        sequence_db = diamond_app.make_db(fasta_file, threads=1).result()
    assert sequence_db.name.is_file()
    info = diamond_app.db_info(sequence_db).result()
    assert int(info["Sequences"]) == len(sequences)
    assert int(info["Letters"]) == sum(len(sequence) for sequence in sequences.values())

    exported_path = tmp_path / "exported.fasta"
    assert (
        diamond_app.get_sequences(sequence_db, exported_path).result() == exported_path
    )
    assert exported_path.read_text().count(">") == len(sequences)

    archive = diamond_app.blastp(
        fasta_path,
        sequence_db,
        matrix="BLOSUM62",
        gap_penalty=(-12, -1),
        sensitivity=Sensitivity.SENSITIVE,
        threads=1,
    ).result()
    assert archive.name.is_file()
    assert archive.target_db is sequence_db
    assert archive.genetic_code is None

    table_path = tmp_path / "hits.tsv"
    assert (
        diamond_app.view(archive, table_path, columns=["qseqid", "sseqid"]).result()
        == table_path
    )
    hits = [tuple(line.split("\t")) for line in table_path.read_text().splitlines()]
    assert set(hits) == {
        (query, target)
        for query, target in [
            ("first", "first"),
            ("first", "second"),
            ("second", "first"),
            ("second", "second"),
            ("third", "third"),
            ("third", "fourth"),
            ("fourth", "third"),
            ("fourth", "fourth"),
        ]
    }

    merged_archive = diamond_app.merge_archives([archive, archive]).result()
    merged_path = tmp_path / "merged.tsv"
    diamond_app.view(merged_archive, merged_path, columns=["qseqid", "sseqid"]).result()
    assert sorted(merged_path.read_text().splitlines()) == sorted(
        2 * table_path.read_text().splitlines()
    )

    sam_path = tmp_path / "hits.sam"
    diamond_app.view(archive, sam_path, OutputFormat.SAM).result()
    assert sam_path.read_text().startswith("@HD")


@pytest.mark.parametrize("linear", [False, True])
def test_cluster_pipeline(diamond_app, sequences, linear, tmp_path):
    """
    Both clustering workflows write each sequence as member of one cluster and
    each member can be realigned to its representative.
    """
    sequence_db = create_database_from_sequences(diamond_app, sequences)
    assert get_sequences_from_database(diamond_app, sequence_db) == sequences

    command = diamond_app.cluster_linear if linear else diamond_app.cluster
    cluster_path = tmp_path / "clusters.tsv"
    assert command(sequence_db, cluster_path, threads=1).result() == cluster_path
    rows = [line.split("\t") for line in cluster_path.read_text().splitlines()]
    assert sorted(member for _, member in rows) == sorted(sequences)
    assert len({representative for representative, _ in rows}) == 2

    realign_path = tmp_path / "realigned.tsv"
    diamond_app.realign(
        sequence_db, cluster_path, realign_path, columns=["qseqid", "sseqid"], threads=1
    ).result()
    realigned_rows = [
        line.split("\t") for line in realign_path.read_text().splitlines()
    ]
    assert sorted(realigned_rows) == sorted(rows)
