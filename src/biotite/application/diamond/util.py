from __future__ import annotations

__name__ = "biotite.application.diamond"
__author__ = "Patrick Kunzmann"
__all__ = [
    "create_database_from_sequences",
    "get_sequences_from_database",
    "search_sequences",
    "get_alignment_table",
    "get_alignments",
    "get_clusters",
]

from collections.abc import Mapping
from io import StringIO
from os import PathLike
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import IO, Any
from biotite.application.diamond.app import DiamondApp, OutputFormat
from biotite.application.diamond.database import AlignmentArchive, SequenceDatabase
from biotite.application.fileutil import (
    alignment_from_cigar,
    get_identifier,
    read_output,
    write_fasta,
)
from biotite.sequence import (
    CodonTable,
    NucleotideSequence,
    ProteinSequence,
    Sequence,
)
from biotite.sequence.align import Alignment
from biotite.sequence.io.fasta import FastaFile


def create_database_from_sequences(
    app: DiamondApp,
    sequences: Mapping[str, ProteinSequence | str],
    **kwargs: Any,
) -> SequenceDatabase:
    """
    Create a database from protein sequences.

    Parameters
    ----------
    app : DiamondApp
        The application to use.
    sequences : mapping of str to ProteinSequence or str
        Sequence identifiers mapped to the respective sequence.
        Identifiers must not contain whitespace.
    **kwargs
        Additional command line options passed to ``makedb``.

    Returns
    -------
    database : SequenceDatabase
        The created database.

    Examples
    --------

    >>> app = DiamondApp()
    >>> database = create_database_from_sequences(
    ...     app, {"first": ProteinSequence("BIQTITE"), "second": "TITANITE"}
    ... )
    >>> print(get_sequences_from_database(app, database))
    {'first': 'BIQTITE', 'second': 'TITANITE'}
    """
    _check_identifiers(sequences)
    if any(isinstance(sequence, NucleotideSequence) for sequence in sequences.values()):
        raise TypeError("DIAMOND databases only support protein sequences")
    # The file is closed after writing, so that the application can open it on
    # Windows as well, and it is deleted when the context is exited
    with NamedTemporaryFile("w+", suffix=".fasta", delete_on_close=False) as temp_file:
        write_fasta(temp_file, sequences)
        temp_file.close()
        return app.make_db(temp_file, **kwargs).result()


def get_sequences_from_database(
    app: DiamondApp,
    sequence_db: SequenceDatabase,
) -> dict[str, str]:
    """
    Extract the sequences from a database.

    Parameters
    ----------
    app : DiamondApp
        The application to use.
    sequence_db : SequenceDatabase
        The database to read.

    Returns
    -------
    sequences : dict of str to str
        Sequence identifiers mapped to sequences.
    """
    content = read_output(app.get_sequences(sequence_db).result())
    with StringIO(content) as text:
        entries = [
            (get_identifier(header), sequence)
            for header, sequence in FastaFile.read_iter(text)
        ]
    # Workaround for a bug in DIAMOND 2.2: 'getseq' appends a spurious 'A' to
    # each exported sequence, which is not part of the sequence in the database
    # -> Detect this by means of the actual number of symbols in the database
    #    and remove the last symbol of each sequence in this case
    n_symbols = int(app.db_info(sequence_db).result()["Letters"])
    if sum(len(sequence) for _, sequence in entries) == n_symbols + len(entries):
        entries = [(identifier, sequence[:-1]) for identifier, sequence in entries]
    return dict(entries)


def search_sequences(
    app: DiamondApp,
    queries: Mapping[str, Sequence | str],
    target_db: SequenceDatabase,
    **kwargs: Any,
) -> AlignmentArchive:
    """
    Search a target database for matches to the given query sequences.

    Parameters
    ----------
    app : DiamondApp
        The application to use.
    queries : mapping of str to Sequence or str
        Query identifiers mapped to the respective sequence.
        If protein sequences are given, they are searched via
        :meth:`DiamondApp.blastp()`.
        If nucleotide sequences are given, their translations are searched
        via :meth:`DiamondApp.blastx()`.
        Plain strings are interpreted as protein sequences.
        All sequences must be of the same type and identifiers must not contain
        whitespace.
        A nucleotide sequence must comprise at least one codon.
    target_db : SequenceDatabase
        The target database.
    **kwargs
        Additional parameters and command line options passed to
        :meth:`DiamondApp.blastp()` or :meth:`DiamondApp.blastx()`,
        respectively.

    Returns
    -------
    archive : AlignmentArchive
        The alignment archive containing the hits.

    Examples
    --------

    >>> app = DiamondApp()
    >>> database = app.make_db(path_to_sequences / "cas9.fasta").result()
    >>> query = ProteinSequence("MDKKYSIGLDIGTNSVGWAVITDEYKVPSKKFKVLGNTDRHSIKKNLIGALLF")
    >>> archive = search_sequences(app, {"query": query}, database, threads=1)
    >>> table = get_alignment_table(app, archive, ["qseqid", "sseqid", "pident"])
    >>> for target, identity in zip(table["sseqid"], table["pident"]):
    ...     print(target, identity)
    sp|Q99ZW2.1|CAS9_STRP1 100
    sp|Q8DTE3.1|CAS9_STRMU 79.2
    sp|G3ECR1.2|CAS9_STRTR 81.1
    sp|Q03JI6.1|CAS9B_STRTD 79.2
    sp|Q927P4.1|CAS9_LISIN 56.6
    """
    _check_identifiers(queries)
    is_nucleotide = {
        isinstance(sequence, NucleotideSequence) for sequence in queries.values()
    }
    if len(is_nucleotide) > 1:
        raise ValueError("All sequences must be of the same type")
    # See `create_database_from_sequences()` for the handling of the temporary file
    with NamedTemporaryFile("w+", suffix=".fasta", delete_on_close=False) as temp_file:
        write_fasta(temp_file, queries)
        temp_file.close()
        if is_nucleotide == {True}:
            for identifier, sequence in queries.items():
                # DIAMOND does not terminate for such a query
                if len(sequence) < 3:
                    raise ValueError(
                        f"Query '{identifier}' is shorter than a single codon"
                    )
            return app.blastx(temp_file, target_db, **kwargs).result()
        else:
            return app.blastp(temp_file, target_db, **kwargs).result()


def get_alignment_table(
    app: DiamondApp,
    archive: AlignmentArchive,
    columns: list[str],
) -> dict[str, list[str]]:
    """
    Export selected columns of the hits in an alignment archive.

    Parameters
    ----------
    app : DiamondApp
        The application to use.
    archive : AlignmentArchive
        The alignment archive to read.
    columns : list of str
        The columns to include, named as in the ``--outfmt`` option.

    Returns
    -------
    table : dict of str to list of str
        Columns mapped to their raw string values.
    """
    content = read_output(
        app.view(
            archive, output_format=OutputFormat.BLAST_TABLE, columns=columns
        ).result()
    )
    table: dict[str, list[str]] = {column: [] for column in columns}
    for line in content.splitlines():
        for column, value in zip(columns, line.split("\t"), strict=True):
            table[column].append(value)
    return table


def get_alignments(
    app: DiamondApp,
    archive: AlignmentArchive,
) -> dict[tuple[str, str], Alignment]:
    """
    Reconstruct Biotite alignments from an alignment archive.

    Parameters
    ----------
    app : DiamondApp
        The application to use.
    archive : AlignmentArchive
        The alignment archive to read.

    Returns
    -------
    alignments : dict
        ``(query_id, target_id)`` pairs mapped to alignments.
        Entries are ordered by increasing E-value.
        If there are multiple hits for the same pair, only the one with the
        lowest E-value is kept.

    Notes
    -----
    If the archive originates from a translated search
    (:meth:`DiamondApp.blastx()`), the first sequence of each alignment is not
    the nucleotide query, but the :class:`ProteinSequence` translated from the
    complete reading frame of the hit.
    This requires that the query contains no ambiguous nucleotides.

    As an alignment archive does not contain the target sequences, all sequences
    of the target database are read.

    Examples
    --------

    >>> app = DiamondApp()
    >>> database = app.make_db(path_to_sequences / "cas9.fasta").result()
    >>> query = ProteinSequence("MDKKYSIGLDIGTNSVGWAVITDEYKVPSKKFKVLGNTDRHSIKKNLIGALLF")
    >>> archive = search_sequences(
    ...     app, {"query": query}, database, max_target_seqs=1, threads=1
    ... )
    >>> for alignment in get_alignments(app, archive).values():
    ...     print(alignment)
    MDKKYSIGLDIGTNSVGWAVITDEYKVPSKKFKVLGNTDRHSIKKNLIGALLF
    MDKKYSIGLDIGTNSVGWAVITDEYKVPSKKFKVLGNTDRHSIKKNLIGALLF
    """
    genetic_code = archive.genetic_code
    codon_table = None if genetic_code is None else CodonTable.load(genetic_code)
    columns = ["qseqid", "sseqid", "qstart", "sstart", "cigar", "evalue", "full_qseq"]
    if codon_table is not None:
        columns.append("qframe")
    table = get_alignment_table(app, archive, columns)
    if len(table["qseqid"]) == 0:
        return {}
    target_sequences = get_sequences_from_database(app, archive.target_db)
    row_indices = sorted(
        range(len(table["qseqid"])),
        key=lambda index: float(table["evalue"][index]),
    )
    # Sequence objects are shared between the alignments of the same sequence
    queries: dict[tuple[str, int], ProteinSequence] = {}
    targets: dict[str, ProteinSequence] = {}
    alignments = {}
    for index in row_indices:
        query_id = table["qseqid"][index]
        target_id = table["sseqid"][index]
        if (query_id, target_id) in alignments:
            continue
        query_start = int(table["qstart"][index]) - 1
        if codon_table is not None:
            frame = int(table["qframe"][index])
            query = queries.get((query_id, frame))
            nucleotide_length = len(table["full_qseq"][index])
            if query is None:
                query = _translate_frame(table["full_qseq"][index], frame, codon_table)
                queries[query_id, frame] = query
            if frame < 0:
                # The position refers to the forward strand
                query_start = nucleotide_length - 1 - query_start
            query_start = (query_start - (abs(frame) - 1)) // 3
        else:
            query = queries.get((query_id, 0))
            if query is None:
                query = ProteinSequence(table["full_qseq"][index])
                queries[query_id, 0] = query
        target = targets.get(target_id)
        if target is None:
            target = ProteinSequence(target_sequences[target_id])
            targets[target_id] = target
        alignments[(query_id, target_id)] = alignment_from_cigar(
            table["cigar"][index],
            query,
            target,
            query_start,
            int(table["sstart"][index]) - 1,
        )
    return alignments


def get_clusters(
    cluster_file: PathLike[str] | str | IO[Any],
) -> dict[str, list[str]]:
    """
    Read the clusters from the output of :meth:`DiamondApp.cluster()` or
    :meth:`DiamondApp.cluster_linear()`.

    Parameters
    ----------
    cluster_file : path-like or file
        The file to read.
        A file object is closed afterwards.

    Returns
    -------
    clusters : dict (str -> list of str)
        The identifier of each representative sequence mapped to the
        identifiers of its cluster members, including the representative
        itself.

    Examples
    --------

    >>> app = DiamondApp()
    >>> sequences = {
    ...     "a": "MDKKYSIGLDIGTNSVGWAVITDEYKVPSKKFKVLGNTDRHSIKKNLIGALLF",
    ...     "b": "MDKKYSIGLDIGTNSVGWAVITDEYKVPSKKFKVLGNTDRHSIKKNLIGALLW",
    ...     "c": "RICYLQEIFSNEMAKVDDSFFHRLEESFLVEEDKKHERHPIFGNIVDEVAYHE",
    ... }
    >>> database = create_database_from_sequences(app, sequences)
    >>> clusters = get_clusters(app.cluster(database, threads=1).result())
    >>> for members in clusters.values():
    ...     print(sorted(members))
    ['a', 'b']
    ['c']
    """
    if isinstance(cluster_file, (str, PathLike)):
        cluster_file = Path(cluster_file)
    clusters: dict[str, list[str]] = {}
    for line in read_output(cluster_file).splitlines():
        if not line:
            continue
        representative, member = line.split("\t")
        clusters.setdefault(representative, []).append(member)
    return clusters


def _translate_frame(
    sequence: str, frame: int, codon_table: CodonTable
) -> ProteinSequence:
    """
    Translate a reading frame of a nucleotide sequence.

    Parameters
    ----------
    sequence : str
        The nucleotide sequence.
    frame : int
        The reading frame as reported by *DIAMOND*, i.e. ``1``, ``2`` or ``3``
        for the forward strand and ``-1``, ``-2`` or ``-3`` for the reverse
        strand.
    codon_table : CodonTable
        The genetic code.

    Returns
    -------
    translation : ProteinSequence
        The translation of all complete codons of the reading frame.
    """
    if frame < 0:
        sequence = str(NucleotideSequence(sequence).reverse().complement())
    start = abs(frame) - 1
    # Omit the trailing incomplete codon
    stop = len(sequence) - (len(sequence) - start) % 3
    return NucleotideSequence(sequence[start:stop]).translate(
        complete=True, codon_table=codon_table
    )


def _check_identifiers(sequences: Mapping[str, Any]) -> None:
    """
    Check that the identifiers of the given sequences are usable in a FASTA
    file.

    Parameters
    ----------
    sequences : mapping of str to object
        The sequences to check.
    """
    if len(sequences) == 0:
        raise ValueError("At least one sequence is required")
    for identifier in sequences:
        if len(identifier) == 0 or any(character.isspace() for character in identifier):
            raise ValueError(
                f"Identifier '{identifier}' must be non-empty and "
                f"must not contain whitespace"
            )
