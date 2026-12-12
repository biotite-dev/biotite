from __future__ import annotations

__name__ = "biotite.application.diamond"
__author__ = "Patrick Kunzmann"
__all__ = ["Sensitivity", "OutputFormat", "DiamondApp"]

from collections.abc import Iterable, Sequence
from enum import Enum, IntEnum
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from typing import IO, Any
from biotite.application.database import Database as BaseDatabase
from biotite.application.diamond.database import AlignmentArchive, SequenceDatabase
from biotite.application.fileutil import resolve_output
from biotite.application.localapp import (
    CLIArgument,
    CLIFlag,
    CLIOption,
    CLIParameter,
    CommandSetup,
    LocalApp,
    command,
)
from biotite.application.msa import resolve_gap_penalty


class Sensitivity(Enum):
    """
    The sensitivity modes of a *DIAMOND* search, in increasing order of
    sensitivity and run time.

    If no mode is given, *DIAMOND* runs in its default mode, whose sensitivity
    is between :attr:`FAST` and :attr:`MID_SENSITIVE`.

    Attributes
    ----------
    FASTER
        Find hits of more than 90 % sequence identity.
    FAST
        Find hits of more than 90 % sequence identity, more sensitive than
        :attr:`FASTER`.
    MID_SENSITIVE
        A sensitivity between the default mode and :attr:`SENSITIVE`.
    SENSITIVE
        Find hits of more than 40 % sequence identity.
    MORE_SENSITIVE
        Like :attr:`SENSITIVE`, but without masking of low complexity regions.
    VERY_SENSITIVE
        Find hits of less than 40 % sequence identity.
    ULTRA_SENSITIVE
        The most sensitive mode.
    """

    FASTER = "faster"
    FAST = "fast"
    MID_SENSITIVE = "mid_sensitive"
    SENSITIVE = "sensitive"
    MORE_SENSITIVE = "more_sensitive"
    VERY_SENSITIVE = "very_sensitive"
    ULTRA_SENSITIVE = "ultra_sensitive"


class OutputFormat(IntEnum):
    """
    The file formats an :class:`AlignmentArchive` can be converted into.

    Attributes
    ----------
    BLAST_PAIRWISE
        The human-readable *BLAST* pairwise format.
    BLAST_XML
        The *BLAST* XML format.
    BLAST_TABLE
        The *BLAST* tabular format, whose columns are customizable.
    SAM
        The *SAM* alignment format.
    TAXONOMY
        The taxonomic classification of each query.
    PAF
        The *PAF* alignment format.
    JSON
        A flat *JSON* format, whose fields are customizable.
    """

    BLAST_PAIRWISE = 0
    BLAST_XML = 5
    BLAST_TABLE = 6
    SAM = 101
    TAXONOMY = 102
    PAF = 103
    JSON = 104


# The identifier of the *DIAMOND alignment archive* output format
_DAA_FORMAT = 100

_MAKE_DB_OPTIONS = [
    "threads",
    "taxonmap",
    "taxonnodes",
    "taxonnames",
    "no_parse_seqids",
    "ignore_warnings",
]
_ALIGN_OPTIONS = [
    "threads",
    "matrix",
    "comp_based_stats",
    "masking",
    "soft_masking",
    "motif_masking",
    "evalue",
    "id",
    "approx_id",
    "ext",
    "min_len_ratio",
    "dbsize",
    "no_parse_seqids",
    "ignore_warnings",
]
_BLASTP_OPTIONS = [
    *_ALIGN_OPTIONS,
    "max_target_seqs",
    "top",
    "max_hsps",
    "range_culling",
    "min_score",
    "query_cover",
    "subject_cover",
    "swipe",
    "iterate",
    "global_ranking",
    "block_size",
    "index_chunks",
    "no_self_hits",
    "no_ident_hits",
    "taxonlist",
    "taxon_exclude",
    "seqidlist",
    "skip_missing_seqids",
    "symmetrize_evalue",
    "salltitles",
    "sallseqid",
    "algo",
    "shapes",
    "min_query_len",
]
# Frameshift alignments span multiple reading frames and hence cannot be
# represented as an alignment of a single translated query
# -> 'frameshift' and 'long_reads' are not allowed
_BLASTX_OPTIONS = [*_BLASTP_OPTIONS, "strand", "min_orf"]
_VIEW_OPTIONS = ["threads", "max_target_seqs", "top", "forwardonly"]
_CLUSTER_OPTIONS = [
    *_ALIGN_OPTIONS,
    "cluster_steps",
    "kmer_ranking",
    "round_coverage",
    "round_approx_id",
    "memory_limit",
    "member_cover",
    "mutual_cover",
    "no_reassign",
]
_LINCLUST_OPTIONS = [*_CLUSTER_OPTIONS, "kmer_prefilter"]
_REALIGN_OPTIONS = [
    "threads",
    "comp_based_stats",
    "masking",
    "soft_masking",
    "memory_limit",
]


class DiamondApp(LocalApp):
    """
    A reusable handle to the *DIAMOND* command line program.

    *DIAMOND* searches protein or translated nucleotide queries in a database
    of protein sequences :footcite:`Buchfink2021` and clusters protein
    sequences :footcite:`Buchfink2026`.

    Parameters
    ----------
    path : path-like, optional
        Path to the ``diamond`` executable.

    Attributes
    ----------
    tmp_dir : Path
        The parent directory for temporary command workspaces.

    References
    ----------

    .. footbibliography::

    Examples
    --------
    >>> app = DiamondApp()
    >>> database = app.make_db(path_to_sequences / "cas9.fasta").result()
    >>> archive = app.blastp(path_to_sequences / "cas9.fasta", database).result()
    >>> isinstance(archive, AlignmentArchive)
    True
    """

    def __init__(self, path: PathLike[str] | str = "diamond") -> None:
        super().__init__(path)
        self._tmp_dir = Path(gettempdir())

    @property
    def tmp_dir(self) -> Path:
        """
        The temporary directory required for some *DIAMOND* commands.

        Returns
        -------
        tmp_dir : Path
            The parent directory for temporary command workspaces.
        """
        return self._tmp_dir

    @tmp_dir.setter
    def tmp_dir(self, tmp_dir: PathLike[str] | str) -> None:
        """
        Set the temporary directory required for some *DIAMOND* commands.

        Parameters
        ----------
        tmp_dir : path-like
            The parent directory for temporary command workspaces.
        """
        tmp_dir = Path(tmp_dir)
        tmp_dir.mkdir(exist_ok=True, parents=True)
        self._tmp_dir = tmp_dir

    def _format_value(self, value: Any) -> str:
        match value:
            case BaseDatabase():
                if not value.is_compatible_with(self):
                    raise ValueError(
                        f"Database is not compatible with {type(self).__name__}"
                    )
                return str(value.name)
            case _:
                return super()._format_value(value)

    def _format_command(
        self,
        parameters: Sequence[CLIParameter],
        subcommand: str | None = None,
    ) -> list[str]:
        # In contrast to the base implementation an option may have multiple
        # values (e.g. the columns of `--outfmt`), which is given as tuple
        command = [str(self._path)]
        if subcommand is not None:
            command.append(subcommand)
        for parameter in parameters:
            match parameter:
                case CLIFlag():
                    command.append(self._format_key(parameter.key))
                case CLIOption():
                    command.append(self._format_key(parameter.key))
                    if isinstance(parameter.value, tuple):
                        command.extend(
                            self._format_value(element) for element in parameter.value
                        )
                    else:
                        command.append(self._format_value(parameter.value))
                case CLIArgument():
                    command.append(self._format_value(parameter.value))
        return command

    @command(subcommand="makedb", allowed_options=_MAKE_DB_OPTIONS)
    def make_db(
        self,
        input_path: PathLike[str] | str | IO[str],
    ) -> CommandSetup[SequenceDatabase]:
        """
        Create a database from protein sequences using ``makedb``.

        Parameters
        ----------
        input_path : path-like or text file
            The FASTA file containing the protein sequences.
            A text file must expose its file-system path through its ``name``
            attribute, and pending writes must be flushed before calling this
            method.

        Returns
        -------
        future : Future of SequenceDatabase
            A handle resolving to the created sequence database.

        Examples
        --------
        >>> database = DiamondApp().make_db(path_to_sequences / "cas9.fasta").result()
        """
        database = SequenceDatabase(self)
        return CommandSetup(
            parameters=[
                CLIFlag("quiet"),
                CLIOption("in", _resolve_input(input_path)),
                CLIOption("db", database),
            ],
            evaluate=lambda _out, _err: database,
        )

    @command(subcommand="dbinfo", allowed_options=["threads"])
    def db_info(
        self,
        database: SequenceDatabase,
    ) -> CommandSetup[dict[str, str]]:
        """
        Get information about a database using ``dbinfo``.

        Parameters
        ----------
        database : SequenceDatabase
            The database to inspect.

        Returns
        -------
        future : Future of dict (str -> str)
            A handle resolving to the reported properties mapped to their raw
            string values.

        Examples
        --------
        >>> app = DiamondApp()
        >>> database = app.make_db(path_to_sequences / "cas9.fasta").result()
        >>> info = app.db_info(database).result()
        >>> print(info["Sequences"])
        10
        """
        return CommandSetup(
            parameters=[CLIFlag("quiet"), CLIOption("db", database)],
            evaluate=lambda out, _err: _parse_db_info(out),
        )

    @command(subcommand="getseq", allowed_options=["threads"])
    def get_sequences(
        self,
        database: SequenceDatabase,
        fasta_path: PathLike[str] | str | None = None,
    ) -> CommandSetup[Path | IO[bytes]]:
        """
        Export the sequences of a database as FASTA file using ``getseq``.

        Parameters
        ----------
        database : SequenceDatabase
            The database to export.
        fasta_path : path-like, optional
            The output FASTA path.
            If omitted, the FASTA content is written into a temporary file.

        Returns
        -------
        future : Future of (Path or binary file)
            A handle resolving to `fasta_path` or, if omitted, a temporary file.

        See Also
        --------
        get_sequences_from_database : Get the sequences as Python objects.

        Notes
        -----
        *DIAMOND* 2.2 appends a spurious ``A`` to each exported sequence.
        :func:`get_sequences_from_database()` corrects for this.

        Examples
        --------
        >>> app = DiamondApp()
        >>> database = app.make_db(path_to_sequences / "cas9.fasta").result()
        >>> fasta_file = app.get_sequences(database).result()
        >>> with open(fasta_file.name) as file:
        ...     print(file.readline().split()[0])
        >sp|Q99ZW2.1|CAS9_STRP1
        >>> fasta_file.close()
        """
        output = resolve_output(fasta_path)
        return CommandSetup(
            parameters=[
                CLIFlag("quiet"),
                CLIOption("db", database),
                CLIOption("out", output),
            ],
            evaluate=lambda _out, _err: output,
        )

    @command(subcommand="blastp", allowed_options=_BLASTP_OPTIONS)
    def blastp(
        self,
        query: PathLike[str] | str | IO[str],
        target_db: SequenceDatabase,
        gap_penalty: int | tuple[int, int] | None = None,
        sensitivity: Sensitivity | None = None,
    ) -> CommandSetup[AlignmentArchive]:
        """
        Search a target database for matches to protein queries using ``blastp``.

        Parameters
        ----------
        query : path-like or text file
            The FASTA file containing the protein query sequences.
            A text file must expose its file-system path through its ``name``
            attribute, and pending writes must be flushed before calling this
            method.
        target_db : SequenceDatabase
            The target database.
        gap_penalty : int or tuple of (int, int), optional
            The negative gap penalty.
            A single value applies to both opening and extension.
            A tuple gives the respective affine penalties.
            Note that *DIAMOND* supports only certain gap penalties for each
            substitution matrix.
        sensitivity : Sensitivity, optional
            The sensitivity mode.
            By default, the default mode of *DIAMOND* is used.

        Returns
        -------
        future : Future of AlignmentArchive
            A handle resolving to the alignment archive containing the hits.

        Examples
        --------
        >>> app = DiamondApp()
        >>> database = app.make_db(path_to_sequences / "cas9.fasta").result()
        >>> archive = app.blastp(
        ...     path_to_sequences / "cas9.fasta", database,
        ...     sensitivity=Sensitivity.SENSITIVE, threads=1,
        ... ).result()
        """
        archive = AlignmentArchive(self, target_db)
        return CommandSetup(
            parameters=self._search_parameters(
                query, archive, gap_penalty, sensitivity
            ),
            evaluate=lambda _out, _err: archive,
        )

    @command(subcommand="blastx", allowed_options=_BLASTX_OPTIONS)
    def blastx(
        self,
        query: PathLike[str] | str | IO[str],
        target_db: SequenceDatabase,
        gap_penalty: int | tuple[int, int] | None = None,
        sensitivity: Sensitivity | None = None,
        genetic_code: int = 1,
    ) -> CommandSetup[AlignmentArchive]:
        """
        Search a target database for matches to translated nucleotide queries
        using ``blastx``.

        Each query is translated in all six reading frames.

        Parameters
        ----------
        query : path-like or text file
            The FASTA file containing the nucleotide query sequences.
            A text file must expose its file-system path through its ``name``
            attribute, and pending writes must be flushed before calling this
            method.
        target_db : SequenceDatabase
            The target database.
        gap_penalty : int or tuple of (int, int), optional
            The negative gap penalty.
            A single value applies to both opening and extension.
            A tuple gives the respective affine penalties.
            Note that *DIAMOND* supports only certain gap penalties for each
            substitution matrix.
        sensitivity : Sensitivity, optional
            The sensitivity mode.
            By default, the default mode of *DIAMOND* is used.
        genetic_code : int, optional
            The *NCBI* identifier of the genetic code used for translating the
            queries.
            By default, the standard code is used.

        Returns
        -------
        future : Future of AlignmentArchive
            A handle resolving to the alignment archive containing the hits.

        Notes
        -----
        *DIAMOND* does not terminate, if a query is shorter than a single codon.

        Examples
        --------
        >>> import tempfile
        >>> app = DiamondApp()
        >>> database = app.make_db(path_to_sequences / "cas9.fasta").result()
        >>> with tempfile.NamedTemporaryFile("w", suffix=".fasta") as query_file:
        ...     _ = query_file.write(
        ...         ">query\\nATGGATAAAAAATATAGCATTGGCCTGGATATTGGCACCAACAGCGTGGGC\\n"
        ...     )
        ...     query_file.flush()
        ...     archive = app.blastx(query_file, database, threads=1).result()
        >>> print(archive.genetic_code)
        1
        """
        archive = AlignmentArchive(self, target_db, genetic_code)
        return CommandSetup(
            parameters=[
                *self._search_parameters(query, archive, gap_penalty, sensitivity),
                CLIOption("query_gencode", genetic_code),
            ],
            evaluate=lambda _out, _err: archive,
        )

    @command(subcommand="view", allowed_options=_VIEW_OPTIONS)
    def view(
        self,
        archive: AlignmentArchive,
        output_path: PathLike[str] | str | None = None,
        output_format: OutputFormat = OutputFormat.BLAST_TABLE,
        columns: Iterable[str] | None = None,
    ) -> CommandSetup[Path | IO[bytes]]:
        """
        Convert an alignment archive into another format using ``view``.

        Parameters
        ----------
        archive : AlignmentArchive
            The alignment archive to convert.
        output_path : path-like, optional
            The output file path.
            If omitted, the output is written into a temporary file.
        output_format : OutputFormat, optional
            The format of the output file.
        columns : iterable of str, optional
            The columns to include, named as in the ``--outfmt`` option.
            Only supported for :attr:`OutputFormat.BLAST_TABLE` and
            :attr:`OutputFormat.JSON`.
            By default, the columns of the *BLAST* tabular format are used.

        Returns
        -------
        future : Future of (Path or binary file)
            A handle resolving to `output_path` or, if omitted, a temporary file.

        Examples
        --------
        >>> app = DiamondApp()
        >>> database = app.make_db(path_to_sequences / "cas9.fasta").result()
        >>> archive = app.blastp(
        ...     path_to_sequences / "cas9.fasta", database, max_target_seqs=1
        ... ).result()
        >>> table_file = app.view(archive, columns=["qseqid", "pident"]).result()
        >>> with open(table_file.name) as file:
        ...     print(file.readline().strip())
        sp|Q99ZW2.1|CAS9_STRP1	100
        >>> table_file.close()
        """
        output = resolve_output(output_path)
        return CommandSetup(
            parameters=[
                CLIFlag("quiet"),
                CLIOption("daa", archive),
                CLIOption("out", output),
                CLIOption("outfmt", _resolve_output_format(output_format, columns)),
            ],
            evaluate=lambda _out, _err: output,
        )

    @command(subcommand="merge-daa", allowed_options=["threads"])
    def merge_archives(
        self,
        archives: Iterable[AlignmentArchive],
    ) -> CommandSetup[AlignmentArchive]:
        """
        Merge multiple alignment archives into a single one using
        ``merge-daa``.

        Parameters
        ----------
        archives : iterable of AlignmentArchive
            The alignment archives to merge.
            They must originate from searches in the same target database using
            the same type of query.

        Returns
        -------
        future : Future of AlignmentArchive
            A handle resolving to the merged alignment archive.
        """
        archives = tuple(archives)
        if len(archives) == 0:
            raise ValueError("At least one alignment archive is required")
        target_db = archives[0].target_db
        genetic_code = archives[0].genetic_code
        for archive in archives:
            if archive.target_db is not target_db:
                raise ValueError("The archives must refer to the same target database")
            if archive.genetic_code != genetic_code:
                raise ValueError("The archives must have the same type of query")
        merged = AlignmentArchive(self, target_db, genetic_code)
        return CommandSetup(
            parameters=[
                CLIFlag("quiet"),
                CLIOption("in", archives),
                CLIOption("out", merged),
            ],
            evaluate=lambda _out, _err: merged,
        )

    @command(subcommand="cluster", allowed_options=_CLUSTER_OPTIONS)
    def cluster(
        self,
        sequence_db: SequenceDatabase,
        output_path: PathLike[str] | str | None = None,
        gap_penalty: int | tuple[int, int] | None = None,
    ) -> CommandSetup[Path | IO[bytes]]:
        """
        Cluster the sequences of a database using ``cluster``.

        Parameters
        ----------
        sequence_db : SequenceDatabase
            The database to cluster.
        output_path : path-like, optional
            The output file path.
            If omitted, the output is written into a temporary file.
        gap_penalty : int or tuple of (int, int), optional
            The negative gap penalty.
            A single value applies to both opening and extension.
            A tuple gives the respective affine penalties.

        Returns
        -------
        future : Future of (Path or binary file)
            A handle resolving to `output_path` or, if omitted, a temporary file.
            Each line of this tab-separated file contains the identifier of a
            representative sequence and the identifier of a member of its
            cluster.

        Examples
        --------
        >>> app = DiamondApp()
        >>> database = app.make_db(path_to_sequences / "cas9.fasta").result()
        >>> cluster_file = app.cluster(database, approx_id=50, threads=1).result()
        >>> cluster_file.close()
        """
        return self._cluster_setup(sequence_db, output_path, gap_penalty)

    @command(subcommand="linclust", allowed_options=_LINCLUST_OPTIONS)
    def cluster_linear(
        self,
        sequence_db: SequenceDatabase,
        output_path: PathLike[str] | str | None = None,
        gap_penalty: int | tuple[int, int] | None = None,
    ) -> CommandSetup[Path | IO[bytes]]:
        """
        Cluster the sequences of a database in linear time using ``linclust``.

        This is faster, but less sensitive than :meth:`cluster()`.

        Parameters
        ----------
        sequence_db : SequenceDatabase
            The database to cluster.
        output_path : path-like, optional
            The output file path.
            If omitted, the output is written into a temporary file.
        gap_penalty : int or tuple of (int, int), optional
            The negative gap penalty.
            A single value applies to both opening and extension.
            A tuple gives the respective affine penalties.

        Returns
        -------
        future : Future of (Path or binary file)
            A handle resolving to `output_path` or, if omitted, a temporary file.
            Each line of this tab-separated file contains the identifier of a
            representative sequence and the identifier of a member of its
            cluster.
        """
        return self._cluster_setup(sequence_db, output_path, gap_penalty)

    @command(subcommand="realign", allowed_options=_REALIGN_OPTIONS)
    def realign(
        self,
        sequence_db: SequenceDatabase,
        clusters: PathLike[str] | str | IO[Any],
        output_path: PathLike[str] | str | None = None,
        columns: Iterable[str] | None = None,
    ) -> CommandSetup[Path | IO[bytes]]:
        """
        Align each cluster member to its representative sequence using
        ``realign``.

        Parameters
        ----------
        sequence_db : SequenceDatabase
            The database that was clustered.
        clusters : path-like or file
            The clusters as obtained from :meth:`cluster()` or
            :meth:`cluster_linear()`.
        output_path : path-like, optional
            The output file path.
            If omitted, the output is written into a temporary file.
        columns : iterable of str, optional
            The columns to include, named as in the ``--outfmt`` option.
            Note that this command supports only a subset of the columns.

        Returns
        -------
        future : Future of (Path or binary file)
            A handle resolving to `output_path` or, if omitted, a temporary file.
            The file is in *BLAST* tabular format, where the representative
            sequence is the query and the cluster member is the subject.
        """
        output = resolve_output(output_path)
        parameters: list[CLIParameter] = [
            CLIFlag("quiet"),
            CLIOption("db", sequence_db),
            CLIOption("clusters", _resolve_input(clusters)),
            CLIOption("out", output),
            CLIOption("tmpdir", self._create_work_dir()),
        ]
        if columns is not None:
            parameters.append(
                CLIOption(
                    "outfmt", _resolve_output_format(OutputFormat.BLAST_TABLE, columns)
                )
            )
        return CommandSetup(
            parameters=parameters,
            evaluate=lambda _out, _err: output,
        )

    def _search_parameters(
        self,
        query: PathLike[str] | str | IO[str],
        archive: AlignmentArchive,
        gap_penalty: int | tuple[int, int] | None,
        sensitivity: Sensitivity | None,
    ) -> list[CLIParameter]:
        """
        Get the parameters shared by the search commands.

        Parameters
        ----------
        query : path-like or text file
            The FASTA file containing the query sequences.
        archive : AlignmentArchive
            The alignment archive to write the hits into.
        gap_penalty : int or tuple of (int, int) or None
            The negative gap penalty.
        sensitivity : Sensitivity or None
            The sensitivity mode.

        Returns
        -------
        parameters : list of CLIParameter
            The command line parameters.
        """
        parameters: list[CLIParameter] = [CLIFlag("quiet")]
        if sensitivity is not None:
            parameters.append(CLIFlag(sensitivity.value))
        parameters += [
            CLIOption("db", archive.target_db),
            CLIOption("query", _resolve_input(query)),
            CLIOption("out", archive),
            CLIOption("outfmt", _DAA_FORMAT),
            CLIOption("tmpdir", self._create_work_dir()),
            *_resolve_gap_penalty(gap_penalty),
        ]
        return parameters

    def _cluster_setup(
        self,
        sequence_db: SequenceDatabase,
        output_path: PathLike[str] | str | None,
        gap_penalty: int | tuple[int, int] | None,
    ) -> CommandSetup[Path | IO[bytes]]:
        """
        Get the setup shared by the clustering commands.

        Parameters
        ----------
        sequence_db : SequenceDatabase
            The database to cluster.
        output_path : path-like or None
            The output file path.
        gap_penalty : int or tuple of (int, int) or None
            The negative gap penalty.

        Returns
        -------
        setup : CommandSetup
            The setup resolving to the cluster file.
        """
        output = resolve_output(output_path)
        return CommandSetup(
            parameters=[
                CLIFlag("quiet"),
                CLIOption("db", sequence_db),
                CLIOption("out", output),
                CLIOption("tmpdir", self._create_work_dir()),
                *_resolve_gap_penalty(gap_penalty),
            ],
            evaluate=lambda _out, _err: output,
        )

    def _create_work_dir(self) -> TemporaryDirectory[str]:
        """
        Create a temporary work directory for a single command.

        Returns
        -------
        work_dir : TemporaryDirectory
            The work directory.
            It is removed as soon as the returned object is discarded.
        """
        return TemporaryDirectory(prefix="diamond_", dir=self._tmp_dir)


def _resolve_input(input: PathLike[str] | str | IO[Any]) -> Path | IO[Any]:
    """
    Resolve the input file of a command.

    Parameters
    ----------
    input : path-like or file
        The input given by the user.

    Returns
    -------
    input : Path or file
        The input, where a path-like object is converted into a :class:`Path`.
    """
    if isinstance(input, (str, PathLike)):
        return Path(input)
    return input


def _resolve_output_format(
    output_format: OutputFormat, columns: Iterable[str] | None
) -> tuple[Any, ...]:
    """
    Combine an output format and its columns into the values of the
    ``--outfmt`` option.

    Parameters
    ----------
    output_format : OutputFormat
        The output format.
    columns : iterable of str or None
        The columns to include.

    Returns
    -------
    values : tuple
        The values of the ``--outfmt`` option.
    """
    if columns is None:
        return (output_format,)
    columns = tuple(columns)
    if output_format not in (OutputFormat.BLAST_TABLE, OutputFormat.JSON):
        raise ValueError(
            f"Format '{OutputFormat(output_format).name}' does not support "
            f"custom columns"
        )
    if len(columns) == 0:
        raise ValueError("At least one column is required")
    if len(set(columns)) != len(columns):
        raise ValueError("Columns must be unique")
    return (output_format, *columns)


def _parse_db_info(stdout: bytes) -> dict[str, str]:
    """
    Parse the output of the ``dbinfo`` command.

    Parameters
    ----------
    stdout : bytes
        The standard output of the command.

    Returns
    -------
    info : dict (str -> str)
        The reported properties mapped to their values.
    """
    info = {}
    for line in stdout.decode().splitlines():
        # Property and value are separated by at least two spaces,
        # while the words of a property are separated by a single one
        fields = line.strip().split("  ", maxsplit=1)
        if len(fields) == 2:
            info[fields[0].strip()] = fields[1].strip()
    return info


def _resolve_gap_penalty(
    gap_penalty: int | tuple[int, int] | None,
) -> list[CLIOption]:
    """
    Turn a gap penalty into command line options.

    Parameters
    ----------
    gap_penalty : int or tuple of (int, int) or None
        The negative gap penalty.

    Returns
    -------
    options : list of CLIOption
        The options for the given gap penalty, empty if none is given.
    """
    gap_open, gap_extend = resolve_gap_penalty(gap_penalty)
    if gap_open is None or gap_extend is None:
        return []
    if gap_open != int(gap_open) or gap_extend != int(gap_extend):
        raise ValueError("DIAMOND supports only integer gap penalties")
    # In Biotite the gap opening penalty is the penalty for the first gap
    # symbol, while DIAMOND adds the extension penalty for it as well
    return [
        CLIOption("gapopen", int(gap_extend) - int(gap_open)),
        CLIOption("gapextend", -int(gap_extend)),
    ]
