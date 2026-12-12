"""
Helper functions for exchanging files with a :class:`LocalApp`.

These functions are intended for usage in the interfaces themselves and hence
are not part of the public API.
"""

from __future__ import annotations

__name__ = "biotite.application"
__author__ = "Patrick Kunzmann"
__all__ = []

from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import IO, Any
from biotite.sequence.align.alignment import Alignment
from biotite.sequence.align.cigar import read_alignment_from_cigar
from biotite.sequence.io.fasta.file import FastaFile
from biotite.sequence.sequence import Sequence


def resolve_output(output_path: PathLike[str] | str | None) -> Path | IO[bytes]:
    """
    Resolve the output of a command that writes a file.

    Parameters
    ----------
    output_path : path-like or None
        The output path given by the user.

    Returns
    -------
    output : Path or binary file
        The output path or, if none was given, a temporary file the application
        writes to.
        Deletion of the temporary file on close is disabled, so that the
        application can open it on Windows as well.
        Instead, it is deleted when the file object is garbage collected.
    """
    if output_path is None:
        return NamedTemporaryFile("w+b", delete_on_close=False)
    return Path(output_path)


def read_output(file: Path | IO[Any]) -> str:
    """
    Read the text an application wrote into its output file.

    Parameters
    ----------
    file : Path or file
        The output of a command, as obtained from :func:`resolve_output()`.
        A file object is closed.

    Returns
    -------
    content : str
        The content of the file.

    Notes
    -----
    The application writes through a separate file descriptor, so the read
    buffer of a retained temporary file may still cache the original empty file.
    Hence, the file is reopened via its path.
    """
    if isinstance(file, Path):
        return file.read_bytes().decode()
    try:
        with open(file.name, "rb") as input_file:
            return input_file.read().decode()
    finally:
        file.close()


def write_fasta(file: IO[str], sequences: Mapping[str, str | Sequence]) -> None:
    """
    Write sequences into a FASTA file and flush it.

    Parameters
    ----------
    file : text file
        The file to write to.
    sequences : mapping of str to str or Sequence
        Sequence identifiers mapped to the respective sequence.
    """
    FastaFile.write_iter(
        file,
        ((identifier, str(sequence)) for identifier, sequence in sequences.items()),
    )
    file.flush()


def get_identifier(header: str) -> str:
    """
    Get the identifier of a FASTA header, i.e. its first word.

    Parameters
    ----------
    header : str
        The FASTA header without the leading ``>``.

    Returns
    -------
    identifier : str
        The first whitespace-separated word of the header.
    """
    words = header.split(maxsplit=1)
    return words[0] if words else ""


def alignment_from_cigar(
    cigar: str,
    query: Sequence,
    target: Sequence,
    query_start: int,
    target_start: int,
) -> Alignment:
    """
    Create the alignment of a search hit from its *CIGAR* string.

    Parameters
    ----------
    cigar : str
        The *CIGAR* string, where an insertion is a query symbol that is absent
        in the target.
    query, target : Sequence
        The complete sequences.
    query_start, target_start : int
        The zero-based position where the alignment starts in the respective
        sequence.

    Returns
    -------
    alignment : Alignment
        The local alignment, with the query as first sequence.
    """
    alignment = read_alignment_from_cigar(cigar, 0, target, query)[:, ::-1]
    alignment.trace[alignment.trace[:, 0] != -1, 0] += query_start
    alignment.trace[alignment.trace[:, 1] != -1, 1] += target_start
    return alignment
