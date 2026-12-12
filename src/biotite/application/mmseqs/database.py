from __future__ import annotations

__name__ = "biotite.application.mmseqs"
__author__ = "Patrick Kunzmann"
__all__ = [
    "Database",
    "SequenceDatabase",
    "AlignmentDatabase",
    "MSADatabase",
    "ProfileDatabase",
    "ClusterDatabase",
]

from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar
from biotite.application.database import Database as BaseDatabase

if TYPE_CHECKING:
    from biotite.application.mmseqs.app import MMseqsLikeApp

T = TypeVar("T", bound="MMseqsLikeApp")


class Database(BaseDatabase[T]):
    """
    A database produced by *MMseqs2* or *Foldseek*.

    A database is represented by a directory containing exactly one database
    prefix. If no path is given, the directory is temporary and is removed when
    this object is discarded. Use :meth:`copy()` or :meth:`move()` to make it
    persistent.

    Parameters
    ----------
    app : LocalApp
        The application the database is compatible with.
    path : path-like, optional
        The database directory. By default, a temporary directory is created.
    suffix : str, optional
        A suffix appended to the database prefix.

    Attributes
    ----------
    path : Path
        The database directory.
    name : Path
        The complete database prefix passed to the command line program.
    """

    def __init__(
        self,
        app: T,
        path: PathLike[str] | str | None = None,
        suffix: str = "",
    ) -> None:
        super().__init__(app, path)
        self._suffix = suffix

    @property
    def name(self) -> Path:
        """
        The complete database prefix passed to the command line program.

        Returns
        -------
        name : Path
            The complete database prefix.
        """
        return self._path / f"database{self._suffix}"


class SequenceDatabase(Database[T]):
    """
    An *MMseqs2* or *Foldseek* sequence database.
    """


class AlignmentDatabase(Database[T]):
    """
    A database of pairwise alignment results.

    Parameters
    ----------
    app : LocalApp
        The application the database is compatible with.
    query_db : SequenceDatabase or ProfileDatabase
        The query database used to create the alignments.
    target_db : SequenceDatabase
        The target database used to create the alignments.
    path : path-like, optional
        The database directory. By default, a temporary directory is created.
    suffix : str, optional
        A suffix appended to the database prefix.
    """

    def __init__(
        self,
        app: T,
        query_db: SequenceDatabase[T] | ProfileDatabase[T],
        target_db: SequenceDatabase[T],
        path: PathLike[str] | str | None = None,
        suffix: str = "",
    ) -> None:
        super().__init__(app, path, suffix)
        self._query_db = query_db
        self._target_db = target_db

    @property
    def query_db(self) -> SequenceDatabase[T] | ProfileDatabase[T]:
        """
        The query database used to create the alignments.

        Returns
        -------
        query_db : SequenceDatabase or ProfileDatabase
            The query database.
        """
        return self._query_db

    @property
    def target_db(self) -> SequenceDatabase[T]:
        """
        The target database used to create the alignments.

        Returns
        -------
        target_db : SequenceDatabase
            The target database.
        """
        return self._target_db


class MSADatabase(Database[T]):
    """
    A database of multiple sequence alignments.
    """


class ProfileDatabase(Database[T]):
    """
    A database of sequence profiles.

    A profile database can be used in place of a :class:`SequenceDatabase` as
    query in :meth:`MMseqsApp.search()`, which turns the search into a more
    sensitive profile-to-sequence search.
    """


class ClusterDatabase(Database[T]):
    """
    A database of sequence clusters.

    Each entry is keyed by the representative sequence of a cluster and lists
    its members.

    Parameters
    ----------
    app : LocalApp
        The application the database is compatible with.
    sequence_db : SequenceDatabase
        The sequence database that was clustered.
    path : path-like, optional
        The database directory. By default, a temporary directory is created.
    suffix : str, optional
        A suffix appended to the database prefix.
    """

    def __init__(
        self,
        app: T,
        sequence_db: SequenceDatabase[T],
        path: PathLike[str] | str | None = None,
        suffix: str = "",
    ) -> None:
        super().__init__(app, path, suffix)
        self._sequence_db = sequence_db

    @property
    def sequence_db(self) -> SequenceDatabase[T]:
        """
        The sequence database that was clustered.

        Returns
        -------
        sequence_db : SequenceDatabase
            The clustered sequence database.
        """
        return self._sequence_db
