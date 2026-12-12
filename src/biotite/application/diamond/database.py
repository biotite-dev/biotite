from __future__ import annotations

__name__ = "biotite.application.diamond"
__author__ = "Patrick Kunzmann"
__all__ = ["Database", "SequenceDatabase", "AlignmentArchive"]

from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar
from biotite.application.database import Database as BaseDatabase

if TYPE_CHECKING:
    from biotite.application.diamond.app import DiamondApp


class Database(BaseDatabase["DiamondApp"]):
    """
    A file written by *DIAMOND*.

    A database is represented by a directory containing a single file.
    If no path is given, the directory is temporary and is removed when this
    object is discarded.
    Use :meth:`copy()` or :meth:`move()` to make it persistent.

    Parameters
    ----------
    app : DiamondApp
        The application the database is compatible with.
    path : path-like, optional
        The database directory. By default, a temporary directory is created.

    Attributes
    ----------
    path : Path
        The database directory.
    name : Path
        The database file passed to the command line program.
    """

    _extension: ClassVar[str] = ""

    @property
    def name(self) -> Path:
        """
        The database file passed to the command line program.

        Returns
        -------
        name : Path
            The path to the database file.
        """
        return self._path / f"database{self._extension}"


class SequenceDatabase(Database):
    """
    A *DIAMOND* database of protein sequences (``.dmnd``).
    """

    _extension = ".dmnd"


class AlignmentArchive(Database):
    """
    A *DIAMOND alignment archive* (``.daa``), containing the hits of a search.

    Parameters
    ----------
    app : DiamondApp
        The application the archive is compatible with.
    target_db : SequenceDatabase
        The target database that was searched.
    genetic_code : int, optional
        The *NCBI* identifier of the genetic code the queries were translated
        with.
        Must be ``None``, if the queries are protein sequences.
    path : path-like, optional
        The archive directory. By default, a temporary directory is created.
    """

    _extension = ".daa"

    def __init__(
        self,
        app: DiamondApp,
        target_db: SequenceDatabase,
        genetic_code: int | None = None,
        path: PathLike[str] | str | None = None,
    ) -> None:
        super().__init__(app, path)
        self._target_db = target_db
        self._genetic_code = genetic_code

    @property
    def target_db(self) -> SequenceDatabase:
        """
        The target database that was searched.

        Returns
        -------
        target_db : SequenceDatabase
            The target database.
        """
        return self._target_db

    @property
    def genetic_code(self) -> int | None:
        """
        The genetic code the queries were translated with.

        Returns
        -------
        genetic_code : int or None
            The *NCBI* identifier of the genetic code.
            ``None``, if the queries are protein sequences.
        """
        return self._genetic_code
