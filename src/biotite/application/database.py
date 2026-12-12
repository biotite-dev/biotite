from __future__ import annotations

__name__ = "biotite.application"
__author__ = "Patrick Kunzmann"
__all__ = ["Database"]

import copy
import shutil
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Generic, Self, TypeGuard, TypeVar

if TYPE_CHECKING:
    from biotite.application.localapp import LocalApp

T = TypeVar("T", bound="LocalApp")


class Database(Generic[T]):
    """
    The base class for databases written by a :class:`LocalApp`.

    A database is represented by a directory containing the files of exactly one
    database.
    If no path is given, the directory is temporary and is removed when this
    object is discarded.
    Use :meth:`copy()` or :meth:`move()` to make it persistent.

    Parameters
    ----------
    app : LocalApp
        The application the database is compatible with.
    path : path-like, optional
        The database directory. By default, a temporary directory is created.

    Attributes
    ----------
    path : Path
        The database directory.
    name : Path
        The path passed to the command line program.
    """

    def __init__(
        self,
        app: T,
        path: PathLike[str] | str | None = None,
    ) -> None:
        self._app_type = type(app)
        self._parent: Database[Any] | None = None
        if path is None:
            self._temporary_directory = TemporaryDirectory(prefix=f"{app.path.name}_")
            self._path = Path(self._temporary_directory.name)
        else:
            self._temporary_directory = None
            self._path = Path(path)
            self._path.mkdir(exist_ok=True, parents=True)

    @property
    def path(self) -> Path:
        """
        The database directory.

        Returns
        -------
        path : Path
            The database directory.
        """
        return self._path

    @property
    def name(self) -> Path:
        """
        The path passed to the command line program.

        ABSTRACT: Override when inheriting.

        Returns
        -------
        name : Path
            The path within the database directory, that identifies the
            database for the command line program.
        """
        raise NotImplementedError()

    def set_parent(self, parent: Database[Any]) -> None:
        """
        Keep the owner of this database's directory alive.

        Some databases are views of files in another database's directory.
        If that directory is temporary, retaining its owner prevents premature
        deletion while the view is still in use.

        Parameters
        ----------
        parent : Database
            The database that owns the shared directory.
        """
        self._parent = parent

    def copy(self, destination: PathLike[str] | str, force: bool = False) -> Self:
        """
        Copy the database into a persistent directory.

        Parameters
        ----------
        destination : path-like
            The destination directory.
        force : bool, optional
            If true, replace a non-empty destination.

        Returns
        -------
        database : Database
            A persistent copy with the same concrete type and metadata.
        """
        destination = Path(destination)
        _prepare_destination(destination, force)
        shutil.copytree(self._path, destination)
        clone = copy.copy(self)
        clone._path = destination
        clone._temporary_directory = None
        return clone

    def move(self, destination: PathLike[str] | str, force: bool = False) -> None:
        """
        Move the database into a persistent directory.

        Parameters
        ----------
        destination : path-like
            The destination directory.
        force : bool, optional
            If true, replace a non-empty destination.
        """
        destination = Path(destination)
        _prepare_destination(destination, force)
        source = self._path
        source.rename(destination)
        if self._temporary_directory is not None:
            # The directory was moved, so cleanup only detaches the finalizer.
            self._temporary_directory.cleanup()
        self._temporary_directory = None
        self._path = destination

    def is_compatible_with(self, app: LocalApp) -> TypeGuard[T]:
        """
        Check whether the database can be used by the given application.

        Parameters
        ----------
        app : LocalApp
            The application to check.

        Returns
        -------
        compatible : bool
            True if the database and application have the same concrete type.
        """
        return self._app_type is type(app)


def _prepare_destination(destination: Path, force: bool) -> None:
    """
    Ensure that `destination` can be populated.
    """
    if destination.exists():
        is_empty_directory = destination.is_dir() and not any(destination.iterdir())
        if not force and not is_empty_directory:
            raise FileExistsError(f"'{destination}' already exists")
        if destination.is_dir():
            shutil.rmtree(destination)
        else:
            destination.unlink()
    destination.parent.mkdir(exist_ok=True, parents=True)
