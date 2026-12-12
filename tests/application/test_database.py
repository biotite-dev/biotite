from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pytest
import biotite.application.diamond as diamond
import biotite.application.mmseqs as mmseqs


def _random_suffix(rng):
    length = int(rng.integers(0, 9))
    return "".join(rng.choice(list("_abcdefghijklmnopqrstuvwxyz"), size=length))


def _mmseqs_database(database_type):
    """
    Get a function creating an MMseqs2 database of the given type.
    """

    def create(rng):
        app = mmseqs.MMseqsApp("true")
        suffix = _random_suffix(rng)
        if database_type is mmseqs.AlignmentDatabase:
            sequence_db = mmseqs.SequenceDatabase(app)
            database = database_type(app, sequence_db, sequence_db, suffix=suffix)
        else:
            database = database_type(app, suffix=suffix)
        return database, app, mmseqs.FoldseekApp("true")

    return create


def _diamond_database(database_type):
    """
    Get a function creating a DIAMOND database of the given type.
    """

    def create(rng):
        app = diamond.DiamondApp("true")
        if database_type is diamond.AlignmentArchive:
            genetic_code = int(rng.integers(1, 7))
            database = database_type(app, diamond.SequenceDatabase(app), genetic_code)
        else:
            database = database_type(app)
        return database, app, mmseqs.MMseqsApp("true")

    return create


# Functions that take a random number generator and return a database,
# an application it is compatible with and one it is incompatible with
CREATE_DATABASE = {
    "mmseqs-sequence": _mmseqs_database(mmseqs.SequenceDatabase),
    "mmseqs-alignment": _mmseqs_database(mmseqs.AlignmentDatabase),
    "mmseqs-msa": _mmseqs_database(mmseqs.MSADatabase),
    "mmseqs-profile": _mmseqs_database(mmseqs.ProfileDatabase),
    "diamond-sequence": _diamond_database(diamond.SequenceDatabase),
    "diamond-archive": _diamond_database(diamond.AlignmentArchive),
}
# The attributes that refer to objects a database depends on
METADATA = ["query_db", "target_db", "genetic_code"]


@pytest.fixture(params=CREATE_DATABASE.values(), ids=CREATE_DATABASE.keys())
def create_database(request):
    return request.param


@pytest.mark.parametrize("seed", range(5))
def test_copy_preserves_database_properties(create_database, seed):
    """
    Copying any database type preserves its type, content, compatibility and metadata.
    """
    rng = np.random.default_rng(seed)
    database, app, incompatible_app = create_database(rng)
    content = rng.bytes(int(rng.integers(0, 257)))
    database.name.write_bytes(content)

    persistent_directory = TemporaryDirectory()
    destination = Path(persistent_directory.name) / "copied"
    copied = database.copy(destination)

    assert type(copied) is type(database)
    assert copied.path == destination
    assert copied.name.read_bytes() == content
    assert copied.name.name == database.name.name
    assert copied.is_compatible_with(app)
    assert not copied.is_compatible_with(incompatible_app)
    for attribute in METADATA:
        if hasattr(database, attribute):
            assert getattr(copied, attribute) is getattr(database, attribute)


@pytest.mark.parametrize("seed", range(5))
def test_move_preserves_database_properties(create_database, seed):
    """
    Moving any database type changes only its storage location and persistence.
    """
    rng = np.random.default_rng(seed)
    database, app, _ = create_database(rng)
    content = rng.bytes(int(rng.integers(0, 257)))
    old_path = database.path
    file_name = database.name.name
    metadata = {
        attribute: getattr(database, attribute)
        for attribute in METADATA
        if hasattr(database, attribute)
    }
    database.name.write_bytes(content)
    persistent_directory = TemporaryDirectory()
    destination = Path(persistent_directory.name) / "moved"

    database.move(destination)

    assert database.path == destination
    assert database.name.name == file_name
    assert database.name.read_bytes() == content
    assert not old_path.exists()
    assert database.is_compatible_with(app)
    for attribute, value in metadata.items():
        assert getattr(database, attribute) is value

    del database
    assert destination.exists()


@pytest.mark.parametrize("force", [False, True])
def test_existing_destination(create_database, force):
    """
    A populated destination is replaced exactly when `force` is true.
    """
    database, _, _ = create_database(np.random.default_rng(0))
    database.name.touch()
    persistent_directory = TemporaryDirectory()
    destination = Path(persistent_directory.name) / "destination"
    destination.mkdir()
    (destination / "existing").touch()

    if force:
        copied = database.copy(destination, force=True)
        assert copied.name.exists()
        assert not (destination / "existing").exists()
    else:
        with pytest.raises(FileExistsError):
            database.copy(destination)


def test_temporary_database_cleanup(create_database):
    """
    A temporary database directory follows the lifetime of its result object.
    """
    database, _, _ = create_database(np.random.default_rng(0))
    path = database.path
    assert path.exists()
    del database
    assert not path.exists()


def test_parent_keeps_temporary_database_alive():
    """
    A database view keeps the owner of its shared temporary directory alive.
    """
    app = mmseqs.MMseqsApp("true")
    parent = mmseqs.SequenceDatabase(app)
    path = parent.path
    child = mmseqs.SequenceDatabase(app, path, suffix="_child")
    child.set_parent(parent)

    del parent
    assert path.exists()

    del child
    assert not path.exists()
