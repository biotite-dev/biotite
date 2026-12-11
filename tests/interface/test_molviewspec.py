import base64
import io
import numpy as np
import pytest
import biotite.interface.molviewspec as mvs
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
from tests.util import data_dir

PDB_IDS = ["1l2y", "1gya", "3o5r", "5ugo"]


def _load(pdb_id, model=None):
    file = pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / f"{pdb_id}.bcif")
    return pdbx.get_structure(file, model=model, include_bonds=True)


def _nodes(node, kind):
    """
    Recursively find all nodes of the given kind.
    """
    found = [node] if node["kind"] == kind else []
    for child in node.get("children", []):
        found += _nodes(child, kind)
    return found


def _embedded_file(root):
    (download,) = _nodes(root, "download")
    prefix = "data:application/octet-stream;base64,"
    assert download["params"]["url"].startswith(prefix)
    data = base64.b64decode(download["params"]["url"][len(prefix) :])
    return pdbx.BinaryCIFFile.read(io.BytesIO(data))


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("pdb_id", PDB_IDS)
def test_selection(pdb_id, seed):
    """
    Identical masks should not be stored twice in the serialized state:
    Elements using the same mask should reference the same selection, which
    contains the atoms of the mask.
    """
    N_USES = 3

    atoms = _load(pdb_id, model=1)
    rng = np.random.default_rng(seed)
    masks = [
        rng.random(atoms.array_length()) < rng.uniform(0.1, 0.9)
        for _ in range(rng.integers(1, 5))
    ]

    snapshot = mvs.Snapshot(atoms)
    for mask in masks:
        snapshot.add_representation(mvs.BallAndStick(mask))
        # An equal mask is sufficient, it needs not to be the same object
        snapshot.add_representation(mvs.Surface(mask.copy()))
        snapshot.add_tooltip(mvs.Tooltip("tooltip", mask))
    root = mvs.MolView(snapshot).serialize()["root"]
    file = _embedded_file(root)

    category_names = [
        node["params"]["category_name"]
        for node in _nodes(root, "component_from_source")
    ]
    assert len(category_names) == N_USES * len(masks)
    assert len(set(category_names)) == len(masks)
    for mask in masks:
        (category_name,) = {
            name
            for name in category_names
            if np.array_equal(
                file.block[name]["atom_index"].as_array(int), np.where(mask)[0]
            )
        }
        assert category_names.count(category_name) == N_USES


@pytest.mark.parametrize(
    "representation",
    [
        mvs.Cartoon(tubular_helices=True),
        mvs.Backbone(),
        mvs.BallAndStick(ignore_hydrogens=True),
        mvs.Line(),
        mvs.Spacefill(size_factor=0.5),
        mvs.Surface(surface_type="gaussian", opacity=0.5),
        mvs.Putty(size_theme="uncertainty"),
        mvs.Carbohydrate(),
    ],
    ids=lambda representation: type(representation).__name__,
)
def test_representation_params(representation):
    """
    All fields specific for a representation should appear as node parameters,
    while the opacity is given as separate child node.
    """
    snapshot = mvs.Snapshot(_load("1l2y", model=1))
    snapshot.add_representation(representation)
    (node,) = _nodes(mvs.MolView(snapshot).serialize()["root"], "representation")

    assert node["params"]["type"] == representation.name
    assert node["params"]["size_factor"] == representation.size_factor
    for name, value in node["params"].items():
        if name != "type":
            assert getattr(representation, name) == value
    opacities = [n["params"]["opacity"] for n in _nodes(node, "opacity")]
    assert opacities == ([] if representation.opacity == 1 else [0.5])


@pytest.mark.parametrize(
    "camera",
    [
        mvs.Camera(target=[0, 0, 0], position=[0, 0, 10]),
        mvs.Focus(direction=[1, 0, 0]),
        mvs.Focus(np.arange(304) < 10, radius_factor=2),
    ],
    ids=["camera", "focus_all", "focus_mask"],
)
def test_camera(camera):
    """
    The camera should be a child of the root, unless it focuses specific atoms.
    """
    snapshot = mvs.Snapshot(_load("1l2y", model=1))
    snapshot.camera = camera
    snapshot.canvas = mvs.Canvas((0.0, 0.0, 0.0))
    root = mvs.MolView(snapshot).serialize()["root"]

    kind = "camera" if isinstance(camera, mvs.Camera) else "focus"
    (node,) = _nodes(root, kind)
    is_global = node in root["children"]
    assert is_global == (getattr(camera, "mask", None) is None)
    (canvas,) = _nodes(root, "canvas")
    assert canvas["params"]["background_color"] == "#000000"


def test_invalid_masks():
    """
    Masks that do not fit the structure or colors that are not part of the
    representation should be rejected.
    """
    atoms = _load("1l2y", model=1)
    snapshot = mvs.Snapshot(atoms)
    short_mask = np.ones(atoms.array_length() - 1, dtype=bool)
    ca_mask = atoms.atom_name == "CA"

    with pytest.raises(IndexError):
        snapshot.add_representation(mvs.Cartoon(short_mask))
    with pytest.raises(IndexError):
        snapshot.add_representation(mvs.Cartoon(colors=[mvs.Color("red", short_mask)]))
    with pytest.raises(ValueError, match="not part of the representation"):
        snapshot.add_representation(
            mvs.Cartoon(ca_mask, colors=[mvs.Color("red", ~ca_mask)])
        )
    with pytest.raises(IndexError):
        snapshot.add_label(mvs.Label("text", short_mask))
    with pytest.raises(ValueError, match="texts were given"):
        snapshot.add_label(mvs.AtomLabels(["a", "b"], ca_mask))
    with pytest.raises(IndexError):
        snapshot.add_tooltip(mvs.Tooltip("text", short_mask))
    assert len(snapshot.representations) == 0


@pytest.mark.parametrize(
    "color, ref",
    [
        ("red", "red"),
        ("#A0b1C2", "#A0b1C2"),
        ((1.0, 0.5, 0.0), "#ff8000"),
        # Opaque colors with alpha channel, as in `biotite.colors`
        ("#6fe04cff", "#6fe04c"),
        ("#6fe04c80", None),
        ("no_color", None),
        ("#12345", None),
        ((2.0, 0.0, 0.0), None),
    ],
)
def test_color(color, ref):
    """
    Colors should be converted into color names or hexadecimal codes, and invalid
    colors should be rejected.
    """
    if ref is None:
        with pytest.raises(ValueError):
            mvs.Color(color)
    else:
        snapshot = mvs.Snapshot(struc.array([struc.Atom([0, 0, 0], element="C")]))
        snapshot.add_representation(mvs.Spacefill(colors=[mvs.Color(color)]))
        (node,) = _nodes(mvs.MolView(snapshot).serialize()["root"], "color")
        assert node["params"]["color"] == ref
