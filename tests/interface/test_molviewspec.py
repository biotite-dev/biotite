import base64
import io
import json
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


def _table(file, node):
    assert node["params"]["schema"] == "atom"
    return file.block[node["params"]["category_name"]]


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("pdb_id", PDB_IDS)
def test_selection(pdb_id, seed, compress):
    """
    The atoms referenced by the serialized state should be those selected by the
    masks of randomly created representations, colors, labels and tooltips.
    This requires that the atom order in the embedded structure is the same as in
    the input structure.
    Identical masks should not be stored twice.
    This should hold irrespective of whether the embedded structure is compressed.
    """
    N_COLORS = 3

    atoms = _load(pdb_id, model=1)
    rng = np.random.default_rng(seed)
    # Mix scattered atoms and contiguous ranges to cover both index encodings
    scattered_mask = rng.random(atoms.array_length()) < rng.random()
    start, stop = np.sort(rng.integers(0, atoms.array_length(), size=2))
    range_mask = np.zeros(atoms.array_length(), dtype=bool)
    range_mask[start : stop + 1] = True
    color_names = ["red", "#00ff00", (0.0, 0.0, 1.0)]
    color_masks = [
        range_mask & (rng.random(atoms.array_length()) < 0.5) for _ in range(N_COLORS)
    ]
    label_texts = [f"atom {i}" for i in np.where(scattered_mask)[0]]

    snapshot = mvs.Snapshot(atoms)
    snapshot.add_representation(mvs.BallAndStick(scattered_mask))
    snapshot.add_representation(
        mvs.Surface(
            range_mask,
            colors=[mvs.Color(c, m) for c, m in zip(color_names, color_masks)],
        )
    )
    snapshot.add_label(mvs.AtomLabels(label_texts, scattered_mask))
    snapshot.add_tooltip(mvs.Tooltip("tooltip", range_mask))
    state = mvs.MolView(snapshot).serialize(compress=compress)
    # The state must be convertible into JSON
    root = json.loads(json.dumps(state))["root"]
    file = _embedded_file(root)

    test_atoms = pdbx.get_structure(file, model=1)
    assert test_atoms.atom_name.tolist() == atoms.atom_name.tolist()
    # The compression is slightly lossy
    assert np.allclose(test_atoms.coord, atoms.coord, atol=1e-3)

    components = _nodes(root, "component_from_source")
    test_masks = []
    for component in components:
        mask = np.zeros(atoms.array_length(), dtype=bool)
        mask[_table(file, component)["atom_index"].as_array(int)] = True
        test_masks.append(mask)
    ref_masks = [scattered_mask, range_mask, range_mask]
    ref_masks = [mask for mask in ref_masks if mask.any()]
    assert len(test_masks) == len(ref_masks)
    for test_mask, ref_mask in zip(test_masks, ref_masks):
        assert np.array_equal(test_mask, ref_mask)
    # The surface and the tooltip share the same selection
    n_selections = sum(
        name.startswith("biotite_selection") for name in file.block.keys()
    )
    assert n_selections == len({mask.tobytes() for mask in ref_masks})

    # Later colors override earlier ones
    ref_colors = np.full(atoms.array_length(), "", dtype=object)
    for color, mask in zip(["red", "#00ff00", "#0000ff"], color_masks):
        ref_colors[mask] = color
    test_colors = np.full(atoms.array_length(), "", dtype=object)
    for node in _nodes(root, "color_from_source"):
        table = _table(file, node)
        test_colors[table["atom_index"].as_array(int)] = table["color"].as_array(str)
    assert test_colors.tolist() == ref_colors.tolist()

    if scattered_mask.any():
        (node,) = _nodes(root, "label_from_source")
        table = _table(file, node)
        assert (
            table["atom_index"].as_array(int).tolist()
            == np.where(scattered_mask)[0].tolist()
        )
        assert table["label"].as_array(str).tolist() == label_texts


@pytest.mark.parametrize("n_models", [1, 3, 10])
def test_snapshots(n_models):
    """
    Each snapshot of a view should embed its own structure in a data block with
    the given name and should have the tree and metadata defined for it.
    A view with a single snapshot should be serialized as single state, that
    inherits the title of the snapshot.
    """
    atoms = _load("1l2y")[:n_models]
    snapshots = []
    for i, model in enumerate(atoms):
        snapshot = mvs.Snapshot(model, f"model_{i}", title=f"title_{i}", duration=0.5)
        snapshot.add_representation(mvs.Cartoon(colors=[mvs.Color("red")]))
        if i % 2 == 0:
            # The tree may be different for each snapshot
            snapshot.add_representation(mvs.Line(model.res_name == "TRP"))
        snapshots.append(snapshot)
    view = mvs.MolView(snapshots, description="description")
    assert view.snapshots == tuple(snapshots)
    state = view.serialize()

    assert state["metadata"]["description"] == "description"
    if n_models == 1:
        assert state["kind"] == "single"
        assert state["metadata"]["title"] == "title_0"
        roots = [state["root"]]
    else:
        assert state["kind"] == "multiple"
        assert "title" not in state["metadata"]
        states = state["snapshots"]
        assert len({s["metadata"]["key"] for s in states}) == n_models
        assert [s["metadata"]["title"] for s in states] == [
            f"title_{i}" for i in range(n_models)
        ]
        assert all(s["metadata"]["duration_ms"] == 500 for s in states)
        roots = [s["root"] for s in states]
    assert len(roots) == n_models
    for i, (root, model) in enumerate(zip(roots, atoms)):
        file = _embedded_file(root)
        assert list(file.keys()) == [f"model_{i}"]
        test_model = pdbx.get_structure(file)
        assert test_model.stack_depth() == 1
        assert np.allclose(test_model.coord[0], model.coord)
        assert [node["params"]["type"] for node in _nodes(root, "representation")] == (
            ["cartoon", "line"] if i % 2 == 0 else ["cartoon"]
        )


@pytest.mark.parametrize("n_models", [1, 4])
def test_from_models(n_models):
    """
    :meth:`MolView.from_model()` and :meth:`MolView.from_models()` should give the
    same state as creating the snapshots explicitly.
    """
    stack = _load("1l2y")[:n_models]
    ref_view = mvs.MolView([mvs.Snapshot(model, "name", duration=2) for model in stack])
    if n_models == 1:
        test_view = mvs.MolView.from_model(stack[0], "name")
    else:
        test_view = mvs.MolView.from_models(stack, "name", duration=2)
    assert len(test_view.snapshots) == n_models
    for view in (ref_view, test_view):
        for snapshot in view.snapshots:
            snapshot.add_representation(mvs.Cartoon())

    ref_state = ref_view.serialize()
    test_state = test_view.serialize()
    ref_state["metadata"]["timestamp"] = test_state["metadata"]["timestamp"] = ""
    assert test_state == ref_state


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


def test_primitives():
    """
    Primitives should be grouped by their opacity and use the parameter names
    from the *MolViewSpec* schema.
    """
    snapshot = mvs.Snapshot(_load("1l2y", model=1))
    snapshot.add_primitive(
        mvs.Text(position=[1, 2, 3], text="text", size=2, color="red")
    )
    snapshot.add_primitive(mvs.Tube(start=[0, 0, 0], end=[1, 1, 1], opacity=0.5))
    snapshot.add_primitive(mvs.Box(center=np.zeros(3), color=(1.0, 0.0, 0.0)))
    snapshot.add_primitive(mvs.Ellipsoid(center=[0, 0, 0], radius=2, opacity=0.5))
    root = json.loads(json.dumps(mvs.MolView(snapshot).serialize()))["root"]

    groups = {
        group["params"]["opacity"]: [child["params"] for child in group["children"]]
        for group in _nodes(root, "primitives")
    }
    assert [[p["kind"] for p in groups[opacity]] for opacity in (1.0, 0.5)] == [
        ["label", "box"],
        ["tube", "ellipsoid"],
    ]
    assert groups[1.0][0] == {
        "kind": "label",
        "position": [1.0, 2.0, 3.0],
        "text": "text",
        "label_size": 2,
        "label_color": "red",
    }
    assert groups[1.0][1]["face_color"] == "#ff0000"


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
    with pytest.raises(TypeError):
        mvs.Cartoon(np.where(ca_mask)[0])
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


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("pdb_id", PDB_IDS)
def test_element_colors(pdb_id, seed):
    """
    The colors from :func:`element_colors()` should cover each selected atom
    exactly once, with all atoms of the same color having the same element.
    Custom colors should take precedence.
    """
    atoms = _load(pdb_id, model=1)
    mask = np.random.default_rng(seed).random(atoms.array_length()) < 0.5

    colors = mvs.element_colors(atoms, mask, colors={"C": "green"})

    assert np.array_equal(np.sum([color.mask for color in colors], axis=0), mask)
    for color in colors:
        (element,) = np.unique(atoms.element[color.mask])
        assert (color.color == "green") == (element == "C")
    # The colors should be accepted by a representation with the same mask
    snapshot = mvs.Snapshot(atoms)
    snapshot.add_representation(mvs.Line(mask, colors=colors))
