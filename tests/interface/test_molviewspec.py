import base64
import io
import json
import jsonschema
import numpy as np
import pytest
import biotite
import biotite.interface.molviewspec as mvs
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
from tests.util import data_dir

# 1l2y has 304 atoms
_N_ATOMS = 304
_FIRST_HALF = np.arange(_N_ATOMS) < _N_ATOMS // 2
_EVERY_THIRD = np.arange(_N_ATOMS) % 3 == 0
_SINGLE_ATOM = np.arange(_N_ATOMS) == 42
_NO_ATOM = np.zeros(_N_ATOMS, dtype=bool)
_VERTICES = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
# The elements of a snapshot for each test case
_SNAPSHOT_CASES = {
    "empty": {},
    "cartoon": {"representations": [mvs.Cartoon()]},
    "cartoon_tubular": {"representations": [mvs.Cartoon(tubular_helices=True)]},
    "backbone": {"representations": [mvs.Backbone(size_factor=2.5)]},
    "ball_and_stick": {"representations": [mvs.BallAndStick(ignore_hydrogens=True)]},
    "line": {"representations": [mvs.Line(ignore_hydrogens=True, size_factor=0.1)]},
    "spacefill": {"representations": [mvs.Spacefill(ignore_hydrogens=True)]},
    "surface_molecular": {"representations": [mvs.Surface()]},
    "surface_gaussian": {
        "representations": [mvs.Surface(surface_type="gaussian", ignore_hydrogens=True)]
    },
    "putty_uniform": {"representations": [mvs.Putty()]},
    "putty_uncertainty": {"representations": [mvs.Putty(size_theme="uncertainty")]},
    "carbohydrate": {"representations": [mvs.Carbohydrate()]},
    "opacity_transparent": {"representations": [mvs.Surface(opacity=0.5)]},
    "opacity_invisible": {"representations": [mvs.Surface(opacity=0)]},
    "mask": {"representations": [mvs.Cartoon(_FIRST_HALF)]},
    "mask_single_atom": {"representations": [mvs.Spacefill(_SINGLE_ATOM)]},
    "mask_no_atom": {"representations": [mvs.Spacefill(_NO_ATOM)]},
    "mask_all_atoms": {"representations": [mvs.Line(~_NO_ATOM)]},
    "mask_shared": {
        "representations": [mvs.Cartoon(_FIRST_HALF), mvs.Line(_FIRST_HALF)],
        "tooltips": [mvs.Tooltip("first half", _FIRST_HALF)],
    },
    "many_representations": {
        "representations": [
            mvs.Cartoon(),
            mvs.Line(_FIRST_HALF),
            mvs.BallAndStick(_EVERY_THIRD),
            mvs.Surface(~_FIRST_HALF, opacity=0.3),
        ]
    },
    "color_name": {"representations": [mvs.Cartoon(colors=[mvs.Color("red")])]},
    "color_hex": {"representations": [mvs.Cartoon(colors=[mvs.Color("#A0b1C2")])]},
    "color_short_hex": {"representations": [mvs.Cartoon(colors=[mvs.Color("#abc")])]},
    "color_rgb": {
        "representations": [mvs.Cartoon(colors=[mvs.Color((1.0, 0.5, 0.0))])]
    },
    "color_rgb_extremes": {
        "representations": [
            mvs.Cartoon(colors=[mvs.Color((0, 0, 0)), mvs.Color((1, 1, 1))])
        ]
    },
    "color_biotite": {
        "representations": [
            mvs.Cartoon(colors=[mvs.Color(biotite.colors["dimorange"])])
        ]
    },
    "color_mask": {
        "representations": [mvs.Cartoon(colors=[mvs.Color("red", _FIRST_HALF)])]
    },
    "color_mask_no_atom": {
        "representations": [mvs.Cartoon(colors=[mvs.Color("red", _NO_ATOM)])]
    },
    "color_overlapping": {
        "representations": [
            mvs.BallAndStick(
                colors=[
                    mvs.Color("lightgray"),
                    mvs.Color("red", _FIRST_HALF),
                    mvs.Color((0.0, 0.0, 1.0), _EVERY_THIRD),
                    mvs.Color("#00ff00", _SINGLE_ATOM),
                ]
            )
        ]
    },
    "color_override": {
        # The uniform color overrides the preceding color for a part of the atoms
        "representations": [
            mvs.Cartoon(colors=[mvs.Color("red", _FIRST_HALF), mvs.Color("blue")])
        ]
    },
    "color_within_mask": {
        "representations": [
            mvs.Line(_FIRST_HALF, colors=[mvs.Color("red", _FIRST_HALF & _EVERY_THIRD)])
        ]
    },
    "label": {"labels": [mvs.Label("structure")]},
    "label_mask": {"labels": [mvs.Label("first half", _FIRST_HALF)]},
    "label_no_atom": {"labels": [mvs.Label("nothing", _NO_ATOM)]},
    "label_special_characters": {"labels": [mvs.Label('"Å" \\ <b>\n\u03b1')]},
    "label_empty_text": {"labels": [mvs.Label("")]},
    "atom_labels": {"labels": [mvs.AtomLabels([str(i) for i in range(_N_ATOMS)])]},
    "atom_labels_mask": {
        "labels": [
            mvs.AtomLabels(
                [str(i) for i in range(np.count_nonzero(_EVERY_THIRD))], _EVERY_THIRD
            )
        ]
    },
    "atom_labels_no_atom": {"labels": [mvs.AtomLabels([], _NO_ATOM)]},
    "many_labels": {
        "labels": [
            mvs.Label("a"),
            mvs.Label("b", _FIRST_HALF),
            mvs.AtomLabels(["c"], _SINGLE_ATOM),
        ]
    },
    "tooltip": {"tooltips": [mvs.Tooltip("structure")]},
    "tooltip_mask": {"tooltips": [mvs.Tooltip("first half", _FIRST_HALF)]},
    "tooltip_no_atom": {"tooltips": [mvs.Tooltip("nothing", _NO_ATOM)]},
    "many_tooltips": {"tooltips": [mvs.Tooltip("a"), mvs.Tooltip("b", _EVERY_THIRD)]},
    "text": {"primitives": [mvs.Text(position=[1, 2, 3], text="text")]},
    "text_full": {
        "primitives": [
            mvs.Text(
                position=np.array([1.5, -2, 3]),
                text="text",
                size=2,
                offset=0.5,
                color="red",
                opacity=0.5,
            )
        ]
    },
    "tube": {"primitives": [mvs.Tube(start=[0, 0, 0], end=[1, 1, 1])]},
    "tube_full": {
        "primitives": [
            mvs.Tube(
                start=[0, 0, 0],
                end=[1, 1, 1],
                radius=0.2,
                dash_length=0.5,
                tooltip="tube",
                color=(0.0, 0.5, 1.0),
                opacity=0.5,
            )
        ]
    },
    "arrow": {"primitives": [mvs.Arrow(start=[0, 0, 0], end=[1, 1, 1])]},
    "arrow_full": {
        "primitives": [
            mvs.Arrow(
                start=[0, 0, 0],
                end=[1, 1, 1],
                tube_radius=0.2,
                tube_dash_length=0.5,
                show_start_cap=True,
                show_end_cap=False,
                start_cap_length=0.3,
                end_cap_length=0.3,
                start_cap_radius=0.4,
                end_cap_radius=0.4,
                tooltip="arrow",
                color="#00ff00",
                opacity=0.5,
            )
        ]
    },
    "distance": {"primitives": [mvs.Distance(start=[0, 0, 0], end=[1, 1, 1])]},
    "distance_full": {
        "primitives": [
            mvs.Distance(
                start=[0, 0, 0],
                end=[1, 1, 1],
                radius=0.2,
                dash_length=0.5,
                label_template="{{distance}} Å",
                label_size=2,
                label_color="blue",
                color="red",
                opacity=0.5,
            )
        ]
    },
    "angle": {"primitives": [mvs.Angle(a=[1, 0, 0], b=[0, 0, 0], c=[0, 1, 0])]},
    "angle_full": {
        "primitives": [
            mvs.Angle(
                a=[1, 0, 0],
                b=[0, 0, 0],
                c=[0, 1, 0],
                label_template="{{angle}}",
                label_size=2,
                label_color="blue",
                show_vector=True,
                vector_radius=0.1,
                vector_color="red",
                show_section=True,
                section_radius=0.5,
                section_color="green",
                opacity=0.5,
            )
        ]
    },
    "sphere": {"primitives": [mvs.Ellipsoid(center=[0, 0, 0], radius=2)]},
    "ellipsoid": {"primitives": [mvs.Ellipsoid(center=[0, 0, 0])]},
    "ellipsoid_full": {
        "primitives": [
            mvs.Ellipsoid(
                center=[0, 0, 0],
                radius=[3, 2, 1],
                major_axis=[1, 0, 0],
                minor_axis=[0, 1, 0],
                tooltip="ellipsoid",
                color="red",
                opacity=0.5,
            )
        ]
    },
    "ellipse": {"primitives": [mvs.Ellipse(center=[0, 0, 0])]},
    "ellipse_full": {
        "primitives": [
            mvs.Ellipse(
                center=[0, 0, 0],
                major_axis=[1, 0, 0],
                minor_axis=[0, 1, 0],
                radius_major=2,
                radius_minor=1,
                as_circle=False,
                theta_start=0,
                theta_end=np.pi,
                tooltip="ellipse",
                color="red",
                opacity=0.5,
            )
        ]
    },
    "box": {"primitives": [mvs.Box(center=[0, 0, 0])]},
    "box_full": {
        "primitives": [
            mvs.Box(
                center=[0, 0, 0],
                extent=[1, 2, 3],
                show_faces=False,
                show_edges=True,
                edge_radius=0.1,
                edge_color="black",
                tooltip="box",
                color="red",
                opacity=0.5,
            )
        ]
    },
    "lines": {"primitives": [mvs.Lines(vertices=_VERTICES, indices=[[0, 1], [2, 3]])]},
    "lines_full": {
        "primitives": [
            mvs.Lines(
                vertices=np.array(_VERTICES, dtype=np.float32),
                indices=np.array([[0, 1], [2, 3]], dtype=np.int64),
                width=2,
                tooltip="lines",
                color="red",
                opacity=0.5,
            )
        ]
    },
    "mesh": {"primitives": [mvs.Mesh(vertices=_VERTICES, indices=[[0, 1, 2]])]},
    "mesh_full": {
        "primitives": [
            mvs.Mesh(
                vertices=np.array(_VERTICES, dtype=np.float32),
                indices=np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int64),
                show_triangles=True,
                show_wireframe=True,
                wireframe_width=2,
                wireframe_color="black",
                tooltip="mesh",
                color="red",
                opacity=0.5,
            )
        ]
    },
    "many_primitives": {
        # Primitives are grouped by their opacity
        "primitives": [
            mvs.Text(position=[1, 2, 3], text="text"),
            mvs.Tube(start=[0, 0, 0], end=[1, 1, 1], opacity=0.5),
            mvs.Box(center=[0, 0, 0]),
            mvs.Ellipsoid(center=[0, 0, 0], radius=2, opacity=0.5),
            mvs.Arrow(start=[0, 0, 0], end=[1, 1, 1], opacity=0),
        ]
    },
    "camera": {"camera": mvs.Camera(target=[0, 0, 0], position=[0, 0, 10])},
    "camera_up": {
        "camera": mvs.Camera(
            target=np.zeros(3), position=np.array([0, 0, 10]), up=(1, 0, 0)
        )
    },
    "focus": {"camera": mvs.Focus()},
    "focus_direction": {"camera": mvs.Focus(direction=[1, 0, 0], up=[0, 0, 1])},
    "focus_radius": {"camera": mvs.Focus(radius_factor=0.5, radius_extent=3)},
    "focus_mask": {"camera": mvs.Focus(_FIRST_HALF)},
    "focus_mask_full": {
        "camera": mvs.Focus(
            _SINGLE_ATOM,
            direction=[1, 0, 0],
            up=[0, 0, 1],
            radius_factor=2,
            radius_extent=5,
        )
    },
    "focus_no_atom": {"camera": mvs.Focus(_NO_ATOM)},
    "numpy_scalars": {
        "representations": [
            mvs.Surface(opacity=np.float32(0.5)),
            mvs.BallAndStick(size_factor=np.float64(0.5)),
        ],
        "primitives": [
            mvs.Tube(start=[0, 0, 0], end=[1, 1, 1], opacity=np.float32(0.5))
        ],
        "camera": mvs.Focus(radius_factor=np.float32(0.5), radius_extent=np.int64(3)),
    },
    "canvas": {"canvas": mvs.Canvas()},
    "canvas_color_name": {"canvas": mvs.Canvas("black")},
    "canvas_color_hex": {"canvas": mvs.Canvas("#123456")},
    "canvas_color_rgb": {"canvas": mvs.Canvas((0.1, 0.2, 0.3))},
    "name": {"name": "1L2Y"},
    "name_special_characters": {"name": "TC5b miniprotein (Å)"},
    "title": {"title": "Title"},
    "description": {"description": "Some\n*description*"},
    "title_and_description": {"title": "Title", "description": "Description"},
    "everything": {
        "name": "1L2Y",
        "title": "Title",
        "description": "Description",
        "representations": [
            mvs.Cartoon(colors=[mvs.Color("lightgray"), mvs.Color("red", _FIRST_HALF)]),
            mvs.BallAndStick(_EVERY_THIRD, opacity=0.5, size_factor=0.5),
        ],
        "labels": [
            mvs.Label("label", _FIRST_HALF),
            mvs.AtomLabels(["atom"], _SINGLE_ATOM),
        ],
        "tooltips": [mvs.Tooltip("tooltip", _FIRST_HALF)],
        "primitives": [
            mvs.Text(position=[1, 2, 3], text="text"),
            mvs.Tube(start=[0, 0, 0], end=[1, 1, 1], opacity=0.5),
        ],
        "camera": mvs.Focus(_FIRST_HALF),
        "canvas": mvs.Canvas("black"),
    },
}
# The snapshot cases each snapshot of a view is created from,
# and the parameters of the view
_VIEW_CASES = {
    "one_snapshot": (["cartoon"], {}),
    "one_snapshot_title": (["cartoon"], {"title": "Title"}),
    "one_snapshot_both_titles": (["title_and_description"], {"title": "View"}),
    "two_snapshots": (["cartoon", "everything"], {}),
    "identical_snapshots": (["cartoon", "cartoon", "cartoon"], {}),
    "empty_snapshots": (["empty", "empty"], {}),
    "snapshot_titles": (["title", "description", "title_and_description"], {}),
    "view_title": (["cartoon", "line"], {"title": "Title"}),
    "view_description": (["cartoon", "line"], {"description": "Description"}),
    "view_and_snapshot_titles": (
        ["title", "title_and_description"],
        {"title": "Title", "description": "Description"},
    ),
    "all_snapshot_cases": (list(_SNAPSHOT_CASES), {}),
}
_DURATIONS = [None, 0, 0.5, 2]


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


def _snapshot(atoms, case, duration=None):
    """
    Create the snapshot for the given case from ``_SNAPSHOT_CASES``.
    """
    case = _SNAPSHOT_CASES[case]
    snapshot = mvs.Snapshot(
        atoms,
        case.get("name", "structure"),
        case.get("title"),
        case.get("description"),
        duration,
    )
    for representation in case.get("representations", []):
        snapshot.add_representation(representation)
    for label in case.get("labels", []):
        snapshot.add_label(label)
    for tooltip in case.get("tooltips", []):
        snapshot.add_tooltip(tooltip)
    for primitive in case.get("primitives", []):
        snapshot.add_primitive(primitive)
    snapshot.camera = case.get("camera")
    snapshot.canvas = case.get("canvas")
    return snapshot


def _views():
    """
    Create views that cover the features of the subpackage, including edge cases.
    All of them show 1l2y.
    """
    pdbx_file = pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / "1l2y.bcif")
    stack = pdbx.get_structure(pdbx_file, include_bonds=True)
    atoms = stack[0]
    assert atoms.array_length() == _N_ATOMS

    views = {case: mvs.MolView(_snapshot(atoms, case)) for case in _SNAPSHOT_CASES}
    for name, (cases, kwargs) in _VIEW_CASES.items():
        views[name] = mvs.MolView([_snapshot(atoms, case) for case in cases], **kwargs)
    for duration in _DURATIONS:
        views[f"duration_{duration}"] = mvs.MolView(
            [_snapshot(atoms, "cartoon", duration) for _ in range(2)]
        )
    views["mixed_durations"] = mvs.MolView(
        [_snapshot(atoms, "cartoon", duration) for duration in _DURATIONS]
    )
    views["from_atoms_array"] = mvs.MolView.from_atoms(atoms, "1L2Y", "Title")
    views["from_atoms_stack"] = mvs.MolView.from_atoms(stack, "1L2Y", duration=0.1)
    views["from_atoms_single_model_stack"] = mvs.MolView.from_atoms(stack[:1])
    views["from_atoms_iterable"] = mvs.MolView.from_atoms(
        [stack[0], stack[-1]], description="Description"
    )
    for snapshot in views["from_atoms_stack"].snapshots:
        snapshot.add_representation(mvs.Cartoon())
        snapshot.camera = mvs.Focus(_FIRST_HALF)
    return [pytest.param(view, id=name) for name, view in views.items()]


@pytest.fixture(scope="module")
def validator():
    with open(data_dir("interface") / "molviewspec.schema.json") as file:
        schema = json.load(file)
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("view", _views())
def test_schema(validator, view, compress):
    """
    The serialized state should be valid *MolViewSpec* for a variety of views:
    It should be convertible into JSON and comply with a JSON schema generated from
    the definitions used by *Mol**.
    """
    state = view.serialize(compress=compress)

    mvsj = json.dumps(state)
    validator.validate(json.loads(mvsj))


def test_selection():
    """
    Identical masks should not be stored twice in the serialized state:
    Elements using the same mask should reference the same selection, which
    contains the atoms of the mask.
    """
    N_MASKS = 4
    # The number of elements each mask is used for
    N_USES = 3

    pdbx_file = pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / "1l2y.bcif")
    atoms = pdbx.get_structure(pdbx_file, model=1, include_bonds=True)
    rng = np.random.default_rng(0)
    masks = [rng.random(atoms.array_length()) < 0.5 for _ in range(N_MASKS)]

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
    pdbx_file = pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / "1l2y.bcif")
    atoms = pdbx.get_structure(pdbx_file, model=1, include_bonds=True)
    snapshot = mvs.Snapshot(atoms)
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
    pdbx_file = pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / "1l2y.bcif")
    atoms = pdbx.get_structure(pdbx_file, model=1, include_bonds=True)
    snapshot = mvs.Snapshot(atoms)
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
    Masks that do not fit the structure, including masks with a second dimension, or
    colors that are not part of the representation should be rejected.
    """
    pdbx_file = pdbx.BinaryCIFFile.read(data_dir("structure") / "pdb" / "1l2y.bcif")
    atoms = pdbx.get_structure(pdbx_file, model=1, include_bonds=True)
    snapshot = mvs.Snapshot(atoms)
    n = atoms.array_length()
    short_mask = np.ones(n - 1, dtype=bool)
    ca_mask = atoms.atom_name == "CA"

    for mask in (short_mask, np.ones((n, 1), dtype=bool), np.ones((n, 2), dtype=bool)):
        with pytest.raises(IndexError):
            snapshot.add_representation(mvs.Cartoon(mask))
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
