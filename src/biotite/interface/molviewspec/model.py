from __future__ import annotations

__name__ = "biotite.interface.molviewspec"
__author__ = "Patrick Kunzmann"
__all__ = [
    "MolView",
    "Label",
    "AtomLabels",
    "Tooltip",
    "Camera",
    "Focus",
    "Canvas",
]

import base64
import io
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
import numpy as np
import biotite.structure.io.pdbx as pdbx
from biotite.interface.molviewspec.primitives import Primitive, Vector
from biotite.interface.molviewspec.representation import (
    ColorLike,
    Representation,
    normalize_color,
    normalize_mask,
)
from biotite.structure.atoms import AtomArray, AtomArrayStack
from biotite.typing import NDArray1

_MVS_VERSION = "1"
_SELECTION_PREFIX = "biotite_selection"
_COLOR_PREFIX = "biotite_color"
_LABEL_PREFIX = "biotite_label"


@dataclass(frozen=True, eq=False)
class Label:
    """
    A text displayed in the scene at the center of the selected atoms.

    Parameters
    ----------
    text : str
        The text to be displayed.
    mask : ndarray, shape=(n,), dtype=bool, optional
        The atoms the label is attached to.
        By default, the label is placed at the center of the structure.

    Attributes
    ----------
    text, mask
        Same as the parameters.

    See Also
    --------
    AtomLabels : Individual labels for each atom.
    Text : A text at arbitrary coordinates.
    """

    text: str
    mask: NDArray1[Any, np.bool_] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mask", normalize_mask(self.mask))


@dataclass(frozen=True, eq=False)
class AtomLabels:
    """
    An individual text for each selected atom, displayed at the position of the
    respective atom.

    Parameters
    ----------
    texts : sequence of str, length=k
        The text for each selected atom.
    mask : ndarray, shape=(n,), dtype=bool, optional
        The atoms to be labeled.
        The number of selected atoms must be equal to the number of `texts`.
        By default, all atoms are labeled.

    Attributes
    ----------
    texts, mask
        Same as the parameters.

    See Also
    --------
    Label : A single label for multiple atoms.
    """

    texts: Sequence[str]
    mask: NDArray1[Any, np.bool_] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "texts", tuple(str(text) for text in self.texts))
        object.__setattr__(self, "mask", normalize_mask(self.mask))


@dataclass(frozen=True, eq=False)
class Tooltip:
    """
    A text that is shown by the viewer, when hovering over the selected atoms.

    Parameters
    ----------
    text : str
        The text to be shown.
    mask : ndarray, shape=(n,), dtype=bool, optional
        The atoms the tooltip is attached to.
        By default, the tooltip is attached to all atoms.

    Attributes
    ----------
    text, mask
        Same as the parameters.
    """

    text: str
    mask: NDArray1[Any, np.bool_] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mask", normalize_mask(self.mask))


@dataclass(frozen=True, eq=False)
class Camera:
    """
    An explicit position and orientation of the camera.

    Parameters
    ----------
    target : array-like, shape=(3,), dtype=float
        The coordinates the camera looks at.
    position : array-like, shape=(3,), dtype=float
        The coordinates of the camera.
    up : array-like, shape=(3,), dtype=float, optional
        The direction that points upwards in the resulting view.

    Attributes
    ----------
    target, position, up
        Same as the parameters.

    See Also
    --------
    Focus : Let the camera automatically zoom onto atoms.
    """

    target: Vector
    position: Vector
    up: Vector = (0.0, 1.0, 0.0)

    def __post_init__(self) -> None:
        for name in ("target", "position", "up"):
            object.__setattr__(self, name, _to_vector(getattr(self, name)))


@dataclass(frozen=True, eq=False)
class Focus:
    """
    Let the camera zoom onto the selected atoms.

    Parameters
    ----------
    mask : ndarray, shape=(n,), dtype=bool, optional
        The atoms to focus on.
        By default, the entire scene is focused.
    direction : array-like, shape=(3,), dtype=float, optional
        The direction the camera looks into.
    up : array-like, shape=(3,), dtype=float, optional
        The direction that points upwards in the resulting view.
    radius_factor : float, optional
        The radius of the focused sphere is multiplied by this value.
        Values below 1 zoom in, values above 1 zoom out.
    radius_extent : float, optional
        The radius of the focused sphere is extended by this value in Å.

    Attributes
    ----------
    mask, direction, up, radius_factor, radius_extent
        Same as the parameters.

    See Also
    --------
    Camera : Set an explicit camera position.
    """

    mask: NDArray1[Any, np.bool_] | None = None
    direction: Vector = (0.0, 0.0, -1.0)
    up: Vector = (0.0, 1.0, 0.0)
    radius_factor: float = 1.0
    radius_extent: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "mask", normalize_mask(self.mask))
        for name in ("direction", "up"):
            object.__setattr__(self, name, _to_vector(getattr(self, name)))


@dataclass(frozen=True, eq=False)
class Canvas:
    """
    Global properties of the canvas the scene is drawn on.

    Parameters
    ----------
    background_color : str or tuple of (float, float, float), optional
        The background color.
        Either an *X11* color name, a hexadecimal color code or an RGB tuple with
        values in the range from 0 to 1.

    Attributes
    ----------
    background_color
        Same as the parameter.
    """

    background_color: ColorLike = "white"

    def __post_init__(self) -> None:
        # Raise early on invalid input
        normalize_color(self.background_color)


class MolView:
    """
    The visualization of a structure, that can be serialized into the
    *MolViewSpec* format.

    Parameters
    ----------
    atoms : AtomArray or AtomArrayStack
        The structure to be visualized.
        If an :class:`AtomArrayStack` is given, each model becomes a separate
        snapshot of the same scene.
    name : str, optional
        The name of the structure.
        It is used as name of the data block the structure is embedded in
        and is typically displayed by the viewer, when hovering over an atom.
    title : str, optional
        The title of the view.
    description : str, optional
        The description of the view.
    snapshot_duration : float, optional
        The time each snapshot is shown in seconds, when the snapshots are
        played by the viewer.
        Only relevant, if `atoms` is an :class:`AtomArrayStack`.

    Attributes
    ----------
    atoms : AtomArray or AtomArrayStack
        The visualized structure.
    name : str
        The name of the structure.
    title, description : str or None
        The title and description of the view.
    snapshot_duration : float
        The time each snapshot is shown in seconds.
    camera : Camera or Focus or None
        The position of the camera.
        If ``None``, the camera position is chosen by the viewer.
    canvas : Canvas or None
        The properties of the canvas.
        If ``None``, they are chosen by the viewer.
    representations : tuple of Representation
        The representations added to the view.
    labels : tuple of (Label or AtomLabels)
        The labels added to the view.
    tooltips : tuple of Tooltip
        The tooltips added to the view.
    primitives : tuple of Primitive
        The primitives added to the view.

    Examples
    --------

    >>> view = MolView(atom_array)
    >>> view.add_representation(Cartoon(colors=[Color("lightgreen")]))
    >>> aromatic_mask = np.isin(atom_array.res_name, ["TRP", "TYR"])
    >>> view.add_representation(BallAndStick(aromatic_mask, ignore_hydrogens=True))
    >>> view.camera = Focus(aromatic_mask)
    >>> state = view.serialize()
    >>> print(state["kind"])
    single
    >>> print(state["root"]["kind"])
    root
    """

    def __init__(
        self,
        atoms: AtomArray | AtomArrayStack,
        name: str = "structure",
        title: str | None = None,
        description: str | None = None,
        snapshot_duration: float = 0.1,
    ) -> None:
        if not isinstance(atoms, (AtomArray, AtomArrayStack)):
            raise TypeError(
                f"Expected 'AtomArray' or 'AtomArrayStack', "
                f"but got '{type(atoms).__name__}'"
            )
        self._atoms = atoms
        self.name = name
        self.title = title
        self.description = description
        self.snapshot_duration = snapshot_duration
        self.camera: Camera | Focus | None = None
        self.canvas: Canvas | None = None
        self._representations: list[Representation] = []
        self._labels: list[Label | AtomLabels] = []
        self._tooltips: list[Tooltip] = []
        self._primitives: list[Primitive] = []

    @property
    def atoms(self) -> AtomArray | AtomArrayStack:
        return self._atoms

    @property
    def representations(self) -> tuple[Representation, ...]:
        return tuple(self._representations)

    @property
    def labels(self) -> tuple[Label | AtomLabels, ...]:
        return tuple(self._labels)

    @property
    def tooltips(self) -> tuple[Tooltip, ...]:
        return tuple(self._tooltips)

    @property
    def primitives(self) -> tuple[Primitive, ...]:
        return tuple(self._primitives)

    def add_representation(self, representation: Representation) -> None:
        """
        Display the structure or a part of it in the given representation.

        Parameters
        ----------
        representation : Representation
            The representation to be added.
            Its mask and the masks of its colors must have the same length as the
            structure.
            Furthermore, each color must only cover atoms that are also part of
            the representation.
        """
        if not isinstance(representation, Representation):
            raise TypeError(
                f"Expected 'Representation', but got '{type(representation).__name__}'"
            )
        self._check_mask(representation.mask)
        for color in representation.colors:
            self._check_mask(color.mask)
            if (
                color.mask is not None
                and representation.mask is not None
                and (color.mask & ~representation.mask).any()
            ):
                raise ValueError(
                    "A color mask selects atoms "
                    "that are not part of the representation mask"
                )
        self._representations.append(representation)

    def add_label(self, label: Label | AtomLabels) -> None:
        """
        Display a text label at atoms of the structure.

        Parameters
        ----------
        label : Label or AtomLabels
            The label(s) to be added.
            The mask must have the same length as the structure.
        """
        if not isinstance(label, (Label, AtomLabels)):
            raise TypeError(
                f"Expected 'Label' or 'AtomLabels', but got '{type(label).__name__}'"
            )
        self._check_mask(label.mask)
        if isinstance(label, AtomLabels):
            n_selected = (
                self._atoms.array_length()
                if label.mask is None
                else np.count_nonzero(label.mask)
            )
            if len(label.texts) != n_selected:
                raise ValueError(
                    f"{len(label.texts)} texts were given for {n_selected} atoms"
                )
        self._labels.append(label)

    def add_tooltip(self, tooltip: Tooltip) -> None:
        """
        Let the viewer show a text, when hovering over atoms of the structure.

        Parameters
        ----------
        tooltip : Tooltip
            The tooltip to be added.
            The mask must have the same length as the structure.
        """
        if not isinstance(tooltip, Tooltip):
            raise TypeError(f"Expected 'Tooltip', but got '{type(tooltip).__name__}'")
        self._check_mask(tooltip.mask)
        self._tooltips.append(tooltip)

    def add_primitive(self, primitive: Primitive) -> None:
        """
        Display a geometric primitive, that is independent of the structure.

        Parameters
        ----------
        primitive : Primitive
            The primitive to be added.
        """
        if not isinstance(primitive, Primitive):
            raise TypeError(
                f"Expected 'Primitive', but got '{type(primitive).__name__}'"
            )
        self._primitives.append(primitive)

    def serialize(self, compress: bool = False) -> dict[str, Any]:
        """
        Convert this view into a *MolViewSpec* state.

        Parameters
        ----------
        compress : bool, optional
            If set to true, the embedded structure is compressed via
            :func:`biotite.structure.io.pdbx.compress()`.
            This decreases the size of the state considerably, especially for large
            structures, at the cost of a slightly longer run time and a
            lower precision of the coordinates.

        Returns
        -------
        state : dict
            The *MolViewSpec* state.
            Writing this dictionary via :func:`json.dump()` into a file
            gives a valid *MVSJ* file.

        Notes
        -----
        The structure is embedded into the state as *BinaryCIF* file.
        Hence, the output does not rely on any external resources.
        """
        if isinstance(self.camera, Focus):
            self._check_mask(self.camera.mask)

        metadata: dict[str, Any] = {
            "version": _MVS_VERSION,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if self.title is not None:
            metadata["title"] = self.title
        if self.description is not None:
            metadata["description"] = self.description
            metadata["description_format"] = "plaintext"

        if isinstance(self._atoms, AtomArray):
            return {
                "kind": "single",
                "root": self._serialize_scene(self._atoms, compress),
                "metadata": metadata,
            }
        else:
            duration_ms = self.snapshot_duration * 1000
            return {
                "kind": "multiple",
                "snapshots": [
                    {
                        # Each snapshot embeds only its own model
                        # to avoid a quadratic increase in size
                        "root": self._serialize_scene(model, compress),
                        "metadata": {
                            "key": f"model_{i + 1}",
                            "duration_ms": duration_ms,
                        },
                    }
                    for i, model in enumerate(self._atoms)
                ],
                "metadata": metadata,
            }

    def _check_mask(self, mask: NDArray1[Any, np.bool_] | None) -> None:
        if mask is not None and len(mask) != self._atoms.array_length():
            raise IndexError(
                f"The mask has length {len(mask)}, "
                f"but the structure has {self._atoms.array_length()} atoms"
            )

    def _serialize_scene(self, atoms: AtomArray, compress: bool) -> dict[str, Any]:
        """
        Create the tree for a single model.
        """
        file = pdbx.BinaryCIFFile()
        pdbx.set_structure(file, atoms, data_block=self.name)
        # If the entire file is compressed later, the tables do not need to be encoded
        tables = _TableWriter(file.block, encode_indices=not compress)

        structure_children = []
        for representation in self._representations:
            component = _component(tables, representation.mask)
            if component is None:
                continue
            component["children"].append(_representation(tables, representation))
            structure_children.append(component)
        for label in self._labels:
            if isinstance(label, AtomLabels):
                node = _atom_labels(tables, label, atoms.array_length())
                if node is not None:
                    structure_children.append(node)
            else:
                component = _component(tables, label.mask)
                if component is not None:
                    component["children"].append(_node("label", text=label.text))
                    structure_children.append(component)
        for tooltip in self._tooltips:
            component = _component(tables, tooltip.mask)
            if component is not None:
                component["children"].append(_node("tooltip", text=tooltip.text))
                structure_children.append(component)

        root_children = []
        match self.camera:
            case Camera(target, position, up):
                root_children.append(
                    _node("camera", target=target, position=position, up=up)
                )
            case Focus(mask, direction, up, radius_factor, radius_extent):
                focus = _node(
                    "focus",
                    direction=direction,
                    up=up,
                    radius_factor=radius_factor,
                    radius_extent=radius_extent,
                )
                if mask is None:
                    root_children.append(focus)
                else:
                    component = _component(tables, mask)
                    if component is not None:
                        component["children"].append(focus)
                        structure_children.append(component)
        if self.canvas is not None:
            root_children.append(
                _node(
                    "canvas",
                    background_color=normalize_color(self.canvas.background_color),
                )
            )

        # The file can only be embedded after all tables have been added
        buffer = io.BytesIO()
        if compress:
            file = pdbx.compress(file)
        file.write(buffer)
        url = "data:application/octet-stream;base64," + base64.b64encode(
            buffer.getvalue()
        ).decode("ascii")
        structure = _node("structure", structure_children, type="model")
        parse = _node("parse", [structure], format="bcif")
        download = _node("download", [parse], url=url)
        return _node("root", [download] + _primitives(self._primitives) + root_children)


class _TableWriter:
    """
    Adds the tables, that are referenced by nodes of the tree, as categories to
    the *BinaryCIF* block that also contains the structure.

    Parameters
    ----------
    block : BinaryCIFBlock
        The block to add the categories to.
    encode_indices : bool
        If true, a compact encoding is chosen for the atom indices in each table.
    """

    def __init__(self, block: pdbx.BinaryCIFBlock, encode_indices: bool) -> None:
        self._block = block
        self._encode_indices = encode_indices
        self._selections: dict[bytes, str] = {}
        self._counter: dict[str, int] = {}

    def add_selection(self, mask: NDArray1[Any, np.bool_]) -> str:
        """
        Add a category that selects the atoms in the mask.
        Identical masks share the same category.

        Parameters
        ----------
        mask : ndarray, shape=(n,), dtype=bool
            The atoms to select.

        Returns
        -------
        category_name : str
            The name of the category containing the selection.
        """
        key = np.packbits(mask).tobytes()
        category_name = self._selections.get(key)
        if category_name is None:
            category_name = self.add_table(_SELECTION_PREFIX, np.where(mask)[0])
            self._selections[key] = category_name
        return category_name

    def add_table(
        self,
        prefix: str,
        atom_indices: NDArray1[Any, np.integer],
        **columns: np.ndarray,
    ) -> str:
        """
        Add a category with data for the given atoms.

        Parameters
        ----------
        prefix : str
            The prefix of the category name.
        atom_indices : ndarray, shape=(k,), dtype=int
            The indices of the atoms each row refers to.
        **columns : ndarray, shape=(k,)
            Additional columns.

        Returns
        -------
        category_name : str
            The name of the created category.
        """
        index = self._counter.get(prefix, 0)
        self._counter[prefix] = index + 1
        category_name = f"{prefix}_{index}"
        category = pdbx.BinaryCIFCategory()
        category["atom_index"] = (
            pdbx.BinaryCIFColumn(_encode_indices(atom_indices))
            if self._encode_indices
            else atom_indices.astype(np.int32)
        )
        for name, column in columns.items():
            category[name] = column
        self._block[category_name] = category
        return category_name


def _encode_indices(indices: NDArray1[Any, np.integer]) -> pdbx.BinaryCIFData:
    """
    Choose the smaller encoding for a column of sorted atom indices:
    Contiguous ranges of indices profit from delta encoding followed by
    run-length encoding, while for scattered indices plain values are smaller.
    """
    indices = indices.astype(np.int32)
    plain = pdbx.BinaryCIFData(indices)
    compressed = pdbx.BinaryCIFData(
        indices,
        [pdbx.DeltaEncoding(), pdbx.RunLengthEncoding(), pdbx.ByteArrayEncoding()],
    )
    if len(compressed.serialize()["data"]) < len(plain.serialize()["data"]):
        return compressed
    else:
        return plain


def _node(
    kind: str, children: Sequence[dict[str, Any]] = (), **params: Any
) -> dict[str, Any]:
    return {"kind": kind, "params": params, "children": list(children)}


def _source_params(category_name: str, **params: Any) -> dict[str, Any]:
    """
    Get the parameters for a ``*_from_source`` node that reads a table added by
    :class:`_TableWriter`.
    """
    return {"schema": "atom", "category_name": category_name} | params


def _component(
    tables: _TableWriter, mask: NDArray1[Any, np.bool_] | None
) -> dict[str, Any] | None:
    """
    Create a component node for the atoms in the mask.
    ``None`` is returned, if no atom is selected.
    """
    if mask is None:
        return _node("component", selector="all")
    if not mask.any():
        return None
    return _node("component_from_source", **_source_params(tables.add_selection(mask)))


def _representation(
    tables: _TableWriter, representation: Representation
) -> dict[str, Any]:
    # Apply the colors in order:
    # A color for the entire representation overrides all previous colors
    base_color = None
    atom_colors = None
    for color in representation.colors:
        color_string = normalize_color(color.color)
        if color.mask is None:
            base_color = color_string
            atom_colors = None
        else:
            if atom_colors is None:
                atom_colors = np.full(len(color.mask), "", dtype="U7")
            if len(color_string) > atom_colors.dtype.itemsize // 4:
                atom_colors = atom_colors.astype(f"U{len(color_string)}")
            atom_colors[color.mask] = color_string

    children = []
    if base_color is not None:
        children.append(_node("color", color=base_color))
    if atom_colors is not None:
        colored_indices = np.where(atom_colors != "")[0]
        if len(colored_indices) > 0:
            category_name = tables.add_table(
                _COLOR_PREFIX, colored_indices, color=atom_colors[colored_indices]
            )
            children.append(_node("color_from_source", **_source_params(category_name)))
    if representation.opacity != 1:
        children.append(_node("opacity", opacity=representation.opacity))
    return _node("representation", children, **representation.params())


def _atom_labels(
    tables: _TableWriter, labels: AtomLabels, n_atoms: int
) -> dict[str, Any] | None:
    if labels.mask is None:
        indices = np.arange(n_atoms)
    else:
        indices = np.where(labels.mask)[0]
    if len(indices) == 0:
        return None
    category_name = tables.add_table(
        _LABEL_PREFIX, indices, label=np.array(labels.texts, dtype=str)
    )
    return _node("label_from_source", **_source_params(category_name))


def _primitives(primitives: Sequence[Primitive]) -> list[dict[str, Any]]:
    """
    Create the ``primitives`` nodes.
    As the opacity can only be set for an entire group of primitives,
    one group is created for each opacity.
    """
    groups: dict[float, list[dict[str, Any]]] = {}
    for primitive in primitives:
        groups.setdefault(primitive.opacity, []).append(
            {"kind": "primitive", "params": primitive.params()}
        )
    return [
        _node("primitives", group, opacity=opacity, label_opacity=opacity)
        for opacity, group in groups.items()
    ]


def _to_vector(vector: Vector) -> list[float]:
    array = np.asarray(vector, dtype=float)
    if array.shape != (3,):
        raise ValueError(
            f"Expected a vector with 3 components, but got shape {array.shape}"
        )
    return array.tolist()
