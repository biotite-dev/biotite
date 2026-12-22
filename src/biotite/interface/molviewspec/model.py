from __future__ import annotations

__name__ = "biotite.interface.molviewspec"
__author__ = "Patrick Kunzmann"
__all__ = [
    "MolView",
    "Snapshot",
    "Label",
    "AtomLabels",
    "Tooltip",
    "Camera",
    "Focus",
    "Canvas",
]

import base64
import io
from collections.abc import Iterable, Sequence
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
)
from biotite.structure.atoms import AtomArray, AtomArrayStack
from biotite.typing import NDArray1

_MVS_VERSION = "1"
_SELECTION_PREFIX = "biotite_selection"
_COLOR_PREFIX = "biotite_color"
_LABEL_PREFIX = "biotite_label"


class MolView:
    """
    A molecular visualization comprising one or multiple snapshots, that can be
    serialized into the *MolViewSpec* format :footcite:`Midlik2025`.

    EXPERIMENTAL: Future versions may change the API.

    Parameters
    ----------
    snapshots : Snapshot or iterable of Snapshot
        The snapshots of the view.
        If multiple snapshots are given, a viewer can step through them or play
        them as animation.
    title : str, optional
        The title of the view.
    description : str, optional
        The description of the view.

    Attributes
    ----------
    snapshots : tuple of Snapshot
        The snapshots of the view.
    title, description : str or None
        The title and description of the view.

    See Also
    --------
    Snapshot : Describes what is displayed.

    Notes
    -----
    If each snapshot should simply show a model of a structure,
    :meth:`from_atoms()` is more convenient than creating the snapshots
    separately.

    References
    ----------

    .. footbibliography::

    Examples
    --------

    Each model of an :class:`AtomArrayStack` becomes a separate snapshot.

    >>> view = MolView.from_atoms(atom_array_stack, duration=0.5)
    >>> for snapshot in view.snapshots:
    ...     snapshot.add_representation(Cartoon())
    >>> state = view.serialize()
    >>> print(state["kind"])
    multiple
    >>> print(len(state["snapshots"]))
    38

    For full control the snapshots can also be created separately.

    >>> snapshots = []
    >>> for i, model in enumerate(atom_array_stack):
    ...     snapshot = Snapshot(model, title=f"Model {i + 1}")
    ...     snapshot.add_representation(Cartoon())
    ...     snapshots.append(snapshot)
    >>> view = MolView(snapshots)
    """

    def __init__(
        self,
        snapshots: Snapshot | Iterable[Snapshot],
        title: str | None = None,
        description: str | None = None,
    ) -> None:
        if isinstance(snapshots, Snapshot):
            snapshots = (snapshots,)
        self._snapshots = tuple(snapshots)
        if len(self._snapshots) == 0:
            raise ValueError("At least one snapshot is required")
        for snapshot in self._snapshots:
            if not isinstance(snapshot, Snapshot):
                raise TypeError(
                    f"Expected 'Snapshot', but got '{type(snapshot).__name__}'"
                )
        self.title = title
        self.description = description

    @staticmethod
    def from_atoms(
        atoms: AtomArray | AtomArrayStack | Iterable[AtomArray],
        name: str = "structure",
        title: str | None = None,
        description: str | None = None,
        duration: float | None = None,
    ) -> MolView:
        """
        Create a view showing the given structure.

        Parameters
        ----------
        atoms : AtomArray or AtomArrayStack or iterable of AtomArray
            The structure to be visualized.
            An :class:`AtomArray` gives a view with a single snapshot.
            For an :class:`AtomArrayStack` each model is shown in a separate
            snapshot.
        name : str, optional
            The name of the structure in each snapshot.
            It is used as name of the data block the structure is embedded in
            and is typically displayed by the viewer, when hovering over an atom.
        title : str, optional
            The title of the view.
        description : str, optional
            The description of the view.
        duration : float, optional
            The time each snapshot is shown in seconds, when the snapshots are played
            by the viewer.
            By default, the duration is chosen by the viewer.

        Returns
        -------
        view : MolView
            The view containing an empty snapshot for each model.
            Representations and other elements can be added to the snapshots via
            the `snapshots` attribute.

        Examples
        --------

        >>> view = MolView.from_atoms(atom_array, "1L2Y")
        >>> view.snapshots[0].add_representation(Cartoon())
        >>> print(len(view.snapshots))
        1

        >>> view = MolView.from_atoms(atom_array_stack, "1L2Y", duration=0.5)
        >>> for snapshot in view.snapshots:
        ...     snapshot.add_representation(Cartoon())
        >>> print(len(view.snapshots))
        38
        """
        models = [atoms] if isinstance(atoms, AtomArray) else atoms
        return MolView(
            [Snapshot(model, name, duration=duration) for model in models],
            title,
            description,
        )

    @property
    def snapshots(self) -> tuple[Snapshot, ...]:
        return self._snapshots

    def serialize(self, compress: bool = False) -> dict[str, Any]:
        """
        Convert this view into a *MolViewSpec* state.

        Parameters
        ----------
        compress : bool, optional
            If set to true, the embedded structures are compressed via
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
        The structure of each snapshot is embedded into the state as *BinaryCIF*
        file.
        Hence, the output does not rely on any external resources.

        A view with a single snapshot is serialized into a state of the kind
        ``"single"``.
        As this kind has no place for the metadata of a snapshot, the title and
        description of the snapshot are used for the view, if the view does not
        have its own.
        """
        metadata: dict[str, Any] = {
            "version": _MVS_VERSION,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        title = self.title
        description = self.description
        if len(self._snapshots) == 1:
            title = title if title is not None else self._snapshots[0].title
            if description is None:
                description = self._snapshots[0].description
        metadata.update(_describe(title, description))

        if len(self._snapshots) == 1:
            return {
                "kind": "single",
                "root": self._snapshots[0]._serialize_root(compress),
                "metadata": metadata,
            }
        else:
            states = []
            for i, snapshot in enumerate(self._snapshots):
                snapshot_metadata: dict[str, Any] = {"key": f"snapshot_{i + 1}"}
                snapshot_metadata.update(
                    _describe(snapshot.title, snapshot.description)
                )
                if snapshot.duration is not None:
                    snapshot_metadata["duration_ms"] = snapshot.duration * 1000
                states.append(
                    {
                        "root": snapshot._serialize_root(compress),
                        "metadata": snapshot_metadata,
                    }
                )
            return {"kind": "multiple", "snapshots": states, "metadata": metadata}


class Snapshot:
    """
    A scene showing a structure in chosen representations, optionally
    accompanied by labels, tooltips and geometric primitives.

    One or multiple snapshots are combined into a :class:`MolView`, which can be
    serialized into the *MolViewSpec* format.

    Parameters
    ----------
    atoms : AtomArray
        The structure to be visualized.
        If it has a ``sym_id`` annotation, i.e. it is a biological assembly from
        :func:`biotite.structure.io.pdbx.get_assembly()`, each chain is embedded
        with the chain ID ``<chain_id>_<sym_id>``.
        This allows the viewer to distinguish the copies of the same chain.
    name : str, optional
        The name of the structure.
        It is used as name of the data block the structure is embedded in
        and is typically displayed by the viewer, when hovering over an atom.
    title : str, optional
        The title of the snapshot.
    description : str, optional
        The description of the snapshot.
    duration : float, optional
        The time the snapshot is shown in seconds, when the snapshots of a
        :class:`MolView` are played by the viewer.
        By default, the duration is chosen by the viewer.

    Attributes
    ----------
    atoms : AtomArray
        The visualized structure.
    name : str
        The name of the structure.
    title, description : str or None
        The title and description of the snapshot.
    duration : float or None
        The time the snapshot is shown in seconds.
    camera : Camera or Focus or None
        The position of the camera.
        If ``None``, the camera position is chosen by the viewer.
    canvas : Canvas or None
        The properties of the canvas.
        If ``None``, they are chosen by the viewer.
    representations : tuple of Representation
        The representations added to the snapshot.
    labels : tuple of (Label or AtomLabels)
        The labels added to the snapshot.
    tooltips : tuple of Tooltip
        The tooltips added to the snapshot.
    primitives : tuple of Primitive
        The primitives added to the snapshot.

    See Also
    --------
    MolView : Combines snapshots into a *MolViewSpec* state.

    Examples
    --------

    >>> snapshot = Snapshot(atom_array)
    >>> snapshot.add_representation(Cartoon(colors=[Color("lightgreen")]))
    >>> aromatic_mask = np.isin(atom_array.res_name, ["TRP", "TYR"])
    >>> snapshot.add_representation(
    ...     BallAndStick(aromatic_mask, ignore_hydrogens=True)
    ... )
    >>> snapshot.camera = Focus(aromatic_mask)
    >>> state = MolView(snapshot).serialize()
    >>> print(state["kind"])
    single
    >>> print(state["root"]["kind"])
    root
    """

    def __init__(
        self,
        atoms: AtomArray,
        name: str = "structure",
        title: str | None = None,
        description: str | None = None,
        duration: float | None = None,
    ) -> None:
        if not isinstance(atoms, AtomArray):
            raise TypeError(f"Expected 'AtomArray', but got '{type(atoms).__name__}'")
        self._atoms = atoms
        self.name = name
        self.title = title
        self.description = description
        self.duration = duration
        self.camera: Camera | Focus | None = None
        self.canvas: Canvas | None = None
        self._representations: list[Representation] = []
        self._labels: list[Label | AtomLabels] = []
        self._tooltips: list[Tooltip] = []
        self._primitives: list[Primitive] = []

    @property
    def atoms(self) -> AtomArray:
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

    def _check_mask(self, mask: NDArray1[Any, np.bool_] | None) -> None:
        """
        Check whether the shape of the mask matches the number of atoms in the
        structure and raise an exception, if this is not the case.

        Parameters
        ----------
        mask : ndarray, shape=(n,), dtype=bool or None
            The mask to check.
            ``None`` is always accepted.
        """
        if mask is not None and mask.shape != (self._atoms.array_length(),):
            raise IndexError(
                f"The mask has shape {mask.shape}, "
                f"but the structure has {self._atoms.array_length()} atoms"
            )

    def _serialize_root(self, compress: bool) -> dict[str, Any]:
        """
        Create the tree of this snapshot.

        Parameters
        ----------
        compress : bool
            If true, the embedded structure is compressed.

        Returns
        -------
        root : dict
            The ``root`` node.
        """
        atoms = self._atoms
        if isinstance(self.camera, Focus):
            self._check_mask(self.camera.mask)
        if "sym_id" in atoms.get_annotation_categories():
            # The copies of a chain in an assembly share the same chain ID:
            # Make them unique, as they would be handled as a single chain otherwise
            atoms = atoms.copy()
            chain_ids = [
                f"{chain_id}_{sym_id}"
                for chain_id, sym_id in zip(atoms.chain_id, atoms.sym_id)
            ]
            atoms.del_annotation("chain_id")
            atoms.set_annotation("chain_id", np.array(chain_ids, dtype=str))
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


@dataclass(frozen=True, eq=False)
class Label:
    """
    A text displayed in the scene at the center of the selected atoms.

    Attributes
    ----------
    text : str
        The text to be displayed.
    mask : ndarray, shape=(n,), dtype=bool, optional
        The atoms the label is attached to.
        By default, the label is placed at the center of the structure.

    See Also
    --------
    AtomLabels : Individual labels for each atom.
    Text : A text at arbitrary coordinates.
    """

    text: str
    mask: NDArray1[Any, np.bool_] | None = None


@dataclass(frozen=True, eq=False)
class AtomLabels:
    """
    An individual text for each selected atom, displayed at the position of the
    respective atom.

    Attributes
    ----------
    texts : sequence of str, length=k
        The text for each selected atom.
    mask : ndarray, shape=(n,), dtype=bool, optional
        The atoms to be labeled.
        The number of selected atoms must be equal to the number of `texts`.
        By default, all atoms are labeled.

    See Also
    --------
    Label : A single label for multiple atoms.
    """

    texts: Sequence[str]
    mask: NDArray1[Any, np.bool_] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "texts", tuple(str(text) for text in self.texts))


@dataclass(frozen=True, eq=False)
class Tooltip:
    """
    A text that is shown by the viewer, when hovering over the selected atoms.

    Attributes
    ----------
    text : str
        The text to be shown.
    mask : ndarray, shape=(n,), dtype=bool, optional
        The atoms the tooltip is attached to.
        By default, the tooltip is attached to all atoms.
    """

    text: str
    mask: NDArray1[Any, np.bool_] | None = None


@dataclass(frozen=True, eq=False)
class Camera:
    """
    An explicit position and orientation of the camera.

    Attributes
    ----------
    target : array-like, shape=(3,), dtype=float
        The coordinates the camera looks at.
    position : array-like, shape=(3,), dtype=float
        The coordinates of the camera.
    up : array-like, shape=(3,), dtype=float, optional
        The direction that points upwards in the resulting view.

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

    Attributes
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
        for name in ("direction", "up"):
            object.__setattr__(self, name, _to_vector(getattr(self, name)))


@dataclass(frozen=True, eq=False)
class Canvas:
    """
    Global properties of the canvas the scene is drawn on.

    Attributes
    ----------
    background_color : str or tuple of (float, float, float), optional
        The background color.
        Either an *X11* color name, a hexadecimal color code or an RGB tuple with
        values in the range from 0 to 1.
    """

    background_color: ColorLike = "white"

    def __post_init__(self) -> None:
        # Raise early on invalid input
        normalize_color(self.background_color)


def _describe(title: str | None, description: str | None) -> dict[str, str]:
    """
    Get the metadata fields for the given title and description.

    Parameters
    ----------
    title : str or None
        The title.
    description : str or None
        The description.

    Returns
    -------
    metadata : dict (str -> str)
        The metadata fields.
        Fields for values that are ``None`` are omitted.
    """
    metadata = {}
    if title is not None:
        metadata["title"] = title
    if description is not None:
        metadata["description"] = description
        metadata["description_format"] = "plaintext"
    return metadata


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
    Choose the smaller encoding for a column of sorted atom indices.

    Contiguous ranges of indices profit from delta encoding followed by
    run-length encoding, while for scattered indices plain values are smaller.

    Parameters
    ----------
    indices : ndarray, shape=(k,), dtype=int
        The sorted atom indices.

    Returns
    -------
    data : BinaryCIFData
        The indices with the encoding that results in the smaller size.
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
    """
    Create a node of the *MolViewSpec* tree.

    Parameters
    ----------
    kind : str
        The kind of the node.
    children : sequence of dict, optional
        The child nodes.
    **params
        The parameters of the node.
        *NumPy* scalars become *Python* scalars.

    Returns
    -------
    node : dict
        The node.
    """
    params = {
        key: value.item() if isinstance(value, np.generic) else value
        for key, value in params.items()
    }
    return {"kind": kind, "params": params, "children": list(children)}


def _source_params(category_name: str, **params: Any) -> dict[str, Any]:
    """
    Get the parameters for a ``*_from_source`` node that reads a table added by
    :class:`_TableWriter`.

    Parameters
    ----------
    category_name : str
        The name of the category containing the table.
    **params
        Additional parameters of the node.

    Returns
    -------
    params : dict
        The parameters of the node.
    """
    return {"schema": "atom", "category_name": category_name} | params


def _component(
    tables: _TableWriter, mask: NDArray1[Any, np.bool_] | None
) -> dict[str, Any] | None:
    """
    Create a component node for the atoms in the mask.

    Parameters
    ----------
    tables : _TableWriter
        The selection of the atoms is added to these tables.
    mask : ndarray, shape=(n,), dtype=bool or None
        The atoms of the component.
        If ``None``, the component comprises all atoms.

    Returns
    -------
    node : dict or None
        The ``component`` or ``component_from_source`` node.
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
    """
    Create a ``representation`` node including its colors and opacity.

    Parameters
    ----------
    tables : _TableWriter
        The colors of individual atoms are added to these tables.
    representation : Representation
        The representation to create the node for.

    Returns
    -------
    node : dict
        The ``representation`` node.
    """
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
    """
    Create a node that displays an individual label for each selected atom.

    Parameters
    ----------
    tables : _TableWriter
        The label texts are added to these tables.
    labels : AtomLabels
        The labels to create the node for.
    n_atoms : int
        The number of atoms in the structure.

    Returns
    -------
    node : dict or None
        The ``label_from_source`` node.
        ``None`` is returned, if no atom is selected.
    """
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

    Parameters
    ----------
    primitives : sequence of Primitive
        The primitives to create the nodes for.

    Returns
    -------
    nodes : list of dict
        The ``primitives`` nodes.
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
    """
    Convert coordinates or a direction into a list of three numbers.

    Parameters
    ----------
    vector : array-like, shape=(3,), dtype=float
        The vector to convert.

    Returns
    -------
    vector : list of float, length=3
        The converted vector.
    """
    array = np.asarray(vector, dtype=float)
    if array.shape != (3,):
        raise ValueError(
            f"Expected a vector with 3 components, but got shape {array.shape}"
        )
    return array.tolist()
