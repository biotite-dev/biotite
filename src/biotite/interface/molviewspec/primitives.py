from __future__ import annotations

__name__ = "biotite.interface.molviewspec"
__author__ = "Patrick Kunzmann"
__all__ = [
    "Primitive",
    "Text",
    "Tube",
    "Arrow",
    "Distance",
    "Angle",
    "Ellipsoid",
    "Ellipse",
    "Box",
    "Lines",
    "Mesh",
]

from abc import ABCMeta, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Any
import numpy as np
from biotite.interface.molviewspec.representation import ColorLike, normalize_color

Vector = Sequence[float] | np.ndarray


def _param(name: str | None = None, kind: str = "plain", default: Any = None) -> Any:
    """
    Create an optional dataclass field that is serialized into the
    *MolViewSpec* parameter with the given name.

    Parameters
    ----------
    name : str, optional
        The name of the *MolViewSpec* parameter.
        By default, it is equal to the name of the field.
    kind : {'plain', 'color', 'vector', 'flat'}
        How the value is converted for serialization.
    default : object, optional
        The default value of the field.
        By default, the parameter is omitted, i.e. the viewer chooses the value.

    Returns
    -------
    field : Field
        The dataclass field.
    """
    return field(default=default, metadata={"param": name, "kind": kind})


def _required(name: str | None = None, kind: str = "plain") -> Any:
    """
    Create a required dataclass field that is serialized into the
    *MolViewSpec* parameter with the given name.

    Parameters
    ----------
    name : str, optional
        The name of the *MolViewSpec* parameter.
        By default, it is equal to the name of the field.
    kind : {'plain', 'color', 'vector', 'flat'}
        How the value is converted for serialization.

    Returns
    -------
    field : Field
        The dataclass field.
    """
    return field(metadata={"param": name, "kind": kind})


def _convert(value: Any, kind: str) -> Any:
    """
    Convert the value of a field into its *MolViewSpec* representation.

    Parameters
    ----------
    value : object
        The value to convert.
    kind : {'plain', 'color', 'vector', 'flat'}
        How the value is converted:

        - ``'plain'``: The value is kept, *NumPy* scalars become *Python* scalars.
        - ``'color'``: The color is converted into a color name or hexadecimal code.
        - ``'vector'``: The value is converted into a list of three numbers.
        - ``'flat'``: The array is flattened into a list.

    Returns
    -------
    converted : object
        The converted value.
    """
    match kind:
        case "color":
            return normalize_color(value)
        case "vector":
            vector = np.asarray(value, dtype=float)
            if vector.shape != (3,):
                raise ValueError(
                    f"Expected a vector with 3 components, but got shape {vector.shape}"
                )
            return vector.tolist()
        case "flat":
            return np.asarray(value).flatten().tolist()
        case _:
            if isinstance(value, np.generic):
                return value.item()
            return value


@dataclass(frozen=True, eq=False, kw_only=True)
class Primitive(metaclass=ABCMeta):
    """
    The abstract base class of all geometric primitives.

    In contrast to a :class:`Representation`, a primitive is not bound to
    atoms, but is placed at arbitrary coordinates.

    Attributes
    ----------
    color : str or tuple of (float, float, float), optional
        The color of the primitive.
        Either an *X11* color name, a hexadecimal color code or an RGB tuple with
        values in the range from 0 to 1.
        By default, the color is chosen by the viewer.
    opacity : float, optional
        The opacity of the primitive in the range from 0 (invisible) to 1 (opaque).
    """

    color: ColorLike | None = _param(kind="color")
    opacity: float = 1.0

    def __post_init__(self) -> None:
        if not 0 <= self.opacity <= 1:
            raise ValueError("Opacity must be in the range from 0 to 1")
        # Raise early on invalid input
        self.params()

    @property
    @abstractmethod
    def name(self) -> str:
        """
        The name of the primitive kind in *MolViewSpec*.

        Returns
        -------
        name : str
            The value of the ``kind`` parameter in the serialized
            ``primitive`` node.
        """

    def params(self) -> dict[str, Any]:
        """
        Get the parameters of the ``primitive`` node this object is
        serialized into.

        Returns
        -------
        params : dict
            The parameters of the node.
            Parameters that are not set are omitted, i.e. the default of the viewer
            is used.
        """
        params: dict[str, Any] = {"kind": self.name}
        for f in fields(self):
            if "kind" not in f.metadata:
                continue
            value = getattr(self, f.name)
            if value is None:
                continue
            params[f.metadata["param"] or f.name] = _convert(value, f.metadata["kind"])
        return params


@dataclass(frozen=True, eq=False, kw_only=True)
class Text(Primitive):
    """
    A text label at a given position.

    Attributes
    ----------
    position : array-like, shape=(3,), dtype=float
        The position of the text.
    text : str
        The text to be displayed.
    size : float, optional
        The height of the text in Å.
    offset : float, optional
        The text is moved by this distance towards the camera, to avoid
        that it is hidden by other objects.
    color : str or tuple of (float, float, float), optional
        The color of the text.
    opacity : float, optional
        The opacity of the text in the range from 0 (invisible) to 1 (opaque).
    """

    position: Vector = _required(kind="vector")
    text: str = _required()
    size: float | None = _param("label_size")
    offset: float | None = _param("label_offset")
    color: ColorLike | None = _param("label_color", kind="color")

    @property
    def name(self) -> str:
        return "label"


@dataclass(frozen=True, eq=False, kw_only=True)
class Tube(Primitive):
    """
    A cylinder between two points.

    Attributes
    ----------
    start, end : array-like, shape=(3,), dtype=float
        The end points of the tube.
    radius : float, optional
        The radius of the tube in Å.
    dash_length : float, optional
        If given, the tube is dashed with this length of each dash and gap.
    tooltip : str, optional
        The text shown by the viewer, when hovering over the primitive.
    color : str or tuple of (float, float, float), optional
        The color of the tube.
    opacity : float, optional
        The opacity of the tube in the range from 0 (invisible) to 1 (opaque).
    """

    start: Vector = _required(kind="vector")
    end: Vector = _required(kind="vector")
    radius: float | None = _param()
    dash_length: float | None = _param()
    tooltip: str | None = _param()

    @property
    def name(self) -> str:
        return "tube"


@dataclass(frozen=True, eq=False, kw_only=True)
class Arrow(Primitive):
    """
    An arrow between two points.

    Attributes
    ----------
    start, end : array-like, shape=(3,), dtype=float
        The start and end point of the arrow.
        The arrow head is located at the end point.
    tube_radius : float, optional
        The radius of the arrow shaft in Å.
    tube_dash_length : float, optional
        If given, the shaft is dashed with this length of each dash and gap.
    show_start_cap, show_end_cap : bool, optional
        Whether an arrow head is drawn at the start or the end point, respectively.
        By default, only the end point has an arrow head.
    start_cap_length, end_cap_length : float, optional
        The length of the respective arrow head in Å.
    start_cap_radius, end_cap_radius : float, optional
        The radius of the respective arrow head in Å.
    tooltip : str, optional
        The text shown by the viewer, when hovering over the primitive.
    color : str or tuple of (float, float, float), optional
        The color of the arrow.
    opacity : float, optional
        The opacity of the arrow in the range from 0 (invisible) to 1 (opaque).

    show_start_cap, show_end_cap, start_cap_length, end_cap_length
        Same as the parameters.
    start_cap_radius, end_cap_radius
        Same as the parameters.
    """

    start: Vector = _required(kind="vector")
    end: Vector = _required(kind="vector")
    tube_radius: float | None = _param()
    tube_dash_length: float | None = _param()
    show_start_cap: bool | None = _param()
    show_end_cap: bool | None = _param(default=True)
    start_cap_length: float | None = _param()
    end_cap_length: float | None = _param()
    start_cap_radius: float | None = _param()
    end_cap_radius: float | None = _param()
    tooltip: str | None = _param()

    @property
    def name(self) -> str:
        return "arrow"


@dataclass(frozen=True, eq=False, kw_only=True)
class Distance(Primitive):
    """
    A dashed line between two points, labeled with the distance between them.

    Attributes
    ----------
    start, end : array-like, shape=(3,), dtype=float
        The points to measure the distance between.
    radius : float, optional
        The radius of the line in Å.
    dash_length : float, optional
        The length of each dash and gap.
    label_template : str, optional
        The template for the label.
        ``{{distance}}`` is replaced by the measured distance.
    label_size : float, optional
        The height of the label in Å.
        By default, the size depends on the distance.
    label_color : str or tuple of (float, float, float), optional
        The color of the label.
    color : str or tuple of (float, float, float), optional
        The color of the line.
    opacity : float, optional
        The opacity of the line in the range from 0 (invisible) to 1 (opaque).

    color, opacity
        Same as the parameters.
    """

    start: Vector = _required(kind="vector")
    end: Vector = _required(kind="vector")
    radius: float | None = _param()
    dash_length: float | None = _param()
    label_template: str | None = _param()
    label_size: float | None = _param()
    label_color: ColorLike | None = _param(kind="color")

    @property
    def name(self) -> str:
        return "distance_measurement"


@dataclass(frozen=True, eq=False, kw_only=True)
class Angle(Primitive):
    """
    The angle between three points, labeled with its value.

    Attributes
    ----------
    a, b, c : array-like, shape=(3,), dtype=float
        The points to measure the angle between.
        `b` is the vertex of the angle.
    label_template : str, optional
        The template for the label.
        ``{{angle}}`` is replaced by the measured angle.
    label_size : float, optional
        The height of the label in Å.
        By default, the size depends on the size of the angle section.
    label_color : str or tuple of (float, float, float), optional
        The color of the label.
    show_vector : bool, optional
        Whether the vectors from `b` to `a` and `c` are drawn.
    vector_radius : float, optional
        The radius of the vectors in Å.
    vector_color : str or tuple of (float, float, float), optional
        The color of the vectors.
    show_section : bool, optional
        Whether the circular section between the vectors is drawn.
    section_radius : float, optional
        The radius of the circular section in Å.
    section_color : str or tuple of (float, float, float), optional
        The color of the circular section.
    opacity : float, optional
        The opacity in the range from 0 (invisible) to 1 (opaque).

    vector_color, show_section, section_radius, section_color, opacity
        Same as the parameters.
    color : None
        Unused.
        Use `vector_color` and `section_color` instead.
    """

    a: Vector = _required(kind="vector")
    b: Vector = _required(kind="vector")
    c: Vector = _required(kind="vector")
    label_template: str | None = _param()
    label_size: float | None = _param()
    label_color: ColorLike | None = _param(kind="color")
    show_vector: bool | None = _param()
    vector_radius: float | None = _param()
    vector_color: ColorLike | None = _param(kind="color")
    show_section: bool | None = _param()
    section_radius: float | None = _param()
    section_color: ColorLike | None = _param(kind="color")
    color: None = field(default=None, init=False)

    @property
    def name(self) -> str:
        return "angle_measurement"


@dataclass(frozen=True, eq=False, kw_only=True)
class Ellipsoid(Primitive):
    """
    An ellipsoid or a sphere.

    Attributes
    ----------
    center : array-like, shape=(3,), dtype=float
        The center of the ellipsoid.
    radius : float or array-like, shape=(3,), dtype=float, optional
        The radius in Å.
        A single value gives a sphere, three values give the radii along the
        major, minor and remaining axis.
    major_axis, minor_axis : array-like, shape=(3,), dtype=float, optional
        The direction of the major and minor axis.
        By default, the axes are aligned with the coordinate axes.
    tooltip : str, optional
        The text shown by the viewer, when hovering over the primitive.
    color : str or tuple of (float, float, float), optional
        The color of the ellipsoid.
    opacity : float, optional
        The opacity in the range from 0 (invisible) to 1 (opaque).
    """

    center: Vector = _required(kind="vector")
    radius: float | Vector | None = None
    major_axis: Vector | None = _param(kind="vector")
    minor_axis: Vector | None = _param(kind="vector")
    tooltip: str | None = _param()

    @property
    def name(self) -> str:
        return "ellipsoid"

    def params(self) -> dict[str, Any]:
        params = super().params()
        if self.radius is not None:
            if np.ndim(self.radius) == 0:
                params["radius"] = float(self.radius)  # type: ignore[arg-type]
            else:
                params["radius"] = _convert(self.radius, "vector")
        return params


@dataclass(frozen=True, eq=False, kw_only=True)
class Ellipse(Primitive):
    """
    A flat ellipse, circle or a section of them.

    Attributes
    ----------
    center : array-like, shape=(3,), dtype=float
        The center of the ellipse.
    major_axis, minor_axis : array-like, shape=(3,), dtype=float, optional
        The direction of the major and minor axis, which also define the plane of
        the ellipse.
    radius_major, radius_minor : float, optional
        The radius along the major and minor axis in Å.
    as_circle : bool, optional
        If set to true, `radius_minor` is ignored and a circle with
        `radius_major` is drawn.
    theta_start, theta_end : float, optional
        The start and end angle of the drawn section in radians.
        By default, the complete ellipse is drawn.
    tooltip : str, optional
        The text shown by the viewer, when hovering over the primitive.
    color : str or tuple of (float, float, float), optional
        The color of the ellipse.
    opacity : float, optional
        The opacity in the range from 0 (invisible) to 1 (opaque).

    theta_start, theta_end, tooltip, color, opacity
        Same as the parameters.
    """

    center: Vector = _required(kind="vector")
    major_axis: Vector | None = _param(kind="vector")
    minor_axis: Vector | None = _param(kind="vector")
    radius_major: float | None = _param()
    radius_minor: float | None = _param()
    as_circle: bool | None = _param()
    theta_start: float | None = _param()
    theta_end: float | None = _param()
    tooltip: str | None = _param()

    @property
    def name(self) -> str:
        return "ellipse"


@dataclass(frozen=True, eq=False, kw_only=True)
class Box(Primitive):
    """
    An axis-aligned box.

    Attributes
    ----------
    center : array-like, shape=(3,), dtype=float
        The center of the box.
    extent : array-like, shape=(3,), dtype=float, optional
        The distance from the center to the faces of the box along each axis in Å.
    show_faces, show_edges : bool, optional
        Whether the faces and edges of the box are drawn, respectively.
    edge_radius : float, optional
        The radius of the edges in Å.
    edge_color : str or tuple of (float, float, float), optional
        The color of the edges.
    tooltip : str, optional
        The text shown by the viewer, when hovering over the primitive.
    color : str or tuple of (float, float, float), optional
        The color of the faces.
    opacity : float, optional
        The opacity in the range from 0 (invisible) to 1 (opaque).

    color, opacity
        Same as the parameters.
    """

    center: Vector = _required(kind="vector")
    extent: Vector | None = _param(kind="vector")
    show_faces: bool | None = _param()
    show_edges: bool | None = _param()
    edge_radius: float | None = _param()
    edge_color: ColorLike | None = _param(kind="color")
    tooltip: str | None = _param()
    color: ColorLike | None = _param("face_color", kind="color")

    @property
    def name(self) -> str:
        return "box"


@dataclass(frozen=True, eq=False, kw_only=True)
class Lines(Primitive):
    """
    A set of thin lines between vertices.

    Attributes
    ----------
    vertices : array-like, shape=(n,3), dtype=float
        The coordinates of the vertices.
    indices : array-like, shape=(k,2), dtype=int
        Each row contains the indices of the two vertices a line is drawn between.
    width : float, optional
        The width of the lines in screen space.
    tooltip : str, optional
        The text shown by the viewer, when hovering over the primitive.
    color : str or tuple of (float, float, float), optional
        The color of the lines.
    opacity : float, optional
        The opacity in the range from 0 (invisible) to 1 (opaque).
    """

    vertices: np.ndarray | Sequence[Vector] = _required(kind="flat")
    indices: np.ndarray | Sequence[Sequence[int]] = _required(kind="flat")
    width: float | None = _param()
    tooltip: str | None = _param()

    def __post_init__(self) -> None:
        _check_shape(self.vertices, 3, "vertices")
        _check_shape(self.indices, 2, "indices")
        super().__post_init__()

    @property
    def name(self) -> str:
        return "lines"


@dataclass(frozen=True, eq=False, kw_only=True)
class Mesh(Primitive):
    """
    A triangle mesh.

    Attributes
    ----------
    vertices : array-like, shape=(n,3), dtype=float
        The coordinates of the vertices.
    indices : array-like, shape=(k,3), dtype=int
        Each row contains the indices of the three vertices that form a triangle.
    show_triangles, show_wireframe : bool, optional
        Whether the triangles and their edges are drawn, respectively.
    wireframe_width : float, optional
        The width of the edges in screen space.
    wireframe_color : str or tuple of (float, float, float), optional
        The color of the edges.
    tooltip : str, optional
        The text shown by the viewer, when hovering over the primitive.
    color : str or tuple of (float, float, float), optional
        The color of the triangles.
    opacity : float, optional
        The opacity in the range from 0 (invisible) to 1 (opaque).

    wireframe_color, tooltip, color, opacity
        Same as the parameters.
    """

    vertices: np.ndarray | Sequence[Vector] = _required(kind="flat")
    indices: np.ndarray | Sequence[Sequence[int]] = _required(kind="flat")
    show_triangles: bool | None = _param()
    show_wireframe: bool | None = _param()
    wireframe_width: float | None = _param()
    wireframe_color: ColorLike | None = _param(kind="color")
    tooltip: str | None = _param()

    def __post_init__(self) -> None:
        _check_shape(self.vertices, 3, "vertices")
        _check_shape(self.indices, 3, "indices")
        super().__post_init__()

    @property
    def name(self) -> str:
        return "mesh"


def _check_shape(array: Any, n_columns: int, name: str) -> None:
    """
    Check whether an array has the shape *(n, n_columns)* and raise an exception,
    if this is not the case.

    Parameters
    ----------
    array : array-like
        The array to check.
    n_columns : int
        The expected size of the second dimension.
    name : str
        The name of the array used in the error message.
    """
    shape = np.shape(array)
    if len(shape) != 2 or shape[1] != n_columns:
        raise ValueError(
            f"Expected shape (n,{n_columns}) for '{name}', but got shape {shape}"
        )
