from __future__ import annotations

__name__ = "biotite.interface.molviewspec"
__author__ = "Patrick Kunzmann"
__all__ = [
    "Color",
    "element_colors",
    "Representation",
    "Cartoon",
    "Backbone",
    "BallAndStick",
    "Line",
    "Spacefill",
    "Surface",
    "Putty",
    "Carbohydrate",
]

import re
from abc import ABCMeta, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, Literal
import numpy as np
from biotite.structure.atoms import AtomArray, AtomArrayStack
from biotite.typing import NDArray1

ColorLike = str | tuple[float, float, float]

# The Jmol colors for the most common elements
_ELEMENT_COLORS = {
    "H": "#ffffff",
    "C": "#909090",
    "N": "#3050f8",
    "O": "#ff0d0d",
    "F": "#90e050",
    "NA": "#ab5cf2",
    "MG": "#8aff00",
    "P": "#ff8000",
    "S": "#ffff30",
    "CL": "#1ff01f",
    "K": "#8f40d4",
    "CA": "#3dff00",
    "MN": "#9c7ac7",
    "FE": "#e06633",
    "CO": "#f090a0",
    "NI": "#50d050",
    "CU": "#c88033",
    "ZN": "#7d80b0",
    "SE": "#ffa100",
    "BR": "#a62929",
    "I": "#940094",
}
_UNKNOWN_ELEMENT_COLOR = "#ff1493"
_HEX_COLOR_PATTERN = re.compile(r"^#(?:[0-9a-fA-F]{3}){1,2}$")
_OPAQUE_HEX_COLOR_PATTERN = re.compile(r"^#[0-9a-fA-F]{6}[fF]{2}$")
# The color names supported by MolViewSpec
_COLOR_NAMES = frozenset(
    """
    aliceblue antiquewhite aqua aquamarine azure beige bisque black blanchedalmond blue
    blueviolet brown burlywood cadetblue chartreuse chocolate coral cornflower
    cornflowerblue cornsilk crimson cyan darkblue darkcyan darkgoldenrod darkgray
    darkgreen darkgrey darkkhaki darkmagenta darkolivegreen darkorange darkorchid
    darkred darksalmon darkseagreen darkslateblue darkslategray darkslategrey
    darkturquoise darkviolet deeppink deepskyblue dimgray dimgrey dodgerblue firebrick
    floralwhite forestgreen fuchsia gainsboro ghostwhite gold goldenrod gray green
    greenyellow grey honeydew hotpink indianred indigo ivory khaki laserlemon lavender
    lavenderblush lawngreen lemonchiffon lightblue lightcoral lightcyan lightgoldenrod
    lightgoldenrodyellow lightgray lightgreen lightgrey lightpink lightsalmon
    lightseagreen lightskyblue lightslategray lightslategrey lightsteelblue lightyellow
    lime limegreen linen magenta maroon mediumaquamarine mediumblue mediumorchid
    mediumpurple mediumseagreen mediumslateblue mediumspringgreen mediumturquoise
    mediumvioletred midnightblue mintcream mistyrose moccasin navajowhite navy oldlace
    olive olivedrab orange orangered orchid palegoldenrod palegreen paleturquoise
    palevioletred papayawhip peachpuff peru pink plum powderblue purple rebeccapurple
    red rosybrown royalblue saddlebrown salmon sandybrown seagreen seashell sienna
    silver skyblue slateblue slategray slategrey snow springgreen steelblue tan teal
    thistle tomato turquoise violet wheat white whitesmoke yellow yellowgreen
    """.split()
)


def normalize_color(color: ColorLike) -> str:
    """
    Convert a color into the string representation used by *MolViewSpec*.

    Parameters
    ----------
    color : str or tuple of (float, float, float)
        Either an *X11* color name (e.g. ``"red"``), a hexadecimal color code
        (e.g. ``"#ff0000"``) or an RGB tuple with values in the range from 0 to 1.

    Returns
    -------
    color : str
        The color name or the hexadecimal color code.
    """
    if isinstance(color, str):
        if _OPAQUE_HEX_COLOR_PATTERN.match(color) is not None:
            # MolViewSpec has no alpha channel: Remove it, if the color is opaque,
            # which allows using the colors from `biotite.colors`
            return color[:-2]
        if _HEX_COLOR_PATTERN.match(color) is None and color not in _COLOR_NAMES:
            raise ValueError(
                f"'{color}' is neither a hexadecimal color code nor a color name "
                "supported by MolViewSpec"
            )
        return color
    rgb = tuple(color)
    if len(rgb) != 3:
        raise ValueError(f"Expected 3 RGB values, but got {len(rgb)}")
    if any(not 0 <= value <= 1 for value in rgb):
        raise ValueError("RGB values must be in the range from 0 to 1")
    return "#" + "".join(f"{round(value * 255):02x}" for value in rgb)


def normalize_mask(mask: Any) -> NDArray1[Any, np.bool_] | None:
    """
    Convert an optional boolean mask into a boolean array.

    Parameters
    ----------
    mask : array-like, shape=(n,), dtype=bool or None
        The boolean mask.

    Returns
    -------
    mask : ndarray, shape=(n,), dtype=bool or None
        The mask as array.
    """
    if mask is None:
        return None
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.ndim != 1:
        raise TypeError("A mask must be a one-dimensional boolean array")
    return mask


@dataclass(frozen=True, eq=False)
class Color:
    """
    A uniform color applied to a :class:`Representation` or a part of it.

    Parameters
    ----------
    color : str or tuple of (float, float, float)
        Either an *X11* color name (e.g. ``"red"``), a hexadecimal color code
        (e.g. ``"#ff0000"``) or an RGB tuple with values in the range from 0 to 1.
        Colors with transparency are not supported:
        Use the `opacity` of the :class:`Representation` instead.
    mask : ndarray, shape=(n,), dtype=bool, optional
        The atoms to be colored.
        All selected atoms must also be part of the :class:`Representation` the color
        is applied to.
        By default, the entire representation is colored.

    Attributes
    ----------
    color, mask
        Same as the parameters.

    Examples
    --------

    >>> red = Color("red")
    >>> green_carbon = Color((0.0, 1.0, 0.0), atom_array.element == "C")
    """

    color: ColorLike
    mask: NDArray1[Any, np.bool_] | None = None

    def __post_init__(self) -> None:
        # Raise early on invalid input
        normalize_color(self.color)
        object.__setattr__(self, "mask", normalize_mask(self.mask))


def element_colors(
    atoms: AtomArray | AtomArrayStack,
    mask: NDArray1[Any, np.bool_] | None = None,
    colors: Mapping[str, ColorLike] | None = None,
) -> list[Color]:
    """
    Create the colors for coloring atoms by their chemical element.

    Parameters
    ----------
    atoms : AtomArray or AtomArrayStack
        The structure to be colored.
    mask : ndarray, shape=(n,), dtype=bool, optional
        The atoms to be colored.
        By default, all atoms are colored.
    colors : dict (str -> (str or tuple of (float, float, float))), optional
        Maps upper case element symbols to custom colors.
        These take precedence over the default *Jmol* colors.

    Returns
    -------
    colors : list of Color
        One :class:`Color` for each element in the selected atoms.
        Can be directly passed to a :class:`Representation`.

    Examples
    --------

    >>> # Use green carbon atoms
    >>> representation = BallAndStick(
    ...     colors=element_colors(atom_array, colors={"C": "green"})
    ... )
    """
    mask = normalize_mask(mask)
    if mask is None:
        mask = np.ones(atoms.array_length(), dtype=bool)
    if colors is None:
        colors = {}
    return [
        Color(
            colors.get(element, _ELEMENT_COLORS.get(element, _UNKNOWN_ELEMENT_COLOR)),
            mask & (atoms.element == element),
        )
        for element in np.unique(atoms.element[mask]).tolist()
    ]


@dataclass(frozen=True, eq=False)
class Representation(metaclass=ABCMeta):
    """
    The abstract base class of all visual representations of a structure.

    Parameters
    ----------
    mask : ndarray, shape=(n,), dtype=bool, optional
        The atoms to be displayed in this representation.
        By default, all atoms are displayed.
    colors : sequence of Color, optional
        The colors of the representation.
        Colors are applied in the given order, i.e. later colors override earlier
        ones for the atoms they have in common.
        By default, the color is chosen by the viewer.
    opacity : float, optional
        The opacity of the representation in the range from 0 (invisible) to
        1 (opaque).
    size_factor : float, optional
        Scales the size of the visuals, e.g. the radius of spheres and sticks,
        the thickness of a cartoon or the width of lines.

    Attributes
    ----------
    mask, colors, opacity, size_factor
        Same as the parameters.

    Notes
    -----
    A representation considers only the atoms selected by its `mask`.
    For example, bonds to atoms outside of the `mask` are not drawn and a
    :class:`Surface` is computed as if the remaining atoms would not exist.
    Hence, if only the color should differ between parts of a structure,
    use a single representation with multiple `colors` instead of
    multiple representations.
    """

    mask: NDArray1[Any, np.bool_] | None = None
    colors: Sequence[Color] = ()
    opacity: float = 1.0
    size_factor: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "mask", normalize_mask(self.mask))
        colors = tuple(self.colors)
        for color in colors:
            if not isinstance(color, Color):
                raise TypeError(f"Expected 'Color', but got '{type(color).__name__}'")
        object.__setattr__(self, "colors", colors)
        if not 0 <= self.opacity <= 1:
            raise ValueError("Opacity must be in the range from 0 to 1")
        if self.size_factor <= 0:
            raise ValueError("Size factor must be positive")

    @property
    @abstractmethod
    def name(self) -> str:
        """
        The name of the representation type in *MolViewSpec*.

        Returns
        -------
        name : str
            The value of the ``type`` parameter in the serialized
            ``representation`` node.
        """

    def params(self) -> dict[str, Any]:
        """
        Get the parameters of the ``representation`` node this object is
        serialized into.

        Returns
        -------
        params : dict
            The parameters of the node.
        """
        base_fields = {"mask", "colors", "opacity"}
        params = {"type": self.name}
        for f in fields(self):
            if f.name not in base_fields:
                params[f.name] = getattr(self, f.name)
        return params


_REPRESENTATION_DOC = """
    {summary}

    Parameters
    ----------
    mask : ndarray, shape=(n,), dtype=bool, optional
        The atoms to be displayed in this representation.
        By default, all atoms are displayed.
    colors : sequence of Color, optional
        The colors of the representation.
        Colors are applied in the given order, i.e. later colors override earlier
        ones for the atoms they have in common.
        By default, the color is chosen by the viewer.
    opacity : float, optional
        The opacity of the representation in the range from 0 (invisible) to
        1 (opaque).
    size_factor : float, optional
        Scales the size of the visuals.{params}

    Attributes
    ----------
    {attributes}
        Same as the parameters.
"""
_IGNORE_HYDROGENS_DOC = """
    ignore_hydrogens : bool, optional
        If set to true, hydrogen atoms are not displayed."""


def _document(summary: str, **params: str) -> Callable[[type], type]:
    """
    Create a decorator that sets the docstring of a :class:`Representation`
    subclass, to avoid repeating the documentation of the shared parameters.
    """

    def decorator(cls: type) -> type:
        attributes = ["mask", "colors", "opacity", "size_factor"] + list(params)
        cls.__doc__ = _REPRESENTATION_DOC.format(
            summary=summary,
            params="".join(params.values()),
            attributes=", ".join(attributes),
        )
        return cls

    return decorator


@_document(
    "Display the backbone of polymers as cartoon.",
    tubular_helices="""
    tubular_helices : bool, optional
        If set to true, helices are displayed as cylinders.""",
)
@dataclass(frozen=True, eq=False)
class Cartoon(Representation):
    tubular_helices: bool = False

    @property
    def name(self) -> str:
        return "cartoon"


@_document("Display the backbone of polymers as tube through the backbone atoms.")
@dataclass(frozen=True, eq=False)
class Backbone(Representation):
    @property
    def name(self) -> str:
        return "backbone"


@_document(
    "Display atoms as spheres and bonds as sticks.",
    ignore_hydrogens=_IGNORE_HYDROGENS_DOC,
)
@dataclass(frozen=True, eq=False)
class BallAndStick(Representation):
    ignore_hydrogens: bool = False

    @property
    def name(self) -> str:
        return "ball_and_stick"


@_document("Display bonds as lines.", ignore_hydrogens=_IGNORE_HYDROGENS_DOC)
@dataclass(frozen=True, eq=False)
class Line(Representation):
    ignore_hydrogens: bool = False

    @property
    def name(self) -> str:
        return "line"


@_document(
    "Display atoms as space-filling spheres.", ignore_hydrogens=_IGNORE_HYDROGENS_DOC
)
@dataclass(frozen=True, eq=False)
class Spacefill(Representation):
    ignore_hydrogens: bool = False

    @property
    def name(self) -> str:
        return "spacefill"


@_document(
    "Display the surface of the selected atoms.",
    surface_type="""
    surface_type : {'molecular', 'gaussian'}, optional
        The type of the surface.""",
    ignore_hydrogens=_IGNORE_HYDROGENS_DOC,
)
@dataclass(frozen=True, eq=False)
class Surface(Representation):
    surface_type: Literal["molecular", "gaussian"] = "molecular"
    ignore_hydrogens: bool = False

    @property
    def name(self) -> str:
        return "surface"


@_document(
    "Display the backbone of polymers as tube with variable radius.",
    size_theme="""
    size_theme : {'uniform', 'uncertainty'}, optional
        If set to ``'uncertainty'``, the radius of the tube is determined by the
        B-factor of the atoms.
        Otherwise, the radius is constant.""",
)
@dataclass(frozen=True, eq=False)
class Putty(Representation):
    size_theme: Literal["uniform", "uncertainty"] = "uniform"

    @property
    def name(self) -> str:
        return "putty"


@_document("Display carbohydrates as symbols (*3D-SNFG*).")
@dataclass(frozen=True, eq=False)
class Carbohydrate(Representation):
    @property
    def name(self) -> str:
        return "carbohydrate"
