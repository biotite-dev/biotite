"""
This module provides functions for calculation of molecular surfaces,
their area and surface-based measures.
"""

__name__ = "biotite.structure"
__author__ = "Patrick Kunzmann"
__all__ = [
    "sasa",
    "solvent_accessible_surface",
    "solvent_excluded_surface",
    "shape_complementarity",
]

from collections.abc import Callable
from typing import Literal
import numpy as np
from biotite.rust.structure import sasa as rust_sasa
from biotite.rust.structure import (
    solvent_accessible_surface as rust_solvent_accessible_surface,
)
from biotite.rust.structure import (
    solvent_excluded_surface as rust_solvent_excluded_surface,
)
from biotite.structure.atoms import AtomArray
from biotite.structure.celllist import CellList
from biotite.structure.filter import (
    filter_heavy,
    filter_monoatomic_ions,
    filter_solvent,
)
from biotite.structure.info.radii import vdw_radius_protor, vdw_radius_single
from biotite.typing import XYZ, K, M, N, NDArray1, NDArray2
from biotite.util import map_unique

# Spheres whose radii fall into the same bin share the same sphere points
_RADIUS_BIN_WIDTH = 0.05
# The radius for the first attempt to find the nearest point on another surface
_INITIAL_SEARCH_RADIUS = 1.5


def sasa(
    array: AtomArray[N],
    probe_radius: float = 1.4,
    atom_filter: NDArray1[N, np.bool_] | None = None,
    ignore_ions: bool = True,
    point_number: int = 1000,
    point_distr: (
        Literal["Fibonacci"] | Callable[[int], NDArray2[int, XYZ, np.floating]]
    ) = "Fibonacci",
    vdw_radii: Literal["ProtOr", "Single"] | NDArray1[N, np.floating] = "ProtOr",
) -> NDArray1[N, np.floating]:
    """
    sasa(array, probe_radius=1.4, atom_filter=None, ignore_ions=True,
         point_number=1000, point_distr="Fibonacci", vdw_radii="ProtOr")

    Calculate the *Solvent Accessible Surface Area* (SASA) of a protein.

    This function uses the Shrake-Rupley ("rolling probe")
    algorithm :footcite:`Shrake1973`:
    Every atom is occupied by a evenly distributed point mesh. The
    points that can be reached by the "rolling probe", are surface
    accessible.

    Parameters
    ----------
    array : AtomArray
        The protein model to calculate the SASA for.
    probe_radius : float, optional
        The VdW-radius of the solvent molecules.
    atom_filter : ndarray, dtype=bool, optional
        If this parameter is given, SASA is only calculated for the
        filtered atoms.
    ignore_ions : bool, optional
        If true, all monoatomic ions are removed before SASA calculation.
    point_number : int, optional
        The number of points in the mesh occupying each atom for SASA
        calculation.
        The SASA calculation time is proportional to the amount of sphere points.
    point_distr : {'Fibonacci'} or function, optional
        If a function is given, the function is used to calculate the
        point distribution for the mesh.
        The function must take `float` *n* as parameter and return a
        *(n x 3)* :class:`ndarray` containing points on the surface of a unit sphere.
        Alternatively a string can be given to choose a built-in
        distribution:

            - **Fibonacci** - Distribute points using a golden section spiral.

        By default *Fibonacci* is used.
    vdw_radii : {'ProtOr', 'Single'} or ndarray, dtype=float, optional
        Indicates the set of VdW radii to be used. If an `array`-length
        :class:`ndarray` is given, each atom gets the radius at the
        corresponding index. Radii given for atoms that are not used in
        SASA calculation (e.g. solvent atoms) can have arbitrary values
        (e.g. `NaN`). If instead a string is given, one of the
        built-in sets is used:

            - **ProtOr** - A set, which does not require hydrogen atoms
              in the model. Suitable for crystal structures.
              :footcite:`Tsai1999`
            - **Single** - A set, which uses a defined VdW radius for
              every single atom, therefore hydrogen atoms are required
              in the model (e.g. NMR elucidated structures).
              Values for main group elements are taken from :footcite:`Mantina2009`,
              and for relevant transition metals from the :footcite:`RDKit`.

        By default *ProtOr* is used.

    Returns
    -------
    sasa : ndarray, dtype=bool, shape=(n,)
        Atom-wise SASA. `NaN` for atoms where SASA has not been
        calculated
        (solvent atoms, hydrogen atoms (ProtOr), atoms not in `filter`).

    References
    ----------

    .. footbibliography::
    """
    sasa_filter, occlusion_filter, radii = _select_atoms(
        array, atom_filter, ignore_ions, vdw_radii
    )
    sphere_points = _get_point_distribution(point_distr)(point_number)
    sphere_points = sphere_points.astype(np.float32, copy=False)

    sasa = np.full(array.array_length(), np.nan, dtype=np.float32)
    sasa[occlusion_filter] = rust_sasa(
        array.coord[occlusion_filter],
        radii[occlusion_filter],
        probe_radius,
        sphere_points,
        sasa_filter[occlusion_filter],
    )
    return sasa  # pyright: ignore[reportReturnType]


def solvent_accessible_surface(
    array: AtomArray[N],
    probe_radius: float = 1.4,
    atom_filter: NDArray1[N, np.bool_] | None = None,
    ignore_ions: bool = True,
    point_density: float = 15.0,
    point_distr: (
        Literal["Fibonacci"] | Callable[[int], NDArray2[int, XYZ, np.floating]]
    ) = "Fibonacci",
    vdw_radii: Literal["ProtOr", "Single"] | NDArray1[N, np.floating] = "ProtOr",
) -> tuple[
    NDArray2[K, XYZ, np.floating],
    NDArray2[K, XYZ, np.floating],
    NDArray1[K, np.integer],
]:
    """
    solvent_accessible_surface(array, probe_radius=1.4, atom_filter=None,
                               ignore_ions=True, point_density=15.0,
                               point_distr="Fibonacci", vdw_radii="ProtOr")

    Calculate points on the *Solvent Accessible Surface* (SAS) of a molecule.

    The SAS comprises all positions the center of a spherical solvent probe can
    adopt, while the probe touches the molecule without overlapping any of its
    atoms :footcite:`Lee1971`.

    Parameters
    ----------
    array : AtomArray
        The molecule to calculate the surface for.
    probe_radius : float, optional
        The VdW-radius of the solvent molecules.
    atom_filter : ndarray, dtype=bool, optional
        If this parameter is given, surface points are only calculated for the
        filtered atoms.
        The other atoms are still able to occlude the surface.
    ignore_ions : bool, optional
        If true, all monoatomic ions are removed before the surface calculation.
    point_density : float, optional
        The number of surface points per Å².
        The calculation time is proportional to the point density.
    point_distr : {'Fibonacci'} or function, optional
        If a function is given, the function is used to distribute the points on
        each sphere.
        The function must take `int` *n* as parameter and return a
        *(n x 3)* :class:`ndarray` containing points on the surface of a unit sphere.
        Alternatively a string can be given to choose a built-in
        distribution:

            - **Fibonacci** - Distribute points using a golden section spiral.

        By default *Fibonacci* is used.
    vdw_radii : {'ProtOr', 'Single'} or ndarray, dtype=float, optional
        Indicates the set of VdW radii to be used. If an `array`-length
        :class:`ndarray` is given, each atom gets the radius at the
        corresponding index. Radii given for atoms that are not part of the
        molecule (e.g. solvent atoms) can have arbitrary values
        (e.g. `NaN`). If instead a string is given, one of the
        built-in sets is used:

            - **ProtOr** - A set, which does not require hydrogen atoms
              in the model. Suitable for crystal structures.
              :footcite:`Tsai1999`
            - **Single** - A set, which uses a defined VdW radius for
              every single atom, therefore hydrogen atoms are required
              in the model (e.g. NMR elucidated structures).
              Values for main group elements are taken from :footcite:`Mantina2009`,
              and for relevant transition metals from the :footcite:`RDKit`.

        By default *ProtOr* is used.

    Returns
    -------
    coord : ndarray, dtype=float, shape=(k,3)
        The coordinates of the surface points.
    normals : ndarray, dtype=float, shape=(k,3)
        The unit vector perpendicular to the surface at each surface point.
        It points away from the molecule.
    index : ndarray, dtype=int, shape=(k,)
        The index of the atom in `array` each surface point belongs to.

    See Also
    --------
    solvent_excluded_surface : The surface in contact with the solvent probe.
    sasa : The area of the *Solvent Accessible Surface*.

    Notes
    -----
    The surface is sampled using the Shrake-Rupley algorithm
    :footcite:`Shrake1973`:
    Every atom, expanded by the probe radius, is covered by evenly distributed
    points.
    The points that are not within the expanded sphere of another atom
    are part of the surface.

    Each surface point represents an area of approximately ``1 / point_density``.
    To keep the point density constant across atoms, the number of points covering
    an atom depends on its radius.

    References
    ----------

    .. footbibliography::
    """
    surface_filter, occlusion_filter, radii = _select_atoms(
        array, atom_filter, ignore_ions, vdw_radii
    )
    coord, normals, index = rust_solvent_accessible_surface(
        array.coord[occlusion_filter],
        radii[occlusion_filter],
        probe_radius,
        _create_sphere_points(
            radii[occlusion_filter] + probe_radius, point_density, point_distr
        ),
        surface_filter[occlusion_filter],
    )
    return coord, normals, _map_index(index, occlusion_filter)


def solvent_excluded_surface(
    array: AtomArray[N],
    probe_radius: float = 1.4,
    atom_filter: NDArray1[N, np.bool_] | None = None,
    ignore_ions: bool = True,
    point_density: float = 15.0,
    point_distr: (
        Literal["Fibonacci"] | Callable[[int], NDArray2[int, XYZ, np.floating]]
    ) = "Fibonacci",
    vdw_radii: Literal["ProtOr", "Single"] | NDArray1[N, np.floating] = "ProtOr",
) -> tuple[
    NDArray2[K, XYZ, np.floating],
    NDArray2[K, XYZ, np.floating],
    NDArray1[K, np.integer],
]:
    """
    solvent_excluded_surface(array, probe_radius=1.4, atom_filter=None,
                             ignore_ions=True, point_density=15.0,
                             point_distr="Fibonacci", vdw_radii="ProtOr")

    Calculate points on the *Solvent Excluded Surface* (SES) of a molecule.

    The SES, also called *molecular surface* or *Connolly surface*, is the
    surface the inward-facing side of a spherical solvent probe traces, while
    the probe rolls over the molecule :footcite:`Richards1977`.
    It comprises the parts of the VdW surface the probe is able to touch and the
    *reentrant* surface, which spans the crevices between the atoms the probe
    cannot enter.

    Parameters
    ----------
    array : AtomArray
        The molecule to calculate the surface for.
    probe_radius : float, optional
        The VdW-radius of the solvent molecules.
    atom_filter : ndarray, dtype=bool, optional
        If this parameter is given, surface points are only calculated for the
        filtered atoms.
        The other atoms are still able to occlude the surface.
        A reentrant surface patch is included, if at least one of the atoms
        touched by the probe is in the filter.
    ignore_ions : bool, optional
        If true, all monoatomic ions are removed before the surface calculation.
    point_density : float, optional
        The number of surface points per Å².
        The calculation time is proportional to the point density.
    point_distr : {'Fibonacci'} or function, optional
        If a function is given, the function is used to distribute the points on
        each atom sphere and probe sphere.
        The function must take `int` *n* as parameter and return a
        *(n x 3)* :class:`ndarray` containing points on the surface of a unit sphere.
        Alternatively a string can be given to choose a built-in
        distribution:

            - **Fibonacci** - Distribute points using a golden section spiral.

        By default *Fibonacci* is used.
    vdw_radii : {'ProtOr', 'Single'} or ndarray, dtype=float, optional
        Indicates the set of VdW radii to be used. If an `array`-length
        :class:`ndarray` is given, each atom gets the radius at the
        corresponding index. Radii given for atoms that are not part of the
        molecule (e.g. solvent atoms) can have arbitrary values
        (e.g. `NaN`). If instead a string is given, one of the
        built-in sets is used:

            - **ProtOr** - A set, which does not require hydrogen atoms
              in the model. Suitable for crystal structures.
              :footcite:`Tsai1999`
            - **Single** - A set, which uses a defined VdW radius for
              every single atom, therefore hydrogen atoms are required
              in the model (e.g. NMR elucidated structures).
              Values for main group elements are taken from :footcite:`Mantina2009`,
              and for relevant transition metals from the :footcite:`RDKit`.

        By default *ProtOr* is used.

    Returns
    -------
    coord : ndarray, dtype=float, shape=(k,3)
        The coordinates of the surface points.
    normals : ndarray, dtype=float, shape=(k,3)
        The unit vector perpendicular to the surface at each surface point.
        It points away from the molecule.
    index : ndarray, dtype=int, shape=(k,)
        The index of the atom in `array` each surface point belongs to.
        Points on the reentrant surface do not belong to a single atom
        and therefore have the index ``-1``.

    See Also
    --------
    solvent_accessible_surface : The surface traced by the center of the solvent probe.
    shape_complementarity : Compare the surfaces of two molecules in contact.

    Notes
    -----
    The surface is assembled from three types of patches, one for each number of
    atoms the probe is able to touch simultaneously :footcite:`Connolly1983`:

    - *Contact* patches - The probe touches a single atom.
      The patch is the part of the VdW surface of the atom the probe is able
      to touch.
    - *Toroidal* patches - The probe touches two atoms, while it rolls around
      the axis connecting them.
      The patch is the saddle-shaped inward-facing part of the probe surface
      between the two atoms.
    - *Concave* patches - The probe touches three atoms and is therefore fixed.
      The patch is the spherical triangle on the probe surface between
      the three atoms, or the spherical polygon, if the probe touches more than
      three atoms.

    Toroidal and concave patches jointly form the reentrant surface
    :footcite:`Richards1977`.
    Where probes at different positions overlap, their reentrant patches intersect
    each other.
    The parts of a patch beyond such an intersection are only removed, if
    the intersecting probe touches three atoms or if it is located on the opposite
    side of the same toroidal patch.
    In rare cases this leaves surface points that lie slightly within another probe.

    All types of patches are sampled with the same point density:
    Each surface point represents an area of approximately ``1 / point_density``.
    To keep the point density constant across atoms, the number of points covering
    an atom depends on its radius.

    The center of the solvent probe touching the surface at a point is
    ``coord + probe_radius * normals``.
    Hence, this expression converts the points into the corresponding points on the
    *Solvent Accessible Surface*.

    References
    ----------

    .. footbibliography::

    Examples
    --------
    Depict the relation between the *Solvent Excluded Surface* and the
    *Solvent Accessible Surface* in a slice through a protein:

    >>> import matplotlib.pyplot as plt
    >>> import biotite
    >>> probe_radius = 1.4
    >>> ses_coord, normals, _ = solvent_excluded_surface(
    ...     atom_array, probe_radius, point_density=200
    ... )
    >>> # Move each surface point to the center of the probe touching it
    >>> sas_coord = ses_coord + probe_radius * normals
    >>> # Select the points in a 0.1 Å thick slice through the center of the protein
    >>> center = atom_array.coord[:, 2].mean()
    >>> ses_slice = ses_coord[np.abs(ses_coord[:, 2] - center) < 0.05]
    >>> sas_slice = sas_coord[np.abs(sas_coord[:, 2] - center) < 0.05]
    >>> fig, ax = plt.subplots(layout="constrained")
    >>> _ = ax.scatter(
    ...     *ses_slice[:, :2].T,
    ...     s=2,
    ...     color=biotite.colors["darkorange"],
    ...     label="Solvent excluded surface",
    ... )
    >>> _ = ax.scatter(
    ...     *sas_slice[:, :2].T,
    ...     s=2,
    ...     color=biotite.colors["dimgreen"],
    ...     label="Solvent accessible surface",
    ... )
    >>> _ = ax.set(aspect="equal", xlabel="x (Å)", ylabel="y (Å)")
    >>> _ = fig.legend(loc="outside lower center", ncols=2, markerscale=4)
    """
    surface_filter, occlusion_filter, radii = _select_atoms(
        array, atom_filter, ignore_ions, vdw_radii
    )
    coord, normals, index = rust_solvent_excluded_surface(
        array.coord[occlusion_filter],
        radii[occlusion_filter],
        probe_radius,
        _create_sphere_points(
            np.append(radii[occlusion_filter], probe_radius),
            point_density,
            point_distr,
        ),
        surface_filter[occlusion_filter],
    )
    return coord, normals, _map_index(index, occlusion_filter)


def shape_complementarity(
    chain1: AtomArray[N],
    chain2: AtomArray[M],
    probe_radius: float = 1.7,
    weight: float = 0.5,
    band_width: float = 1.5,
    interface_distance: float = 8.0,
    point_density: float = 15.0,
    point_distr: (
        Literal["Fibonacci"] | Callable[[int], NDArray2[int, XYZ, np.floating]]
    ) = "Fibonacci",
    vdw_radii: (
        Literal["ProtOr", "Single"]
        | tuple[NDArray1[N, np.floating], NDArray1[M, np.floating]]
    ) = "ProtOr",
) -> float:
    r"""
    shape_complementarity(chain1, chain2, probe_radius=1.7, weight=0.5,
                          band_width=1.5, interface_distance=8.0,
                          point_density=15.0, point_distr="Fibonacci",
                          vdw_radii="ProtOr")

    Calculate the shape complementarity :math:`S_c` of the interface between two
    molecules :footcite:`Lawrence1993`.

    :math:`S_c` measures the geometric fit of the two surfaces in an interface.
    It is :math:`1` for two perfectly meshing surfaces and approaches :math:`0`
    for surfaces that are unrelated to each other.
    It is defined as:

    .. math::

        S_c = \frac{1}{2} \left(
            \operatorname*{median}_{x_A} S_{A \rightarrow B}(x_A)
            + \operatorname*{median}_{x_B} S_{B \rightarrow A}(x_B)
        \right)

    .. math::

        S_{A \rightarrow B}(x_A) = -(n_A \cdot n_B) \cdot e^{-w |x_A - x_B|^2}

    :math:`x_A` is a point on the surface of the first molecule within the
    interface and :math:`x_B` is the point nearest to it on the surface of the
    second molecule.
    :math:`n_A` and :math:`n_B` are the outward pointing normals of the surfaces at
    these points and :math:`w` is the `weight`.
    :math:`S_{B \rightarrow A}` is defined likewise with swapped roles of the
    molecules.

    Parameters
    ----------
    chain1, chain2 : AtomArray
        The two molecules forming the interface.
    probe_radius : float, optional
        The radius of the probe that defines the *Solvent Excluded Surface*
        of each molecule.
    weight : float, optional
        The weight :math:`w` of the distance between the two surfaces in
        :math:`\text{Å}^{-2}`.
        The higher the weight, the more gaps between the surfaces are penalized.
    band_width : float, optional
        The width of the band at the periphery of the interface, that is
        not taken into account.
    interface_distance : float, optional
        Only atoms within this distance to any atom of the other molecule
        contribute surface points.
        The value merely needs to be large enough to include all atoms in the
        interface and its periphery.
    point_density : float, optional
        The number of surface points per Å².
    point_distr : {'Fibonacci'} or function, optional
        If a function is given, the function is used to distribute the points on
        each atom sphere and probe sphere.
        The function must take `int` *n* as parameter and return a
        *(n x 3)* :class:`ndarray` containing points on the surface of a unit sphere.
        Alternatively a string can be given to choose a built-in
        distribution:

            - **Fibonacci** - Distribute points using a golden section spiral.

        By default *Fibonacci* is used.
    vdw_radii : {'ProtOr', 'Single'} or tuple of (ndarray, dtype=float), optional
        Indicates the set of VdW radii to be used. If a tuple of two
        :class:`ndarray` objects is given, each atom in `chain1` and `chain2`,
        respectively, gets the radius at the corresponding index.
        Radii given for atoms that are not part of the molecules
        (e.g. solvent atoms) can have arbitrary values (e.g. `NaN`).
        If instead a string is given, one of the built-in sets is used:

            - **ProtOr** - A set, which does not require hydrogen atoms
              in the model. Suitable for crystal structures.
              :footcite:`Tsai1999`
            - **Single** - A set, which uses a defined VdW radius for
              every single atom, therefore hydrogen atoms are required
              in the model (e.g. NMR elucidated structures).
              Values for main group elements are taken from :footcite:`Mantina2009`,
              and for relevant transition metals from the :footcite:`RDKit`.

        By default *ProtOr* is used.

    Returns
    -------
    sc : float
        The shape complementarity.
        *NaN*, if the two molecules do not form an interface.

    See Also
    --------
    solvent_excluded_surface : The surface the shape complementarity is based on.

    Notes
    -----
    The calculation comprises the following steps:

    1. The *Solvent Excluded Surface* of each molecule is calculated separately.
    2. Only the surface points buried by the other molecule are kept, i.e. those
       points, where the probe would overlap with the other molecule.
    3. Buried points within `band_width` of a non-buried point are removed.
    4. For each remaining point :math:`x_A` on the surface of the first molecule
       the nearest point :math:`x_B` on the surface of the second molecule is
       found and :math:`S_{A \rightarrow B}(x_A)` is computed.
       It is high, if the surfaces face each other at close distance.
       Likewise, :math:`S_{B \rightarrow A}` is computed for each point on the
       surface of the second molecule.
    5. :math:`S_c` is the average of the medians of
       :math:`S_{A \rightarrow B}` and :math:`S_{B \rightarrow A}`.

    Although :math:`S_c` is relatively insensitive to the precise atom radii
    :footcite:`Lawrence1993`, it is not independent of them:
    Smaller radii widen the gap between the surfaces, which usually decreases
    :math:`S_c`.
    Therefore, values obtained with different sets of radii, e.g. from
    different programs, may deviate from each other.

    References
    ----------

    .. footbibliography::

    Examples
    --------

    Compute the complementarity between the two halves of a miniprotein:

    >>> helix = atom_array[atom_array.res_id <= 10]
    >>> remainder = atom_array[atom_array.res_id > 10]
    >>> print(f"{shape_complementarity(helix, remainder):.2f}")
    0.75
    """
    chains: tuple[AtomArray, AtomArray] = (chain1, chain2)
    radii_per_chain = (
        (vdw_radii, vdw_radii) if isinstance(vdw_radii, str) else vdw_radii
    )
    coord = []
    radii = []
    for chain, chain_radii in zip(chains, radii_per_chain):
        _, occlusion_filter, all_radii = _select_atoms(chain, None, True, chain_radii)
        coord.append(chain.coord[occlusion_filter])
        radii.append(all_radii[occlusion_filter])
    if len(coord[0]) == 0 or len(coord[1]) == 0:
        return np.nan

    # The index '1 - i' refers to the respective partner molecule
    surfaces = [
        _interface_surface(
            coord[i],
            radii[i],
            coord[1 - i],
            radii[1 - i],
            probe_radius,
            band_width,
            interface_distance,
            point_density,
            point_distr,
        )
        for i in range(2)
    ]
    if any(len(surface_coord) == 0 for surface_coord, _ in surfaces):
        return np.nan

    return float(
        np.mean(
            [
                np.median(_complementarity(*surfaces[i], *surfaces[1 - i], weight))
                for i in range(2)
            ]
        )
    )


def _select_atoms(
    array: AtomArray[N],
    atom_filter: NDArray1[N, np.bool_] | None,
    ignore_ions: bool,
    vdw_radii: Literal["ProtOr", "Single"] | NDArray1[N, np.floating],
) -> tuple[NDArray1[N, np.bool_], NDArray1[N, np.bool_], NDArray1[N, np.floating]]:
    """
    Select the atoms that are part of a surface calculation and get their VdW radii.

    Parameters
    ----------
    array : AtomArray
        The structure to calculate the surface for.
    atom_filter : ndarray, dtype=bool or None
        If given, the surface is only calculated for the filtered atoms.
    ignore_ions : bool
        If true, all monoatomic ions are excluded from the calculation.
    vdw_radii : {'ProtOr', 'Single'} or ndarray, dtype=float
        The set of VdW radii to be used or the radius for each atom.

    Returns
    -------
    surface_filter : ndarray, dtype=bool
        The atoms the surface is calculated for.
    occlusion_filter : ndarray, dtype=bool
        The atoms that are able to occlude the surface of other atoms.
        `surface_filter` is a subset of this filter.
    radii : ndarray, dtype=float
        The VdW radius of each atom.
        The value is only defined for atoms in `occlusion_filter`.
    """
    if atom_filter is not None:
        # Filter for all atoms to calculate the surface for
        surface_filter = np.array(atom_filter, dtype=bool)
    else:
        surface_filter = np.ones(len(array), dtype=bool)
    # Only include atoms within finite coordinates
    surface_filter &= np.isfinite(array.coord).all(axis=-1)
    # Filter for all atoms that are considered for occlusion calculation
    # surface_filter is subfilter of occlusion_filter
    occlusion_filter = np.ones(len(array), dtype=bool)
    # Remove water residues, since it is the solvent
    filter = ~filter_solvent(array)
    surface_filter = surface_filter & filter
    occlusion_filter = occlusion_filter & filter
    if ignore_ions:
        filter = ~filter_monoatomic_ions(array)
        surface_filter = surface_filter & filter
        occlusion_filter = occlusion_filter & filter

    if isinstance(vdw_radii, np.ndarray):
        radii = vdw_radii.astype(np.float32)
        if len(radii) != array.array_length():
            raise ValueError(
                f"Amount VdW radii ({len(radii)}) and "
                f"amount of atoms ({array.array_length()}) are not equal"
            )
    elif vdw_radii == "ProtOr":
        filter = filter_heavy(array)
        surface_filter = surface_filter & filter
        occlusion_filter = occlusion_filter & filter
        # 1.8 is default radius
        radii = _map_radii(
            vdw_radius_protor, 1.8, occlusion_filter, array.res_name, array.atom_name
        )
    elif vdw_radii == "Single":
        # 1.5 is default radius
        radii = _map_radii(vdw_radius_single, 1.8, occlusion_filter, array.element)
    else:
        raise KeyError(f"'{vdw_radii}' is not a valid radii set")

    return surface_filter, occlusion_filter, radii  # pyright: ignore[reportReturnType]


def _get_point_distribution(
    point_distr: (
        Literal["Fibonacci"] | Callable[[int], NDArray2[int, XYZ, np.floating]]
    ),
) -> Callable[[int], NDArray2[int, XYZ, np.floating]]:
    """
    Get the function that distributes a given number of points on a unit sphere.
    """
    if callable(point_distr):
        return point_distr
    elif point_distr == "Fibonacci":
        return _create_fibonacci_points  # pyright: ignore[reportReturnType]
    else:
        raise ValueError(f"'{point_distr}' is not a valid point distribution")


def _map_radii(
    radius_function: Callable[..., float | None],
    default_radius: float,
    occlusion_filter: NDArray1[N, np.bool_],
    *annotations: NDArray1[N, np.str_],
) -> NDArray1[N, np.floating]:
    """
    Get the VdW radius for each filtered atom from the given annotations.

    A structure contains far fewer distinct annotation combinations
    (e.g. residue/atom name pairs) than atoms, hence `radius_function` is
    only called once per distinct combination.
    """

    def radius_or_default(*values: str) -> float:
        radius = radius_function(*values)
        return default_radius if radius is None else radius

    radii = np.full(len(occlusion_filter), np.nan, dtype=np.float32)
    radii[occlusion_filter] = map_unique(
        radius_or_default, *(annot[occlusion_filter] for annot in annotations)
    )
    return radii  # pyright: ignore[reportReturnType]


def _create_fibonacci_points(n: int) -> NDArray2[int, XYZ, np.floating]:
    """
    Get an array of approximately equidistant points on a unit sphere surface
    using a golden section spiral.
    """
    phi = (3 - np.sqrt(5)) * np.pi * np.arange(n)
    z = np.linspace(1 - 1.0 / n, 1.0 / n - 1, n)
    radius = np.sqrt(1 - z * z)
    coords = np.zeros((n, 3))
    coords[:, 0] = radius * np.cos(phi)
    coords[:, 1] = radius * np.sin(phi)
    coords[:, 2] = z
    return coords  # pyright: ignore[reportReturnType]


def _interface_surface(
    coord: NDArray2[N, XYZ, np.floating],
    radii: NDArray1[N, np.floating],
    partner_coord: NDArray2[M, XYZ, np.floating],
    partner_radii: NDArray1[M, np.floating],
    probe_radius: float,
    band_width: float,
    interface_distance: float,
    point_density: float,
    point_distr: (
        Literal["Fibonacci"] | Callable[[int], NDArray2[int, XYZ, np.floating]]
    ),
) -> tuple[NDArray2[K, XYZ, np.floating], NDArray2[K, XYZ, np.floating]]:
    """
    Calculate the part of the *Solvent Excluded Surface* of a molecule that is buried
    by a partner molecule, excluding the periphery of this part.

    Parameters
    ----------
    coord, radii : ndarray, dtype=float
        The coordinates and VdW radii of the atoms in the molecule.
    partner_coord, partner_radii : ndarray, dtype=float
        The coordinates and VdW radii of the atoms in the partner molecule.
    probe_radius : float
        The radius of the solvent probe.
    band_width : float
        Buried surface points within this distance to a non-buried surface point
        are excluded.
    interface_distance : float
        Only atoms within this distance to any atom of the partner molecule
        contribute surface points.
    point_density : float
        The number of surface points per Å².
    point_distr : {'Fibonacci'} or function
        The distribution of points on each sphere.

    Returns
    -------
    coord, normals : ndarray, dtype=float, shape=(k,3)
        The surface points and their normals.
    """
    is_near_partner = _is_within_any(
        coord, partner_coord, np.full(len(partner_coord), interface_distance)
    )
    surface_coord, normals, _ = rust_solvent_excluded_surface(
        coord,
        radii,
        probe_radius,
        _create_sphere_points(
            np.append(radii, probe_radius), point_density, point_distr
        ),
        is_near_partner,
    )

    # A surface point is buried by the partner, if the probe touching the surface
    # at this point would overlap with the partner
    is_buried = _is_within_any(
        surface_coord + probe_radius * normals,
        partner_coord,
        partner_radii + probe_radius,
    )
    # Remove the points in the periphery of the buried surface
    is_in_interface = is_buried & ~_is_within_any(
        surface_coord,
        surface_coord[~is_buried],
        np.full(np.count_nonzero(~is_buried), band_width),
    )
    return surface_coord[is_in_interface], normals[is_in_interface]


def _complementarity(
    coord: NDArray2[N, XYZ, np.floating],
    normals: NDArray2[N, XYZ, np.floating],
    partner_coord: NDArray2[M, XYZ, np.floating],
    partner_normals: NDArray2[M, XYZ, np.floating],
    weight: float,
) -> NDArray1[N, np.floating]:
    """
    Calculate for each point on a surface, how well it complements the nearest point
    on the surface of the partner molecule.

    Parameters
    ----------
    coord, normals : ndarray, dtype=float
        The surface points and their normals.
    partner_coord, partner_normals : ndarray, dtype=float
        The surface points of the partner molecule and their normals.
    weight : float
        The weight of the distance between the two surfaces.

    Returns
    -------
    complementarity : ndarray, dtype=float
        The complementarity for each surface point.
    """
    nearest_index, nearest_distance = _find_nearest(coord, partner_coord)
    # As both normals point outward, they are antiparallel for perfectly meshing surfaces
    alignment = -np.sum(normals * partner_normals[nearest_index], axis=-1)
    return alignment * np.exp(-weight * nearest_distance**2)  # pyright: ignore[reportReturnType]


def _find_nearest(
    query: NDArray2[N, XYZ, np.floating], reference: NDArray2[M, XYZ, np.floating]
) -> tuple[NDArray1[N, np.integer], NDArray1[N, np.floating]]:
    """
    Find the nearest reference point for each query point.

    Parameters
    ----------
    query : ndarray, dtype=float
        The points to find the nearest reference point for.
    reference : ndarray, dtype=float
        The points to choose from.
        There must be at least one point.

    Returns
    -------
    index : ndarray, dtype=int
        The index of the nearest reference point for each query point.
    distance : ndarray, dtype=float
        The distance to the nearest reference point.
    """
    radius = _INITIAL_SEARCH_RADIUS
    cell_list = CellList(reference, radius)
    nearest_index = np.zeros(len(query), dtype=int)
    nearest_distance = np.zeros(len(query), dtype=np.float32)
    # Query points without a known nearest reference point
    pending = np.arange(len(query))
    while len(pending) > 0:
        candidates = cell_list.get_atoms(query[pending], radius)
        # Double the radius in each iteration, until each query point has a candidate
        radius *= 2
        if candidates.shape[1] == 0:
            continue
        candidate_distances = np.linalg.norm(
            query[pending, np.newaxis] - reference[candidates], axis=-1
        )
        candidate_distances[candidates == -1] = np.inf
        nearest_candidate = np.argmin(candidate_distances, axis=1)
        is_found = np.any(candidates != -1, axis=1)
        found = pending[is_found]
        nearest_index[found] = candidates[is_found, nearest_candidate[is_found]]
        nearest_distance[found] = candidate_distances[
            is_found, nearest_candidate[is_found]
        ]
        pending = pending[~is_found]
    return nearest_index, nearest_distance  # pyright: ignore[reportReturnType]


def _is_within_any(
    coord: NDArray2[N, XYZ, np.floating],
    centers: NDArray2[M, XYZ, np.floating],
    radii: NDArray1[M, np.floating],
) -> NDArray1[N, np.bool_]:
    """
    Check for each point, whether it lies within any of the given spheres.

    Parameters
    ----------
    coord : ndarray, dtype=float
        The points to check.
    centers : ndarray, dtype=float
        The center of each sphere.
    radii : ndarray, dtype=float
        The radius of each sphere.

    Returns
    -------
    is_within : ndarray, dtype=bool
        True for each point that lies within at least one sphere.
    """
    is_within = np.zeros(len(coord), dtype=bool)
    if len(coord) == 0 or len(centers) == 0 or np.max(radii) <= 0:
        return is_within  # pyright: ignore[reportReturnType]
    max_radius = float(np.max(radii))
    pairs = CellList(centers, max_radius).get_atoms(
        coord, max_radius, result_format=CellList.Result.PAIRS
    )
    point_indices, sphere_indices = pairs.T
    distances = np.linalg.norm(coord[point_indices] - centers[sphere_indices], axis=-1)
    is_within[point_indices[distances < radii[sphere_indices]]] = True
    return is_within  # pyright: ignore[reportReturnType]


def _create_sphere_points(
    radii: NDArray1[N, np.floating],
    point_density: float,
    point_distr: (
        Literal["Fibonacci"] | Callable[[int], NDArray2[int, XYZ, np.floating]]
    ),
) -> dict[float, NDArray2[int, XYZ, np.floating]]:
    """
    Create points on a unit sphere for spheres of different radii, so that each sphere
    is covered with approximately the same point density.

    Parameters
    ----------
    radii : ndarray, dtype=float
        The radii of the spheres to be covered with points.
    point_density : float
        The number of points per Å².
    point_distr : {'Fibonacci'} or function
        The distribution of points on each sphere.

    Returns
    -------
    sphere_points : dict (float -> ndarray, dtype=float, shape=(n,3))
        Maps sphere radii to the points for spheres of approximately this radius.
        Each of the given `radii` is close to one of the mapped radii.
    """
    create_points = _get_point_distribution(point_distr)
    sphere_points = {}
    for radius in np.unique(np.round(radii / _RADIUS_BIN_WIDTH)) * _RADIUS_BIN_WIDTH:
        n_points = round(4 * np.pi * radius**2 * point_density)
        # Avoid that the point distribution needs to handle the edge case of no points
        points = create_points(n_points) if n_points > 0 else np.zeros((0, 3))
        sphere_points[float(radius)] = points.astype(np.float32, copy=False)
    return sphere_points


def _map_index(
    index: NDArray1[K, np.integer], atom_filter: NDArray1[N, np.bool_]
) -> NDArray1[K, np.integer]:
    """
    Map atom indices pointing into a filtered structure to indices pointing into
    the unfiltered structure.

    Parameters
    ----------
    index : ndarray, dtype=int
        The indices pointing into the filtered structure.
        ``-1`` values are kept.
    atom_filter : ndarray, dtype=bool
        The filter that was applied to the structure.

    Returns
    -------
    mapped_index : ndarray, dtype=int
        The indices pointing into the unfiltered structure.
    """
    # Append '-1', so that an index of '-1' maps to itself
    return np.append(np.nonzero(atom_filter)[0], -1)[index]
