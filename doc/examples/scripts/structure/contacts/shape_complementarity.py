r"""
Shape complementarity of a protein-protein interface
====================================================

The shape complementarity :math:`S_c` :footcite:`Lawrence1993` measures how well
the surfaces of two molecules fit into each other:
It is :math:`1` for two perfectly meshing surfaces and approaches :math:`0` for
surfaces that are unrelated to each other.

:func:`shape_complementarity()` computes :math:`S_c` in a single call.
To illustrate what happens under the hood, this example retraces the steps of the
calculation for the complex of trypsin with its inhibitor BPTI (PDB: `2PTC`),
based on :func:`solvent_excluded_surface()`.
"""

# Code source: Patrick Kunzmann
# License: BSD 3 clause

from tempfile import gettempdir
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import to_rgb
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist
import biotite
import biotite.database.rcsb as rcsb
import biotite.structure as struc
import biotite.structure.info as info
import biotite.structure.io.pdbx as pdbx

# The radius of the probe that defines the surface of each protein
PROBE_RADIUS = 1.7
# The width of the excluded band at the periphery of the interface
BAND_WIDTH = 1.5
# The weight of the distance between the two surfaces
WEIGHT = 0.5
# The number of surface points per Å²:
# The value is higher than necessary to get enough points in the displayed slice
POINT_DENSITY = 30.0

# The thickness of the displayed slice through the interface
SLICE_THICKNESS = 0.1
# The z-coordinate of the slice
SLICE_OFFSET = 0.0
# The length of the arrows depicting normal vectors
ARROW_LENGTH = 1.0

# The colors of surface points for trypsin and BPTI, respectively
COLORS = [biotite.colors["darkorange"], biotite.colors["darkgreen"]]
# The colors of surface points that are removed in the current step...
REMOVED_COLORS = [biotite.colors["orange"], biotite.colors["green"]]
# ...or have been removed in a previous step
INACTIVE_COLOR = "gainsboro"
# The colors of the atoms
ATOM_COLORS = [biotite.colors["brightorange"], biotite.colors["brightgreen"]]


pdbx_file = pdbx.BinaryCIFFile.read(rcsb.fetch("2ptc", "bcif", gettempdir()))
atoms = pdbx.get_structure(pdbx_file, model=1)
atoms = atoms[struc.filter_amino_acids(atoms)]
# Align the complex with the coordinate axes to get a convenient view on the interface:
# The proteins are stacked along the y-axis and the viewer looks along the z-axis
atoms = struc.orient_principal_components(atoms, order=(1, 0, 2)).apply(atoms)
# The first chain is trypsin, the second one is BPTI
proteins = [atoms[atoms.chain_id == chain_id] for chain_id in ("A", "B")]
# As the crystal structure contains no hydrogen atoms, use atom radii that
# implicitly include them
radii = [
    np.array(
        [
            info.vdw_radius_protor(res_name, atom_name)
            for res_name, atom_name in zip(protein.res_name, protein.atom_name)
        ]
    )
    for protein in proteins
]

########################################################################################
# Solvent excluded surfaces
# -------------------------
#
# In the first step, the *solvent excluded surface* of each protein is computed
# separately.
# The surface is represented by evenly distributed points and their normal vectors,
# which point away from the protein.


def point_handle(color):
    """
    Create a legend handle for surface points with the given color.
    """
    return Line2D([], [], linestyle="none", marker="o", markersize=4, color=color)


surface_coord = []
surface_normals = []
for protein, protein_radii in zip(proteins, radii):
    coord, normals, _ = struc.solvent_excluded_surface(
        protein,
        probe_radius=PROBE_RADIUS,
        point_density=POINT_DENSITY,
        vdw_radii=protein_radii,
    )
    surface_coord.append(coord)
    surface_normals.append(normals)

########################################################################################
# The normal vectors are used to shade the surface points according to their
# orientation.

fig = plt.figure(figsize=(8.0, 6.0), constrained_layout=True)
ax = fig.add_subplot(projection="3d")
for coord, normals, color in zip(surface_coord, surface_normals, COLORS):
    # Omit surface points on the far side, as they would shine through
    is_visible = normals[:, 2] > -0.3
    # Surface points facing the viewer are brighter
    brightness = 0.6 + 0.4 * normals[is_visible, 2]
    ax.scatter(
        *coord[is_visible].T,
        s=1,
        color=np.outer(brightness, to_rgb(color)),
        depthshade=False,
    )
# Look along the z-axis with a slight tilt
ax.view_init(elev=70, azim=-90)
# Use the same scale for all axes and enlarge the plot to fill the figure
ax.set_box_aspect(
    [np.ptp(limits) for limits in (ax.get_xlim(), ax.get_ylim(), ax.get_zlim())],
    zoom=1.4,
)
ax.set_axis_off()
ax.legend(
    [point_handle(color) for color in COLORS],
    ["Trypsin", "BPTI"],
    loc="upper left",
    frameon=False,
)
plt.show()

########################################################################################
# As the interface is hidden between the two proteins, the remaining figures show a
# thin slice through the interface instead:
# Only surface points close to a plane perpendicular to the viewing direction are
# displayed.
# The circles in the background are the cross sections of the atoms in this plane.


def is_in_slice(coord):
    """
    Check for each surface point, whether it is located in the slice.
    """
    return np.abs(coord[:, 2] - SLICE_OFFSET) < SLICE_THICKNESS / 2


def plot_atoms(ax):
    """
    Plot the cross sections of the atoms of both proteins in the plane of the slice.
    Return the legend handles for the atoms.
    """
    handles = []
    for protein, atom_radii, color in zip(proteins, radii, ATOM_COLORS):
        # The plane cuts a circle out of each atom sphere it intersects
        circle_radii_sq = atom_radii**2 - (protein.coord[:, 2] - SLICE_OFFSET) ** 2
        is_intersected = circle_radii_sq > 0
        circles = [
            Circle(center, radius)
            for center, radius in zip(
                protein.coord[is_intersected, :2],
                np.sqrt(circle_radii_sq[is_intersected]),
            )
        ]
        ax.add_collection(
            PatchCollection(circles, facecolor=color, edgecolor="none", zorder=0)
        )
        handles.append(
            Line2D([], [], linestyle="none", marker="o", markersize=10, color=color)
        )
    return tuple(handles)


def plot_slice(colors, legend, **kwargs):
    """
    Plot the surface points of both proteins that are located in the slice
    on top of the atoms.
    The color of each surface point is given for each protein.
    The legend maps labels to legend handles.
    """
    fig, ax = plt.subplots(figsize=(8.0, 5.5), constrained_layout=True)
    legend = legend | {"Atoms": plot_atoms(ax)}
    for coord, point_colors in zip(surface_coord, colors):
        slice_mask = is_in_slice(coord)
        points = ax.scatter(
            coord[slice_mask, 0],
            coord[slice_mask, 1],
            s=4,
            c=point_colors[slice_mask],
            **kwargs,
        )
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    # Put the legend directly below the plot
    ax.legend(
        list(legend.values()),
        list(legend.keys()),
        # Allows multiple handles for the same label
        handler_map={tuple: HandlerTuple(ndivide=None)},
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncols=3,
        frameon=False,
    )
    return fig, ax, points


PROTEIN_LEGEND = {
    "Trypsin": point_handle(COLORS[0]),
    "BPTI": point_handle(COLORS[1]),
}
plot_slice(
    [np.full(len(coord), color) for coord, color in zip(surface_coord, COLORS)],
    PROTEIN_LEGEND,
)
plt.show()

########################################################################################
# Buried surface
# --------------
#
# Only the part of each surface that is buried by the other protein is of interest.
# A surface point is considered buried, if a probe touching the surface at
# this point would overlap with the other protein.
# The center of this probe is one probe radius above the surface.
#
# In the figure the surface points that are not buried, and hence are removed in this
# step, are shown in a brighter shade.
# From here on the figures are zoomed into the part of the slice that contains the
# buried surface.


is_buried = []
for i in range(2):
    probe_coord = surface_coord[i] + PROBE_RADIUS * surface_normals[i]
    # Compare the distance of each probe to each atom of the other protein:
    # The index '1 - i' refers to the respective other protein
    is_buried.append(
        np.any(
            cdist(probe_coord, proteins[1 - i].coord) < radii[1 - i] + PROBE_RADIUS,
            axis=1,
        )
    )


def zoom_into_interface(ax):
    """
    Restrict the plot to the part of the slice that contains the buried surface.
    """
    buried_coord = np.concatenate(
        [
            coord[mask & is_in_slice(coord), :2]
            for coord, mask in zip(surface_coord, is_buried)
        ]
    )
    margin = 2 * ARROW_LENGTH
    lower_limit = np.min(buried_coord, axis=0) - margin
    upper_limit = np.max(buried_coord, axis=0) + margin
    ax.set_xlim(lower_limit[0], upper_limit[0])
    ax.set_ylim(lower_limit[1], upper_limit[1])
    # Adapt the height of the figure to the plot, while leaving space for the legend
    width, _ = ax.figure.get_size_inches()
    size = upper_limit - lower_limit
    ax.figure.set_size_inches(width, width * size[1] / size[0] + 1.0)


fig, ax, _ = plot_slice(
    [
        np.where(mask, color, removed_color)
        for mask, color, removed_color in zip(is_buried, COLORS, REMOVED_COLORS)
    ],
    PROTEIN_LEGEND
    | {"Not buried (removed)": tuple(point_handle(c) for c in REMOVED_COLORS)},
)
zoom_into_interface(ax)
plt.show()

########################################################################################
# Interface without periphery
# ---------------------------
#
# The periphery of the buried surface is not representative for the fit of the two
# proteins, as the surfaces diverge there.
# Therefore, buried points close to a point that is not buried are removed as well.
#
# Again, the points removed in this step are shown in a brighter shade, while the
# points removed in the previous step are shown in gray.

is_in_interface = []
for coord, buried_mask in zip(surface_coord, is_buried):
    # The distance of each buried point to the nearest point that is not buried
    distances, _ = KDTree(coord[~buried_mask]).query(coord[buried_mask])
    interface_mask = buried_mask.copy()
    interface_mask[buried_mask] = distances > BAND_WIDTH
    is_in_interface.append(interface_mask)

fig, ax, _ = plot_slice(
    [
        np.select(
            [is_in_interface[i], is_buried[i]],
            [COLORS[i], REMOVED_COLORS[i]],
            INACTIVE_COLOR,
        )
        for i in range(2)
    ],
    PROTEIN_LEGEND
    | {
        "Periphery (removed)": tuple(point_handle(c) for c in REMOVED_COLORS),
        "Not buried": point_handle(INACTIVE_COLOR),
    },
)
zoom_into_interface(ax)
plt.show()

########################################################################################
# Complementarity of each surface point
# -------------------------------------
#
# Now each remaining surface point :math:`x_A` is compared with the nearest point
# :math:`x_B` on the surface of the other protein:
#
# .. math:: S(x_A) = -(n_A \cdot n_B) \cdot e^{-w |x_A - x_B|^2}
#
# The dot product of the two normal vectors :math:`n_A` and :math:`n_B` is
# :math:`-1`, if the surfaces exactly face each other.
# The exponential term penalizes gaps between the surfaces.
#
# The figure shows the ingredients of this formula for the surface points in the slice:
# A dashed line connects a surface point with its nearest point on the other surface.
# The arrows depict the normal vectors of these two points.
# To keep the space between the two surfaces clear, an arrow ends at its surface
# point instead of starting there.
#
# Note that the calculation takes place in three dimensions, while the figure only
# shows a slice:
# The nearest point of most surface points lies slightly above or below the slice.
# Such pairs of points are omitted, hence only some of the surface points have a line
# and an arrow.
# Furthermore, the arrows show the direction of the normal vectors within the plane
# of the slice.

complementarity = []
# The index of the nearest point on the other surface for each surface point
nearest_index = []
for i in range(2):
    coord = surface_coord[i][is_in_interface[i]]
    normals = surface_normals[i][is_in_interface[i]]
    other_coord = surface_coord[1 - i][is_in_interface[1 - i]]
    other_normals = surface_normals[1 - i][is_in_interface[1 - i]]
    distances, nearest = KDTree(other_coord).query(coord)
    # Surface points that are not part of the interface have no complementarity value
    values = np.full(len(surface_coord[i]), np.nan)
    values[is_in_interface[i]] = -np.sum(
        normals * other_normals[nearest], axis=1
    ) * np.exp(-WEIGHT * distances**2)
    complementarity.append(values)
    # Let the indices point to all surface points instead of only those in the interface
    indices = np.full(len(surface_coord[i]), -1)
    indices[is_in_interface[i]] = np.where(is_in_interface[1 - i])[0][nearest]
    nearest_index.append(indices)


fig, ax, _ = plot_slice(
    [
        np.where(mask, color, INACTIVE_COLOR)
        for mask, color in zip(is_in_interface, COLORS)
    ],
    PROTEIN_LEGEND
    | {
        "Not in interface": point_handle(INACTIVE_COLOR),
        "Normal vector": tuple(Line2D([], [], color=c, linewidth=1) for c in COLORS),
        "Nearest point on other surface": Line2D(
            [], [], color="gray", linestyle="dashed", linewidth=0.8
        ),
    },
)
for i in range(2):
    # Find the surface points in the slice, whose nearest point is also in the slice
    points = np.where(is_in_interface[i] & is_in_slice(surface_coord[i]))[0]
    nearest_points = nearest_index[i][points]
    is_pair_in_slice = is_in_slice(surface_coord[1 - i])[nearest_points]
    points = points[is_pair_in_slice]
    nearest_points = nearest_points[is_pair_in_slice]
    # Only the x- and y-coordinates are relevant for the plot
    ax.add_collection(
        LineCollection(
            np.stack(
                [
                    surface_coord[i][points, :2],
                    surface_coord[1 - i][nearest_points, :2],
                ],
                axis=1,
            ),
            colors="gray",
            linestyles="dashed",
            linewidths=0.8,
        )
    )
    for j, indices in ((i, points), (1 - i, nearest_points)):
        coord = surface_coord[j][indices, :2]
        # Project the normal vectors into the plane of the slice
        # and give all of them the same length
        arrows = surface_normals[j][indices, :2]
        arrows *= ARROW_LENGTH / np.linalg.norm(arrows, axis=1, keepdims=True)
        ax.quiver(
            *(coord - arrows).T,
            *arrows.T,
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.0015,
            color=COLORS[j],
        )
zoom_into_interface(ax)
plt.show()

########################################################################################
# Coloring the surface points by :math:`S` reveals, which parts of the interface
# fit well.

fig, ax, points = plot_slice(
    complementarity,
    {"Not in interface": point_handle(INACTIVE_COLOR)},
    cmap=plt.get_cmap("turbo").with_extremes(bad=INACTIVE_COLOR),
    vmin=0,
    vmax=1,
    plotnonfinite=True,
)
zoom_into_interface(ax)
fig.colorbar(points, ax=ax, shrink=0.6, label="$S$")
plt.show()

########################################################################################
# Shape complementarity of the interface
# --------------------------------------
#
# Finally, :math:`S_c` is the average of the medians of :math:`S` for both surfaces.
# The distribution of :math:`S` shows that most surface points have a well fitting
# counterpart on the other surface.

medians = [np.nanmedian(values) for values in complementarity]
sc = np.mean(medians)

ref_sc = struc.shape_complementarity(
    *proteins, PROBE_RADIUS, WEIGHT, BAND_WIDTH, point_density=POINT_DENSITY
)
print(f"Step-by-step calculation: {sc:.2f}")
print(f"shape_complementarity():  {ref_sc:.2f}")

fig, ax = plt.subplots(figsize=(8.0, 4.0), constrained_layout=True)
for values, median, color, label in zip(
    complementarity, medians, COLORS, ("Trypsin → BPTI", "BPTI → Trypsin")
):
    ax.hist(
        values[~np.isnan(values)],
        bins=np.linspace(-1, 1, 41),
        color=color,
        histtype="step",
        linewidth=2,
        label=label,
    )
    ax.axvline(median, color=color, linestyle=":")
# Add a legend entry for the vertical lines
ax.plot([], [], color="gray", linestyle=":", label="Median")
ax.set_xlim(-1, 1)
ax.set_xlabel("$S$")
ax.set_ylabel("Number of surface points")
ax.set_title(f"$S_c$ = {sc:.2f}")
ax.legend(loc="upper left", frameon=False)
plt.show()
# sphinx_gallery_thumbnail_number = 3

########################################################################################
# References
# ----------
#
# .. footbibliography::
#
