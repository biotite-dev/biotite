r"""
Shape complementarity of a protein-protein interface
====================================================

The shape complementarity :math:`S_c` :footcite:`Lawrence1993` measures how well
the surfaces of two molecules fit into each other:
It is :math:`1` for two perfectly meshing surfaces and approaches :math:`0` for
surfaces that are unrelated to each other.

:func:`shape_complementarity()` computes :math:`S_c` in a single call.
To illustrate what happens under the hood, this example retraces the steps of the
calculation for the complex of trypsin with its inhibitor BPTI (PDB: 2PTC),
based on :func:`solvent_excluded_surface()`.
The intermediate results are shown for a thin slice through the interface.

.. footbibliography::
"""

# Code source: Patrick Kunzmann
# License: BSD 3 clause

from tempfile import gettempdir
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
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
# The thickness of the displayed slice through the interface
SLICE_THICKNESS = 0.5
# The width and height of the displayed part of the slice
VIEW_SIZE = (34.0, 24.0)

COLORS = [biotite.colors["dimorange"], biotite.colors["dimgreen"]]
INACTIVE_COLOR = "gainsboro"


def is_within_any(coord, centers, radii):
    """
    Check for each coordinate, whether it lies within any of the spheres given by
    their centers and radii.
    """
    cell_list = struc.CellList(centers, np.max(radii))
    # Indices of the spheres in the vicinity of each coordinate, padded with -1
    candidates = cell_list.get_atoms(coord, np.max(radii))
    distances = struc.distance(coord[:, np.newaxis], centers[candidates])
    return np.any((distances < radii[candidates]) & (candidates != -1), axis=1)


def find_nearest(coord, other_coord):
    """
    Find the nearest of the other coordinates for each coordinate.
    Return its index and distance.
    """
    distances = struc.distance(coord[:, np.newaxis], other_coord[np.newaxis])
    indices = np.argmin(distances, axis=1)
    return indices, distances[np.arange(len(coord)), indices]


pdbx_file = pdbx.BinaryCIFFile.read(rcsb.fetch("2ptc", "bcif", gettempdir()))
atoms = pdbx.get_structure(pdbx_file, model=1)
atoms = atoms[struc.filter_amino_acids(atoms)]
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
# In the first step, the *solvent excluded surface* of each protein is computed
# separately.
# The surface is represented by evenly distributed points and their normal vectors,
# which point away from the protein.

surface_coord = []
surface_normals = []
for protein, protein_radii in zip(proteins, radii):
    coord, normals, _ = struc.solvent_excluded_surface(
        protein, probe_radius=PROBE_RADIUS, vdw_radii=protein_radii
    )
    surface_coord.append(coord)
    surface_normals.append(normals)

########################################################################################
# Only the part of each surface that is buried by the other protein is of interest.
# A surface point is considered buried, if a probe touching the surface at
# this point would overlap with the other protein.
# The center of this probe is one probe radius above the surface.
#
# The periphery of the interface is not representative for the fit of the two
# proteins, as the surfaces diverge there.
# Therefore, buried points close to a point that is not buried are removed as well.

is_buried = []
is_in_interface = []
for i, (coord, normals) in enumerate(zip(surface_coord, surface_normals)):
    # The index of the other protein
    j = 1 - i
    buried_mask = is_within_any(
        coord + PROBE_RADIUS * normals, proteins[j].coord, radii[j] + PROBE_RADIUS
    )
    accessible_coord = coord[~buried_mask]
    periphery_mask = is_within_any(
        coord, accessible_coord, np.full(len(accessible_coord), BAND_WIDTH)
    )
    is_buried.append(buried_mask)
    is_in_interface.append(buried_mask & ~periphery_mask)

########################################################################################
# Finally, each remaining surface point :math:`x_A` is compared with the nearest point
# :math:`x_B` on the surface of the other protein:
#
# .. math:: S(x_A) = -(n_A \cdot n_B) \cdot e^{-w |x_A - x_B|^2}
#
# The dot product of the two normal vectors :math:`n_A` and :math:`n_B` is
# :math:`-1`, if the surfaces exactly face each other.
# The exponential term penalizes gaps between the surfaces.
# :math:`S_c` is the average of the medians of :math:`S` for both surfaces.

complementarity = []
for i in range(2):
    j = 1 - i
    coord = surface_coord[i][is_in_interface[i]]
    normals = surface_normals[i][is_in_interface[i]]
    other_coord = surface_coord[j][is_in_interface[j]]
    other_normals = surface_normals[j][is_in_interface[j]]
    nearest, distances = find_nearest(coord, other_coord)
    complementarity.append(
        -np.sum(normals * other_normals[nearest], axis=1)
        * np.exp(-WEIGHT * distances**2)
    )
sc = np.mean([np.median(values) for values in complementarity])

print(f"Step-by-step calculation: {sc:.2f}")
print(
    "shape_complementarity():  "
    f"{struc.shape_complementarity(*proteins, probe_radius=PROBE_RADIUS):.2f}"
)

########################################################################################
# To visualize the steps, the surface points in a thin slice through the center of
# the interface are selected.
# The slice is oriented so that the first protein is at the bottom and the second
# one at the top.

interface_coord = np.concatenate(
    [coord[mask] for coord, mask in zip(surface_coord, is_in_interface)]
)
center = np.mean(interface_coord, axis=0)
# The vertical axis of the plot points from the first to the second protein,
# i.e. in the average direction of the normals of the first surface
y_axis = np.mean(surface_normals[0][is_in_interface[0]], axis=0)
y_axis /= np.linalg.norm(y_axis)
# The horizontal axis is the direction, in which the interface extends the most
_, _, principal_axes = np.linalg.svd(interface_coord - center)
z_axis = np.cross(principal_axes[0], y_axis)
z_axis /= np.linalg.norm(z_axis)
x_axis = np.cross(y_axis, z_axis)

slice_coord = []
is_in_slice = []
for coord in surface_coord:
    coord = coord - center
    slice_coord.append(np.stack([coord @ x_axis, coord @ y_axis], axis=1))
    is_in_slice.append(np.abs(coord @ z_axis) < SLICE_THICKNESS / 2)

colormap = LinearSegmentedColormap.from_list(
    "complementarity", [biotite.colors["brightorange"], biotite.colors["darkgreen"]]
)
fig, axes = plt.subplots(
    2, 2, figsize=(8.0, 6.0), sharex=True, sharey=True, constrained_layout=True
)
titles = [
    "Solvent excluded surfaces",
    "Buried surface",
    "Interface without periphery",
    "Complementarity of each point",
]
for ax, title in zip(axes.flatten(), titles):
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xlim(-VIEW_SIZE[0] / 2, VIEW_SIZE[0] / 2)
    ax.set_ylim(-VIEW_SIZE[1] / 2, VIEW_SIZE[1] / 2)
    ax.set_xticks([])
    ax.set_yticks([])
for i in range(2):
    coord = slice_coord[i]
    # Each panel highlights the points remaining after the respective step
    for ax, mask in zip(
        axes.flatten()[:3],
        (np.ones(len(coord), dtype=bool), is_buried[i], is_in_interface[i]),
    ):
        ax.scatter(*coord[is_in_slice[i] & ~mask].T, s=2, color=INACTIVE_COLOR)
        ax.scatter(*coord[is_in_slice[i] & mask].T, s=2, color=COLORS[i])
    axes[1, 1].scatter(
        *coord[is_in_slice[i] & ~is_in_interface[i]].T, s=2, color=INACTIVE_COLOR
    )
    points = axes[1, 1].scatter(
        *coord[is_in_interface[i]][is_in_slice[i][is_in_interface[i]]].T,
        s=2,
        c=complementarity[i][is_in_slice[i][is_in_interface[i]]],
        cmap=colormap,
        vmin=0,
        vmax=1,
    )
axes[0, 0].text(0.03, 0.04, "Trypsin", color=COLORS[0], transform=axes[0, 0].transAxes)
axes[0, 0].text(
    0.03, 0.96, "BPTI", color=COLORS[1], va="top", transform=axes[0, 0].transAxes
)
fig.colorbar(
    points,
    cax=axes[1, 1].inset_axes([0.05, 0.2, 0.4, 0.04]),
    orientation="horizontal",
    label="$S$",
)
plt.show()

########################################################################################
# The distribution of :math:`S` shows that most surface points have a well fitting
# counterpart on the other surface.

fig, ax = plt.subplots(figsize=(8.0, 4.0), constrained_layout=True)
bins = np.linspace(-1, 1, 41)
for values, color, label in zip(
    complementarity, COLORS, ("Trypsin → BPTI", "BPTI → Trypsin")
):
    ax.hist(values, bins=bins, color=color, histtype="step", linewidth=2, label=label)
    ax.axvline(np.median(values), color=color, linestyle=":")
ax.set_xlim(-1, 1)
ax.set_xlabel("$S$")
ax.set_ylabel("Number of surface points")
ax.set_title(f"$S_c$ = {sc:.2f}")
ax.legend(loc="upper left", frameon=False)
plt.show()
# sphinx_gallery_thumbnail_number = 1
