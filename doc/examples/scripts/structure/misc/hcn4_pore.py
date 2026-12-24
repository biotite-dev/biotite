"""
Radius profile of an ion channel pore
=====================================

The pore of an ion channel is not a uniform tube, but its radius varies along the pore
axis.
The constrictions determine which ions and molecules are able to pass through the
channel.
This example measures the radius of the pore formed by the pore domain of HCN4, an ion
channel involved in the pacemaker activity of the heart, based on a structure with an
open pore (PDB: `7NP3`) :footcite:`Saponaro2021`.

The pore radius is defined in the same way as in the *HOLE* program
:footcite:`Smart1996`:
The radius at a point in the pore is the radius of the largest sphere centered at this
point that does not overlap with the van der Waals sphere of any atom.
As the structure lacks hydrogen atoms, radii for heavy atoms are used that implicitly
include the bonded hydrogen atoms :footcite:`Tsai1999`.
*HOLE* searches for the optimal position of this sphere in each plane perpendicular to
the pore.
This step is omitted here:
As HCN4 is a symmetric homotetramer, the spheres are simply placed on its symmetry axis.
"""

# Code source: Patrick Kunzmann
# License: BSD 3 clause

# sphinx_gallery_thumbnail_number = 2

from tempfile import gettempdir
import matplotlib.pyplot as plt
import numpy as np
import biotite
import biotite.database.rcsb as rcsb
import biotite.interface.molviewspec as mvs
import biotite.structure as struc
import biotite.structure.info as info
import biotite.structure.io.pdbx as pdbx

# The residues of the pore domain, which comprises the transmembrane helices S5 and S6
PORE_DOMAIN = (412, 523)
# The residues that form the landmarks of the pore
REGIONS = {
    "Selectivity filter": (479, 483),
    "Gate": (519, 519),
}
# The radius of a hydrated potassium ion in Å
ION_RADIUS = 3.0

# The distance between the sampled points on the pore axis in Å
STEP = 0.25
# The pore is considered to end where its radius exceeds this value
MAX_RADIUS = 5.5

PORE_COLOR = biotite.colors["dimgreen"]
REGION_COLOR = biotite.colors["lightorange"]


pdbx_file = pdbx.BinaryCIFFile.read(rcsb.fetch("7NP3", "bcif", gettempdir()))
hcn4 = pdbx.get_structure(pdbx_file, model=1)
pore_domain = hcn4[(hcn4.res_id >= PORE_DOMAIN[0]) & (hcn4.res_id <= PORE_DOMAIN[1])]
region_masks = {
    name: (pore_domain.res_id >= first) & (pore_domain.res_id <= last)
    for name, (first, last) in REGIONS.items()
}
vdw_radii = np.array(
    [
        info.vdw_radius_protor(res_name, atom_name)
        for res_name, atom_name in zip(pore_domain.res_name, pore_domain.atom_name)
    ]
)

# The symmetry axis of the channel, and hence the pore, is parallel to the z-axis,
# with the intracellular side at high z-values
center = struc.centroid(pore_domain)
z = np.arange(pore_domain.coord[:, 2].min(), pore_domain.coord[:, 2].max(), STEP)
axis_points = np.tile(center, (len(z), 1))
axis_points[:, 2] = z
# The largest sphere at each point touches the closest van der Waals sphere
radii = np.min(
    struc.distance(axis_points[:, np.newaxis], pore_domain.coord[np.newaxis])
    - vdw_radii,
    axis=-1,
)
# Remove the points beyond the ends of the pore
is_pore = radii <= MAX_RADIUS
z = z[is_pore]
axis_points = axis_points[is_pore]
radii = radii[is_pore]

# The position on the pore axis relative to the center of the pore domain
position = z - center[2]

fig, ax = plt.subplots(figsize=(8.0, 4.0))
ax.plot(position, radii, color=PORE_COLOR, linewidth=2)
ax.axhline(ION_RADIUS, color="gray", linestyle="--", linewidth=1)
ax.text(position[0] + 0.5, ION_RADIUS - 0.1, "Hydrated K$^+$", color="gray", va="top")
spans = {}
for name, mask in region_masks.items():
    region_position = pore_domain.coord[mask, 2] - center[2]
    spans[name] = (region_position.min(), region_position.max())
    ax.axvspan(*spans[name], color=REGION_COLOR, alpha=0.3, linewidth=0)
# The central cavity is the space between the selectivity filter and the gate
spans["Cavity"] = (spans["Selectivity filter"][1], spans["Gate"][0])
for name, (start, stop) in spans.items():
    ax.text((start + stop) / 2, MAX_RADIUS - 0.3, name, ha="center", va="top")
ax.set_xlim(position[0], position[-1])
ax.set_ylim(0, MAX_RADIUS)
ax.set_xlabel("Position on pore axis from extracellular to intracellular side (Å)")
ax.set_ylabel("Pore radius (Å)")
fig.tight_layout()

plt.show()

########################################################################################
# The two highlighted regions have different functions, which are reflected by their
# radius:
#
# - The *selectivity filter* determines which ions are able to pass.
#   To discriminate between ions, it needs to interact with them directly instead of with
#   the water molecules surrounding them.
#   Hence, the filter is expected to be *narrow*:
#   An ion only fits if it strips off its hydration shell, whose water molecules are
#   replaced by the backbone oxygen atoms lining the filter :footcite:`Saponaro2021`.
# - The *gate* determines whether ions are able to pass at all.
#   It is formed by the intracellular ends of the S6 helices, which move apart to open
#   the channel in response to a change of the membrane potential.
#   Hence, the gate is expected to be *narrow* in the closed state, but *wide* in the open
#   state, so that ions can pass including their hydration shell
#   :footcite:`Saponaro2021`.
#
# The radius profile meets these expectations:
# The selectivity filter is by far the narrowest part of the pore and much narrower than
# a hydrated potassium ion.
# The gate on the other hand is wider than the hydrated ion, which is consistent with the
# open state proposed for this structure :footcite:`Saponaro2021`.

########################################################################################
# Finally, the pore is displayed within the structure.
# Each sphere is the largest one that fits into the pore at the respective point on the
# pore axis, so that all spheres together fill the space that is accessible along the
# axis.
# The residues of the selectivity filter and the gate are highlighted.
# The extracellular side is at the top.

# For clarity, show only two opposing subunits
is_shown = np.isin(pore_domain.chain_id, ["B", "D"])
is_region = is_shown & np.any(list(region_masks.values()), axis=0)

view = mvs.MolView.from_atoms(pore_domain, "7NP3")
snapshot = view.snapshots[0]
snapshot.add_representation(
    mvs.Cartoon(
        is_shown, colors=[mvs.Color("gainsboro"), mvs.Color(REGION_COLOR, is_region)]
    )
)
snapshot.add_representation(
    mvs.BallAndStick(is_region, colors=[mvs.Color(REGION_COLOR)])
)
for point, radius in zip(axis_points, radii):
    snapshot.add_primitive(mvs.Ellipsoid(center=point, radius=radius, color=PORE_COLOR))
# Look from one hidden subunit to the other one, with the extracellular side at the top
direction = struc.centroid(pore_domain[pore_domain.chain_id == "A"]) - center
snapshot.camera = mvs.Focus(direction=direction, up=[0, 0, -1], radius_factor=0.9)

########################################################################################
# References
# ----------
#
# .. footbibliography::
