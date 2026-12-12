"""
Docking a ligand to a receptor
==============================

This example shows how to use *AutoDock Vina* :footcite:`Trott2010`
from within *Biotite* for docking a ligand molecule to a known receptor
structure.
As an example, we examine the famous streptavidin-biotin interaction.

At first we download a high resolution structure of the complex.
The resolution is important here:
For one thing, the docking procedure requires annotated hydrogen atoms
for the receptor molecule, which seldom is the case for low resolution
X-ray structures.
On the other hand, we would like to have a reliable reference binding
mode of the ligand, to evaluate how well our docking procedure went.

After separation of the receptor and the reference ligand,
a biotin model is loaded from the chemical components dictionary and
docked into the binding cavity of streptavidin.

Finally, the docked model is compared to the reference model, with
respect to their RMSD.

.. footbibliography::
"""

# Code source: Patrick Kunzmann
# License: BSD 3 clause

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
import biotite.application.autodock as autodock
import biotite.database.rcsb as rcsb
import biotite.interface.molviewspec as mvs
import biotite.structure as struc
import biotite.structure.info as info
import biotite.structure.io.pdbx as pdbx

# The radius around the view axis, where receptor atoms count as occluding
OCCLUSION_RADIUS = 2.0

# Get the receptor structure
# and the original 'correct' conformation of the ligand
pdbx_file = pdbx.BinaryCIFFile.read(rcsb.fetch("2RTG", "bcif"))
structure = pdbx.get_structure(
    # Include formal charge for accurate partial charge calculation
    pdbx_file,
    model=1,
    include_bonds=True,
    extra_fields=["charge"],
    # The author chain IDs assign each ligand to the chain of the respective
    # receptor monomer
    use_author_fields=True,
)
# The asymmetric unit describes a streptavidin homodimer
# However, we are only interested in a single monomer
structure = structure[structure.chain_id == "B"]
receptor = structure[struc.filter_amino_acids(structure)]

ref_ligand = structure[structure.res_name == "BTN"]
ref_ligand_center = struc.centroid(ref_ligand)


# Independently, get the ligand without optimized conformation
# from the chemical components dictionary
ligand = info.residue("BTN")

# Search for a binding mode in a 20 Å radius
# of the original ligand position
docking_run = autodock.VinaApp().run(
    ligand,
    receptor,
    ref_ligand_center,
    [20, 20, 20],
    # For reproducibility
    # (Vina interprets seed 0 as a request for a random seed,
    # so use a non-zero one)
    seed=42,
    cpu=1,
    # This is the maximum number:
    # Vina may find less interesting binding modes
    # and thus output less models
    num_modes=100,
    # Effectively no limit
    energy_range=100.0,
)
docking_result = docking_run.result()
docked_coord = docking_result.ligand_coord
energies = docking_result.energies

# Create an AtomArrayStack for all docked binding modes
docked_ligand = struc.from_template(ligand, docked_coord)
# As Vina discards all nonpolar hydrogen atoms, their respective
# coordinates are NaN -> remove these atoms
docked_ligand = docked_ligand[..., ~np.isnan(docked_ligand.coord[0]).any(axis=-1)]


# For comparison of the docked pose with the experimentally determined
# reference conformation, the atom order of both must be exactly the
# same
# Therefore, all atoms that are present in only one of the models,
# e.g. carboxy or nonpolar hydrogen atoms, are removed...
docked_ligand = docked_ligand[
    ..., np.isin(docked_ligand.atom_name, ref_ligand.atom_name)
]
docked_ligand = docked_ligand[..., info.standardize_order(docked_ligand)]
# ...and the atom order is standardized
ref_ligand = ref_ligand[np.isin(ref_ligand.atom_name, docked_ligand.atom_name)]
ref_ligand = ref_ligand[info.standardize_order(ref_ligand)]

# Calculate the RMSD of the docked models to the correct binding mode
# No superimposition prior to RMSD calculation, as we want to see
# conformation differences with respect to the binding pocket
rmsd = struc.rmsd(ref_ligand, docked_ligand)

# Evaluate correlation between RMSD and binding energies
correlation, p_value = spearmanr(energies, rmsd)

figure, ax = plt.subplots(figsize=(8.0, 6.0))
ax.set_title(f"$r_s$ = {correlation:.2f} ($p$ = {p_value * 100:.1f}%)")
ax.scatter(energies, rmsd, marker="+", color="black")
ax.set_xlabel("Energy (kcal/mol)")
ax.set_ylabel("RMSD (Å)")
figure.tight_layout()
plt.show()

########################################################################
# For this specific case *AutoDock Vina* shows only a low Spearman
# correlation between the RMSD of the calculated models to the
# correct binding mode and the associated calculated binding energy.
# A high correlation is desirable to ensure that docking results with
# good binding energies correspond to the correct binding mode for cases
# in which the correct binding conformation is unknown.
# However, at least the calculated model with highest predicted affinity
# is also the conformation with the lowest deviation from the
# experimental result in this instance.
# Hence, *AutoDock Vina* was able to predict an almost correct
# binding mode as its best *guess*.
#
# In a final step, we want to visually compare the experimentally
# determined conformation of biotin in the binding pocket with the
# minimum-energy docked conformation, which is also the conformation
# with the lowest RMSD in this case.
# The docked conformation is shown as a ball-and-stick model, the original
# experimentally determined biotin conformation is shown in transparent
# blue.


# Get the best fitting model,
# i.e. the model with the lowest RMSD to the reference conformation
docked_ligand = docked_ligand[np.argmin(rmsd)]

# Vina only keeps polar hydrogens in the modeled structure
# For consistency, remove all hydrogen atoms in the reference and
# modelled structure
ref_ligand = ref_ligand[struc.filter_heavy(ref_ligand)]
docked_ligand = docked_ligand[struc.filter_heavy(docked_ligand)]


# Visualization with Mol*
# sphinx_gallery_thumbnail_number = 2
# molview_image_size = (1500, 600)
# All molecules are combined into a single structure to show them in the same view
# Distinct chain IDs ensure that the two ligand conformations are separate molecules
ref_ligand.chain_id[:] = "R"
docked_ligand.chain_id[:] = "D"
system = receptor + ref_ligand + docked_ligand
is_ref_ligand = system.chain_id == "R"
is_docked_ligand = system.chain_id == "D"
view = mvs.MolView.from_atoms(system, "2RTG")
snapshot = view.snapshots[0]
# Visualize receptor as surface
snapshot.add_representation(
    mvs.Surface(~is_ref_ligand & ~is_docked_ligand, colors=[mvs.Color("white")])
)
# The reference is a blue 'shadow'
snapshot.add_representation(
    mvs.BallAndStick(is_ref_ligand, colors=[mvs.Color("royalblue")], opacity=0.4)
)
# Visualize docked model
snapshot.add_representation(
    mvs.BallAndStick(
        is_docked_ligand,
        colors=mvs.Color.from_elements(system, is_docked_ligand, {"C": "gray"}),
    )
)
# Adjust camera: Look into the binding pocket from the direction,
# where the fewest receptor atoms occlude the ligand
rng = np.random.default_rng(0)
directions = rng.normal(size=(1000, 3))
directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
# Vectors from each ligand atom to each receptor atom
vectors = receptor.coord[np.newaxis, :, :] - docked_ligand.coord[:, np.newaxis, :]
# Distance of the receptor atoms along and perpendicular to each view axis
axial_dist = vectors @ directions.T
radial_sq_dist = np.sum(vectors**2, axis=-1)[..., np.newaxis] - axial_dist**2
# Only receptor atoms between the camera and the ligand occlude the ligand
occlusion = np.sum(
    (axial_dist < 0) * np.exp(-radial_sq_dist / (2 * OCCLUSION_RADIUS**2)),
    axis=(0, 1),
)
direction = directions[np.argmin(occlusion)]
# The elongated ligand should be oriented horizontally
_, _, principal_axes = np.linalg.svd(
    docked_ligand.coord - struc.centroid(docked_ligand)
)
snapshot.camera = mvs.Focus(
    is_docked_ligand,
    direction=direction,
    up=np.cross(principal_axes[0], direction),
    radius_factor=0.8,
)
