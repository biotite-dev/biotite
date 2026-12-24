"""
Accuracy of RNA secondary structure prediction
==============================================

The secondary structure of an RNA can be predicted from its sequence by searching for
the set of base pairs with the minimum free energy.
If homologous sequences are available, the prediction can additionally exploit their
covariation:
To preserve a base pair in the course of evolution, the mutation of one base needs to
be compensated by a mutation of its pairing partner.

This example assesses the accuracy of both approaches for the aspartate tRNA from
*Escherichia coli*.
The predictions are computed with *RNAfold* and *RNAalifold* from the *ViennaRNA*
package :footcite:`Lorenz2011`, respectively.
They are compared to the base pairs measured in the crystal structure of the tRNA
(PDB: `6UGG`) :footcite:`Chan2020`.
"""

# Code source: Patrick Kunzmann
# License: BSD 3 clause

from tempfile import gettempdir
import matplotlib.pyplot as plt
import numpy as np
import requests
import biotite
import biotite.application.muscle as muscle
import biotite.application.viennarna as viennarna
import biotite.database.rcsb as rcsb
import biotite.sequence as seq
import biotite.structure as struc
import biotite.structure.graphics as graphics
import biotite.structure.io.pdbx as pdbx

# The database for tRNA sequences
TPSIC_URL = "https://tpsic.igcz.poznan.pl/trna/api-list/"
# Watson-Crick and wobble base pairs
CANONICAL_PAIRS = ["AU", "UA", "CG", "GC", "GU", "UG"]

# The font sizes in the plots of the reference and the predictions, respectively
REF_FONT_SIZE = 8
PRED_FONT_SIZE = 6
# The colors of bases with correctly and incorrectly predicted pairing, respectively
CORRECT_COLOR = biotite.colors["dimgreen"]
WRONG_COLOR = biotite.colors["dimorange"]


pdbx_file = pdbx.BinaryCIFFile.read(rcsb.fetch("6UGG", "bcif", gettempdir()))
trna = pdbx.get_structure(pdbx_file, model=1)
# The crystal contains two copies of the tRNA: Use only the first one
trna = trna[(trna.chain_id == "A") & struc.filter_nucleotides(trna)]
sequence = struc.to_sequence(trna)[0][0]
# 'NucleotideSequence' objects use DNA symbols
bases = str(sequence).replace("T", "U")

########################################################################################
# The 3D structure comprises not only the base pairs of the secondary structure,
# but also tertiary interactions, such as base triples and non-canonical base pairs.
# As secondary structure prediction covers neither of them, they are removed from the
# reference.

# Allow a base to be part of multiple base pairs, to find the canonical base pairs
# of bases that are also involved in a base triple
base_pairs = struc.base_pairs(trna, unique=False)
# In canonical base pairs the glycosidic bonds have a cis orientation
is_cis = struc.base_pairs_glycosidic_bond(trna, base_pairs) == struc.GlycosidicBond.CIS
# Convert atom indices into sequence positions
base_pairs = struc.get_residue_positions(trna, base_pairs)
is_canonical = np.array([bases[i] + bases[j] in CANONICAL_PAIRS for i, j in base_pairs])
base_pairs = base_pairs[is_cis & is_canonical]
# The dynamic programming algorithms of both prediction methods only support nested base
# pairs: Remove pseudoknots for a fair comparison
# If there are multiple optimal solutions, use the first one
ref_base_pairs = base_pairs[
    struc.pseudoknots(base_pairs, max_pseudoknot_order=0)[0] == 0
]

########################################################################################
# The homologous sequences for the covariation analysis are the aspartate tRNAs of other
# organisms from the *T-psi-C* database :footcite:`Sajek2020`.
# These sequences are aligned with *MUSCLE* :footcite:`Edgar2004`.

response = requests.get(TPSIC_URL, params={"format": "json", "coding_aa": "Asp"})
response.raise_for_status()
homologs = [
    seq.NucleotideSequence(entry["flat_sequence"].replace("U", "T"))
    for entry in response.json()
]
# The tRNA from the crystal structure is also part of the database
ref_index = homologs.index(sequence)

fold_base_pairs = viennarna.FoldApp().run(sequence).result().base_pairs()
alignment = muscle.Muscle3App().run(homologs).result().alignment
alifold_base_pairs = (
    viennarna.AlifoldApp().run(alignment).result().base_pairs_of(ref_index)
)

########################################################################################
# The accuracy is measured by the *sensitivity*, i.e. the fraction of reference base
# pairs that are predicted, and the *positive predictive value* (PPV), i.e. the fraction
# of predicted base pairs that are part of the reference.
# In the plots, a base is considered correctly predicted if it has the same pairing
# partner as in the reference or if it is unpaired in both cases.


def pairing_partners(base_pairs):
    """
    Get the position of the pairing partner for each base.
    The position is -1 for unpaired bases.
    """
    partners = np.full(len(bases), -1, dtype=int)
    partners[base_pairs[:, 0]] = base_pairs[:, 1]
    partners[base_pairs[:, 1]] = base_pairs[:, 0]
    return partners


def plot_secondary_structure(ax, base_pairs, colors, font_size):
    """
    Plot the secondary structure with the given color for each base.
    """
    graphics.plot_nucleotide_secondary_structure(
        ax,
        bases,
        base_pairs,
        len(bases),
        bond_color="gray",
        backbone_color="lightgray",
        base_text=[
            {"size": font_size, "weight": "bold", "color": color} for color in colors
        ],
        annotation_positions=np.arange(9, len(bases), 10),
        annotation_text={"size": font_size},
        annotation_offset=10,
        border=0.05,
    )
    # Align the plots at the top, although they have different heights
    ax.set_anchor("N")


# The reference gets a large plot on the left,
# while the plots of the predictions are stacked on the right
fig, axes = plt.subplot_mosaic(
    [["Crystal structure", "RNAfold"], ["Crystal structure", "RNAalifold"]],
    figsize=(8.0, 6.0),
    width_ratios=(4, 3),
)
plot_secondary_structure(
    axes["Crystal structure"], ref_base_pairs, ["black"] * len(bases), REF_FONT_SIZE
)
ref_partners = pairing_partners(ref_base_pairs)
for name, pred_base_pairs in (
    ("RNAfold", fold_base_pairs),
    ("RNAalifold", alifold_base_pairs),
):
    is_correct = pairing_partners(pred_base_pairs) == ref_partners
    # Count each correctly predicted base pair only once
    n_correct = np.count_nonzero(is_correct & (ref_partners != -1)) // 2
    print(
        f"{name}: "
        f"sensitivity = {n_correct / len(ref_base_pairs):.2f}, "
        f"PPV = {n_correct / len(pred_base_pairs):.2f}"
    )
    plot_secondary_structure(
        axes[name],
        pred_base_pairs,
        np.where(is_correct, CORRECT_COLOR, WRONG_COLOR),
        PRED_FONT_SIZE,
    )
for name, ax in axes.items():
    ax.set_title(name)
fig.tight_layout()

plt.show()

########################################################################################
# From the sequence alone, *RNAfold* predicts the anticodon arm incorrectly:
# Its base pairs are shifted and the anticodon loop is almost entirely consumed by an
# elongated helix.
# With the additional information from the homologous sequences, *RNAalifold* recovers
# the typical cloverleaf structure of a tRNA, as found in the crystal structure.
#
# References
# ----------
#
# .. footbibliography::
