"""
Phylogenetic tree based on ribosomal RNA genes
==============================================

To reconstruct the phylogeny of distantly related species, a gene is required that all
of them share, that is conserved enough to be aligned and that is long enough to
contain sufficient information.
The genes of the 16S and 23S ribosomal RNA (rRNA) meet these requirements, which makes
them popular phylogenetic markers :footcite:`Ludwig1994`.
This example creates a phylogenetic tree for a selection of bacterial species from
their 23S rRNA genes.
The sequences are taken from the same study.

At first, the sequences are downloaded from the *NCBI Entrez* database and combined
into a multiple sequence alignment.
Then, the tree is computed from the pairwise sequence distances in this alignment
via the *neighbor-joining* method :footcite:`Saitou1987` and is plotted as a
dendrogram.
"""

# Code source: Patrick Kunzmann
# License: BSD 3 clause

import matplotlib.pyplot as plt
import numpy as np
import biotite.database.entrez as entrez
import biotite.sequence as seq
import biotite.sequence.align as align
import biotite.sequence.graphics as graphics
import biotite.sequence.io.genbank as gb
import biotite.sequence.phylo as phylo

# The scoring scheme for the alignment
MATRIX = align.SubstitutionMatrix(
    seq.NucleotideSequence.alphabet_ambiguous,
    seq.NucleotideSequence.alphabet_ambiguous,
    "RIBOSUM85-60",
)
GAP_PENALTY = (-100, -10)

# The number of alignment columns that are displayed
EXCERPT_LENGTH = 120

# The accessions of the 23S rRNA genes
ACCESSIONS = [
    "M67498", "X12612", "X07408", "X14249", "X00512", "V00331", "L03788",
    "Y00432", "X06765", "X67293", "X67300", "X16368", "X70370", "X70371",
    "X68323", "X68368", "X06485", "Z17212", "X06484", "X68424", "X68433",
    "X64645", "X01387", "X68429", "X68427", "X68435", "X68426", "X68419",
    "X68425", "X68420", "X65602", "X68423", "X68428", "X68421", "X68422",
]  # fmt: skip


# Download all entries into a single GenBank file
multi_file = gb.MultiFile.read(
    entrez.fetch_single_file(ACCESSIONS, None, "nuccore", ret_type="gb")
)
sequences = []
species = []
for gb_file in multi_file:
    sequences.append(gb.get_sequence(gb_file))
    # Use only the genus and the species, but omit the strain
    species.append(" ".join(gb.get_source(gb_file).split()[:2]))

########################################################################################
# The alignment uses the *RIBOSUM* substitution matrix, which was derived from
# alignments of ribosomal RNA :footcite:`Klein2003`.
# Extending a gap is penalized much less than opening it, as the rRNA of some species
# contains long insertions.
# Some of the database entries comprise not only the rRNA gene itself, but also
# its flanking regions.
# To prevent these overhangs from being forced into the alignment, gaps at the ends
# of the sequences are not penalized.

alignment, order, _, _ = align.align_multiple(
    sequences, MATRIX, GAP_PENALTY, terminal_penalty=False
)
print("Number of alignment columns:", len(alignment))

########################################################################################
# As the alignment spans several thousand columns, only an excerpt from the start of
# the gene is displayed.
# The color scheme was generated from the same substitution matrix with the *Gecos*
# software: Nucleotides that frequently substitute each other have similar colors.

# Skip the columns at the start of the alignment that are not covered by all sequences
excerpt = align.remove_terminal_gaps(alignment)[:EXCERPT_LENGTH]
# Order the sequences according to the guide tree of the alignment,
# to place similar sequences next to each other
excerpt = excerpt[:, order]

fig, ax = plt.subplots(figsize=(8.0, 8.5))
graphics.plot_alignment_type_based(
    ax,
    excerpt,
    symbols_per_line=EXCERPT_LENGTH // 2,
    labels=[species[i] for i in order],
    label_size=7,
    symbol_size=6,
    color_scheme="flower",
    spacing=1.5,
)
# 'NucleotideSequence' objects always use DNA symbols: Display them as RNA symbols
for text in ax.texts:
    text.set_text(text.get_text().replace("T", "U"))
for label in ax.get_yticklabels():
    label.set_fontstyle("italic")
fig.tight_layout()

########################################################################################
# To obtain the distance between two sequences, at first the fraction of differing
# nucleotides is determined.
# However, this fraction underestimates the evolutionary distance, since multiple
# substitutions may have happened at the same position.
# The *Jukes-Cantor* model :footcite:`Jukes1969` corrects for this effect, assuming that
# all types of substitutions are equally likely.
# As the model does not include insertions or deletions, only positions where both
# sequences have a nucleotide are considered.
#
# Note that *neighbor-joining* creates an unrooted tree.
# Hence, the position of the root in the dendrogram is arbitrary and does not represent
# the last common ancestor of the species.
# Furthermore, the deep branches are uncertain: The order in which the major bacterial
# groups split from each other relies on short branches, a single gene and a simple
# substitution model.

codes = align.get_codes(alignment)
is_nucleotide = codes != -1
both_nucleotides = is_nucleotide[:, np.newaxis] & is_nucleotide[np.newaxis, :]
is_different = codes[:, np.newaxis] != codes[np.newaxis, :]
difference = np.count_nonzero(
    is_different & both_nucleotides, axis=-1
) / np.count_nonzero(both_nucleotides, axis=-1)
# Jukes-Cantor correction
distances = -3 / 4 * np.log(1 - 4 / 3 * difference)
tree = phylo.neighbor_joining(distances)

fig, ax = plt.subplots(figsize=(8.0, 8.0))
graphics.plot_dendrogram(ax, tree, labels=species)
for label in ax.get_yticklabels():
    label.set_fontstyle("italic")
ax.set_xlabel("Substitutions per position")
fig.tight_layout()

plt.show()
# sphinx_gallery_thumbnail_number = 2

########################################################################################
# References
# ----------
#
# .. footbibliography::
