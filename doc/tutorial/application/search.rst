.. include:: /tutorial/preamble.rst

Alignment search
================

.. currentmodule:: biotite.application.mmseqs

A common task in bioinformatics is finding the sequences in a large sequence
set, the *target* sequences, that are similar to a given *query* sequence.
In principle this could be solved by aligning the query to each target
sequence with the methods from :mod:`biotite.sequence.align`.
However, computing an optimal alignment for each pair of sequences is too slow
for the millions of sequences in contemporary sequence databases.
*Alignment search* programs overcome this limitation with heuristics:
They index the target sequences beforehand and use this index to quickly
select the few targets that share short matching subsequences with the query.
Only these candidates are actually aligned and reported as *hits*, including
a score and a measure for their statistical significance, the *E-value*.

:mod:`biotite.application` provides interfaces to multiple of such programs,
which differ in their capabilities:
*MMseqs2* searches and clusters protein and nucleotide sequences and is able
to detect remote homologs via sequence profiles, *Foldseek* applies the same
methods to protein structures and *DIAMOND* is specialized on protein targets,
searched with protein or translated nucleotide queries.

Sequence search with MMseqs2
----------------------------
*MMseqs2* is a software suite for fast searching and clustering of large
sequence sets.
Its interface is the :class:`MMseqsApp` class from the
:mod:`biotite.application.mmseqs` subpackage.
In contrast to the MSA programs from the previous chapter, *MMseqs2* is not a
single command, but a collection of subcommands that read and write
*databases*.
Accordingly, :class:`MMseqsApp` has one method per supported subcommand and
each of them returns a :class:`Future` that resolves to a :class:`Database`
object.

Creating databases
^^^^^^^^^^^^^^^^^^
We start with some homologous sequences to search in: a few globins from
different species, plus insulin, which is unrelated to the globins.
Furthermore, we need a query sequence, in our case the human hemoglobin
subunit delta.
Both are fetched from *NCBI Entrez* as FASTA files.

.. jupyter-execute::

    from tempfile import NamedTemporaryFile, gettempdir
    import biotite.database.entrez as entrez

    globin_uids = [
        "P69905", "P01942", "P01966",  # hemoglobin subunit alpha
        "P68871", "P02088", "P02070",  # hemoglobin subunit beta
        "P02144", "P02185",            # myoglobin
        "P01308",                      # insulin
    ]
    temp_file = NamedTemporaryFile(suffix=".fasta", delete=False)
    target_path = entrez.fetch_single_file(
        globin_uids, temp_file.name, "protein", "fasta"
    )
    query_path = entrez.fetch("P02042", gettempdir(), "fa", "protein", "fasta")

*MMseqs2* does not work on FASTA files directly, but on its own database
format.
Hence, the first step is to convert the files into a
:class:`SequenceDatabase` via :meth:`MMseqsApp.create_db()`.

.. jupyter-execute::

    import biotite.application.mmseqs as mmseqs

    app = mmseqs.MMseqsApp()
    target_db = app.create_db(target_path).result()
    query_db = app.create_db(query_path).result()
    print(type(target_db).__name__)

A :class:`Database` is a directory containing the files *MMseqs2* wrote.
By default, this directory is temporary and is deleted when the object is
discarded.
If you want to keep a database, for example to search it again in a later
session, use :meth:`Database.copy()` or :meth:`Database.move()` to put it
into a persistent directory.

Searching a database
^^^^^^^^^^^^^^^^^^^^
Now we search the target database for sequences homologous to the query with
:meth:`MMseqsApp.search()`.
By default, *MMseqs2* only computes the score of each hit.
The ``a`` option enables *backtracing*, i.e. the alignment path is stored as
well, which we will need later on to get the actual alignments.
Like in the previous chapter, the command line options are passed as keyword
arguments.

.. jupyter-execute::

    alignment_db = app.search(query_db, target_db, a=True).result()
    print(type(alignment_db).__name__)

The hits are again stored in a database, an :class:`AlignmentDatabase`.
To make them human-readable, *MMseqs2* provides the subcommand to convert them
into a *BLAST*-like table, available via
:meth:`MMseqsApp.convert_alignments()`.
If no output path is given, the table is written into a temporary file.

.. jupyter-execute::

    table_file = app.convert_alignments(
        alignment_db,
        format_mode=mmseqs.AlignmentFormatMode.BLAST_TABLE_WITH_HEADERS,
    ).result()
    with open(table_file.name) as file:
        print(file.read())
    table_file.close()

Only the hemoglobin subunits are found: The sequence identity of the query to
the beta chains is high, to the alpha chains still moderate, but the
myoglobins are too dissimilar for a sequence search with default parameters.
Also note that the identifiers are the accessions *MMseqs2* parsed from the
FASTA headers.

Working with Biotite objects
^^^^^^^^^^^^^^^^^^^^^^^^^^^^
So far we have used the subcommands as they are: with files as input and
output.
However, usually you have :class:`Sequence` objects at hand and want to get
:class:`Alignment` objects back.
The :mod:`biotite.application.mmseqs` subpackage provides utility
functions for this purpose.
To begin with, :func:`create_database_from_sequences()` creates a
:class:`SequenceDatabase` from a dictionary of sequences.
This way we also get to choose the identifiers ourselves.

.. jupyter-execute::

    import biotite.sequence.io.fasta as fasta

    fasta_file = fasta.FastaFile.read(target_path)
    target_sequences = {
        # Use the UniProt entry name from the header as identifier,
        # e.g. 'HBA_HUMAN'
        header.split("|")[2].split()[0]: sequence
        for header, sequence in fasta.get_sequences(fasta_file).items()
    }
    query_sequence = fasta.get_sequence(fasta.FastaFile.read(query_path))

    target_db = mmseqs.create_database_from_sequences(app, target_sequences)
    query_db = mmseqs.create_database_from_sequences(
        app, {"HBD_HUMAN": query_sequence}
    )
    alignment_db = app.search(query_db, target_db, a=True).result()

Instead of parsing the *BLAST*-like table, :func:`get_alignment_table()`
extracts the columns of interest.

.. jupyter-execute::

    table = mmseqs.get_alignment_table(
        app, alignment_db, ["query", "target", "pident", "evalue"]
    )
    for target, identity, e_value in zip(
        table["target"], table["pident"], table["evalue"]
    ):
        print(f"{target:12}{identity:>8}{e_value:>12}")

Finally, :func:`get_alignments()` reconstructs an :class:`Alignment` for each
hit, which is the reason we enabled backtracing above.
The alignments are ordered by increasing E-value, so the first one is the
best hit.

.. jupyter-execute::

    alignments = mmseqs.get_alignments(app, alignment_db)
    print(list(alignments.keys()))
    print()
    best_alignment = alignments["HBD_HUMAN", "HBB_HUMAN"]
    print(best_alignment)

Clustering
^^^^^^^^^^
Besides searching, the other main purpose of *MMseqs2* is clustering
sequences by their similarity, in order to reduce redundancy in a sequence
set.
This is done by :meth:`MMseqsApp.cluster()`, that returns a
:class:`ClusterDatabase`, and :func:`get_clusters()`, that maps the
representative sequence of each cluster to its members.
Here we cluster the globins at a minimum sequence identity of 50 %.

.. jupyter-execute::

    cluster_db = app.cluster(target_db, min_seq_id=0.5).result()
    clusters = mmseqs.get_clusters(app, cluster_db)
    for representative, members in clusters.items():
        print(f"{representative}: {members}")

As expected, the alpha chains, the beta chains and the myoglobins form
separate clusters, while insulin is on its own.

Increasing the sensitivity with profiles
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Remember that the myoglobins were not found by the sequence search.
A common solution for detecting such distant homologs is a *profile search*:
The hits from the first search are summarized into a sequence profile via
:meth:`MMseqsApp.result_to_profile()`, that captures the conservation of each
position of the query.
The resulting :class:`ProfileDatabase` can be used as query for another search
in place of the sequence database.
Combined with a high sensitivity, requested via the ``s`` option, the
myoglobins are found this time.

.. jupyter-execute::

    profile_db = app.result_to_profile(alignment_db).result()
    profile_alignment_db = app.search(
        profile_db, target_db, a=True, s=7.5
    ).result()
    table = mmseqs.get_alignment_table(
        app, profile_alignment_db, ["target", "pident", "evalue"]
    )
    for target, identity, e_value in zip(
        table["target"], table["pident"], table["evalue"]
    ):
        print(f"{target:12}{identity:>8}{e_value:>12}")

If you are interested in the profile itself, :func:`get_matrix_from_profile()`
converts it into a position-specific :class:`SubstitutionMatrix`.

Structure search with Foldseek
------------------------------
*Foldseek* applies the same concepts to protein structures:
It converts structures into sequences of structural states, the *3Di*
sequences, and then uses the machinery of *MMseqs2* to search and cluster
them.
As the structure of a protein is more conserved than its sequence, this allows
finding homologs, whose sequences already diverged too far.
The interface :class:`FoldseekApp` provides the same methods and databases as
:class:`MMseqsApp`, only that :func:`create_database_from_structures()`
creates the database from :class:`.AtomArray` objects instead of sequences.

To demonstrate this, we search the structure of myoglobin in a database
comprising the structures of hemoglobin and lysozyme, the latter being
unrelated to the globins.
Remember that the sequence search above was not able to find the relationship
between hemoglobin and myoglobin without the help of a profile.

.. jupyter-execute::

    import biotite.database.rcsb as rcsb
    import biotite.structure as struc
    import biotite.structure.io.pdbx as pdbx

    def fetch_protein(pdb_id):
        pdbx_file = pdbx.BinaryCIFFile.read(
            rcsb.fetch(pdb_id, "bcif", gettempdir())
        )
        atoms = pdbx.get_structure(pdbx_file, model=1)
        return atoms[struc.filter_amino_acids(atoms)]

    foldseek_app = mmseqs.FoldseekApp()
    target_db = mmseqs.create_database_from_structures(
        foldseek_app,
        {
            "hemoglobin": fetch_protein("1a3n"),
            "lysozyme": fetch_protein("1aki"),
        },
    )
    query_db = mmseqs.create_database_from_structures(
        foldseek_app, {"myoglobin": fetch_protein("1mbn")}
    )

Each chain of a structure becomes a separate database entry, identified by the
given name and the chain ID.
The remaining steps are the same as for *MMseqs2*.
Note that the sequence identity (``fident``) of the hits is low, while the
*TM-score* (``alntmscore``) indicates a high structural similarity.

.. jupyter-execute::

    alignment_db = foldseek_app.search(query_db, target_db, a=True).result()
    table = mmseqs.get_alignment_table(
        foldseek_app,
        alignment_db,
        ["query", "target", "fident", "alntmscore", "evalue"],
    )
    for target, identity, tm_score, e_value in zip(
        table["target"], table["fident"], table["alntmscore"], table["evalue"]
    ):
        print(f"{target:14}{identity:>8}{float(tm_score):>8.2f}{e_value:>12}")

All four hemoglobin chains are found, lysozyme is not.
:func:`get_alignments()` works for *Foldseek* as well:
By default, it returns the alignments of the amino acid sequences, while
``sequence_type=I3DSequence`` gives the underlying alignments of the *3Di*
sequences.

.. jupyter-execute::

    alignments = mmseqs.get_alignments(foldseek_app, alignment_db)
    print(alignments["myoglobin_A", "hemoglobin_A"])

Protein search with DIAMOND
---------------------------

.. currentmodule:: biotite.application.diamond

*DIAMOND* is an alternative to *MMseqs2*, that focuses on a single task:
searching a database of protein sequences as fast as possible.
In contrast to *MMseqs2* it does not support nucleotide targets or profiles.
Its interface in :mod:`biotite.application.diamond` follows the same
principles as the one above:
:class:`DiamondApp` has one method for each subcommand and utility functions
handle the conversion from and into *Biotite* objects.

We reuse the globin sequences from the beginning of this chapter.
A :class:`SequenceDatabase` is created with
:func:`create_database_from_sequences()` or, if the sequences are already
stored in a FASTA file, with :meth:`DiamondApp.make_db()`.
Again the database is temporary, unless :meth:`Database.copy()` or
:meth:`Database.move()` is called.

.. jupyter-execute::

    import biotite.application.diamond as diamond

    diamond_app = diamond.DiamondApp()
    target_db = diamond.create_database_from_sequences(
        diamond_app, target_sequences
    )
    print(diamond_app.db_info(target_db).result())

One difference to *MMseqs2* is that only the target sequences are stored in a
database, while the query sequences are given as FASTA file to
:meth:`DiamondApp.blastp()`.
:func:`search_sequences()` wraps this method to accept a dictionary of
sequences instead.
The hits are stored in an :class:`AlignmentArchive`, from which
:func:`get_alignment_table()` and :func:`get_alignments()` extract the
information of interest.
The names of the available columns differ from *MMseqs2*, they are listed in
the *DIAMOND* documentation of the ``--outfmt`` option.

.. jupyter-execute::

    def print_hits(archive):
        table = diamond.get_alignment_table(
            diamond_app, archive, ["sseqid", "pident", "evalue"]
        )
        for target, identity, e_value in zip(
            table["sseqid"], table["pident"], table["evalue"]
        ):
            print(f"{target:12}{identity:>8}{e_value:>12}")

    archive = diamond.search_sequences(
        diamond_app, {"HBD_HUMAN": query_sequence}, target_db
    )
    print_hits(archive)

By default, *DIAMOND* is tuned for speed and therefore only finds close
homologs, in this case the beta chains.
The trade-off between speed and sensitivity is controlled by the
``sensitivity`` parameter, that takes one of the modes in
:class:`Sensitivity`.
With a more sensitive mode the alpha chains are found as well.

.. jupyter-execute::

    archive = diamond.search_sequences(
        diamond_app,
        {"HBD_HUMAN": query_sequence},
        target_db,
        sensitivity=diamond.Sensitivity.SENSITIVE,
    )
    print_hits(archive)

.. jupyter-execute::

    alignments = diamond.get_alignments(diamond_app, archive)
    print(alignments["HBD_HUMAN", "HBA_HUMAN"])

Translated search
^^^^^^^^^^^^^^^^^
A common application of *DIAMOND* is the annotation of nucleotide sequences,
for example sequencing reads or assembled genes, whose protein products are
not known yet.
For this purpose :meth:`DiamondApp.blastx()` translates each nucleotide query
in all six reading frames and searches the translations in the protein
database.
:func:`search_sequences()` chooses this method automatically, if
:class:`.NucleotideSequence` objects are given.
As example we use the mRNA of the hemoglobin subunit delta, which contains
untranslated regions in front of and behind the coding sequence.

.. jupyter-execute::

    mrna_path = entrez.fetch(
        "NM_000519", gettempdir(), "fa", "nuccore", "fasta"
    )
    mrna_sequence = fasta.get_sequence(fasta.FastaFile.read(mrna_path))

    archive = diamond.search_sequences(
        diamond_app, {"HBD_mRNA": mrna_sequence}, target_db
    )
    table = diamond.get_alignment_table(
        diamond_app, archive, ["sseqid", "qframe", "qstart", "qend", "pident"]
    )
    for target, frame, start, end, identity in zip(*table.values()):
        print(f"{target:12} frame {frame}: {start:>3}-{end:>3}{identity:>8}")

The table reveals the reading frame and the position of the hit in the
nucleotide sequence.
The alignments from :func:`get_alignments()` contain the translated reading
frame of the query instead of the nucleotide sequence itself.

.. jupyter-execute::

    alignments = diamond.get_alignments(diamond_app, archive)
    print(alignments["HBD_mRNA", "HBB_HUMAN"])

Clustering sequences
^^^^^^^^^^^^^^^^^^^^
Like *MMseqs2*, *DIAMOND* is also able to cluster the sequences of a database,
via :meth:`DiamondApp.cluster()`.
Its result is directly written into a file, which is read by
:func:`get_clusters()`.

.. jupyter-execute::

    cluster_file = diamond_app.cluster(target_db, approx_id=50).result()
    clusters = diamond.get_clusters(cluster_file)
    for representative, members in clusters.items():
        print(f"{representative}: {members}")
