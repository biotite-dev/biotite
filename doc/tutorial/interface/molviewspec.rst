.. include:: /tutorial/preamble.rst

Interface to MolViewSpec
========================

.. currentmodule:: biotite.interface.molviewspec

`MolViewSpec <https://molstar.org/mol-view-spec/>`_ is a file format that describes a
molecular scene:
Which parts of a structure are displayed in which representation and color, where the
camera is located, which labels are shown, and so on.
As the format is independent of a specific program, such a scene can be displayed by
any molecular viewer that supports the format, most prominently
`Mol* <https://molstar.org/>`_.
The :mod:`biotite.interface.molviewspec` subpackage creates such scenes directly from
an :class:`.AtomArray`.

.. note::

    In contrast to the other interfaces, :mod:`biotite.interface.molviewspec` does
    not require any additional package to be installed:
    A *MolViewSpec* scene is merely a JSON document.

.. warning::

    :mod:`biotite.interface.molviewspec` is still experimental,
    so future versions may change the API.

Creating a view
---------------
The central class of the subpackage is the :class:`MolView`, which represents a
complete visualization.
It contains one or multiple :class:`Snapshot` objects, each one describing a scene
that shows a structure.
For now we stick to a single snapshot:
:meth:`MolView.from_atoms()` creates a view with one snapshot for the given
:class:`.AtomArray`.
As the structure does not show up by itself, we need to add at least one
:class:`Representation` to the snapshot, such as a :class:`Cartoon`.

.. jupyter-execute::

    import json
    import numpy as np
    import biotite
    import biotite.database.rcsb as rcsb
    import biotite.interface.molviewspec as mvs
    import biotite.structure as struc
    import biotite.structure.io.pdbx as pdbx

    # Fetch and load cytochrome C structure and remove water and hydrogen atoms
    pdbx_file = pdbx.BinaryCIFFile.read(rcsb.fetch("1C75", "bcif"))
    structure = pdbx.get_structure(pdbx_file, model=1, include_bonds=True)
    cyt_c = structure[(structure.res_name != "HOH") & (structure.element != "H")]

    view = mvs.MolView.from_atoms(cyt_c, "1C75")
    snapshot = view.snapshots[0]
    snapshot.add_representation(mvs.Cartoon())

:meth:`MolView.serialize()` converts the view into a *MolViewSpec* state.
This is a plain dictionary, that can be written as JSON.

.. jupyter-execute::

    mvsj = json.dumps(view.serialize(), indent=2)
    # The structure itself is embedded into the state: Abbreviate it for display
    for line in mvsj.splitlines():
        print(line[:80])

Written into a file with the ``.mvsj`` suffix, the state can be opened by any
program supporting *MolViewSpec*, for example with the
`Mol* viewer <https://molstar.org/viewer/>`_.

.. jupyter-execute::

    from tempfile import NamedTemporaryFile

    temp = NamedTemporaryFile("w", suffix=".mvsj")
    temp.write(mvsj)
    temp.flush()

.. jupyter-execute::
    :hide-code:

    temp.close()

For demonstration purposes *Mol** is integrated into this documentation:
Here a :class:`MolView` is directly displayed as interactive canvas.
You can rotate, move and zoom the scene with the mouse.
Hovering over an atom shows which atom it is, including the name that was given to
the structure.

.. jupyter-execute::

    view

Selecting atoms
---------------
Most classes in :mod:`biotite.interface.molviewspec` take a boolean ``mask`` parameter
that defines which atoms they apply to.
Here the protein is shown as cartoon and the heme group as ball-and-stick model.

.. jupyter-execute::

    is_protein = struc.filter_amino_acids(cyt_c)
    is_heme = cyt_c.res_name == "HEC"

    view = mvs.MolView.from_atoms(cyt_c, "1C75")
    snapshot = view.snapshots[0]
    snapshot.add_representation(mvs.Cartoon(is_protein))
    snapshot.add_representation(mvs.BallAndStick(is_heme))
    view

Coloring
--------
Each representation takes a list of :class:`Color` objects.
The color itself is either given as color name, as hexadecimal code or as RGB tuple.
Like the representation, a :class:`Color` may have a ``mask``, which restricts the color
to a part of the representation.
The colors are applied in the given order, i.e. later colors override earlier ones.

.. jupyter-execute::

    view = mvs.MolView.from_atoms(cyt_c, "1C75")
    snapshot = view.snapshots[0]
    snapshot.add_representation(mvs.Cartoon(is_protein, colors=[mvs.Color("lightgray")]))
    snapshot.add_representation(
        mvs.BallAndStick(
            is_heme,
            colors=[
                # RGB values are in the range from 0 to 1
                mvs.Color((1.0, 0.6, 0.2)),
                # Highlight the iron ion and the nitrogen atoms that coordinate it
                mvs.Color(biotite.colors["darkgreen"], is_heme & (cyt_c.element == "N")),
                mvs.Color("firebrick", cyt_c.element == "FE"),
            ],
        )
    )
    view

A common use case is coloring atoms by their element.
For this purpose :meth:`Color.from_elements()` creates the corresponding list of
:class:`Color` objects.

.. jupyter-execute::

    view = mvs.MolView.from_atoms(cyt_c, "1C75")
    snapshot = view.snapshots[0]
    snapshot.add_representation(mvs.Cartoon(is_protein, colors=[mvs.Color("lightgray")]))
    snapshot.add_representation(
        mvs.BallAndStick(
            is_heme,
            # Use the default element colors, but replace the color of carbon
            colors=mvs.Color.from_elements(
                cyt_c, is_heme, {"C": biotite.colors["lightorange"]}
            ),
        )
    )
    view

Labels and tooltips
-------------------
Text can be attached to atoms in two different ways:
A :class:`Label` is permanently displayed at the center of the selected atoms,
whereas a :class:`Tooltip` only appears when the mouse hovers over one of the
selected atoms.
To label each atom individually, use :class:`AtomLabels` instead of adding a
:class:`Label` for each atom.

.. jupyter-execute::

    view = mvs.MolView.from_atoms(cyt_c, "1C75")
    snapshot = view.snapshots[0]
    snapshot.add_representation(mvs.Cartoon(is_protein, colors=[mvs.Color("lightgray")]))
    snapshot.add_representation(
        mvs.BallAndStick(is_heme, colors=[mvs.Color(biotite.colors["lightorange"])])
    )
    # Label the first and last residue of the protein
    res_ids = cyt_c.res_id[is_protein]
    snapshot.add_label(mvs.Label("N-terminus", is_protein & (cyt_c.res_id == res_ids[0])))
    snapshot.add_label(mvs.Label("C-terminus", is_protein & (cyt_c.res_id == res_ids[-1])))
    # Hover over the heme group to see the tooltip
    snapshot.add_tooltip(mvs.Tooltip("Heme C", is_heme))
    view

Adjusting the camera
--------------------
By default, the viewer chooses the camera position, so that the entire scene is
visible.
To zoom onto a region of interest, set the ``camera`` attribute to a :class:`Focus`.

.. jupyter-execute::

    # Keep some of the environment of the heme group in view
    snapshot.camera = mvs.Focus(is_heme, radius_factor=1.5)
    view

Drawing custom shapes
---------------------
In addition to the molecule itself, a snapshot may contain geometric shapes, such as
arrows, boxes or text at arbitrary positions.
These are called *primitives*.
In contrast to representations and labels, primitives are not attached to atoms:
Their positions are given as coordinates, which are of course easily obtained from
the :class:`.AtomArray`.

In this example a :class:`Box` encloses the heme group.
In addition, a :class:`Distance` measures how far the two termini of the protein
are apart:
This is a dashed line, that is automatically labeled with its length.

.. jupyter-execute::

    view = mvs.MolView.from_atoms(cyt_c, "1C75")
    snapshot = view.snapshots[0]
    snapshot.add_representation(mvs.Cartoon(is_protein, colors=[mvs.Color("lightgray")]))
    snapshot.add_representation(
        mvs.BallAndStick(is_heme, colors=[mvs.Color(biotite.colors["lightorange"])])
    )

    heme_coord = cyt_c.coord[is_heme]
    lower = heme_coord.min(axis=0)
    upper = heme_coord.max(axis=0)
    snapshot.add_primitive(
        mvs.Box(
            center=(lower + upper) / 2,
            # The extent is measured from the center: Add a margin of 1 Å
            extent=(upper - lower) / 2 + 1,
            color=biotite.colors["lightgreen"],
            opacity=0.3,
        )
    )

    ca_coord = cyt_c.coord[is_protein & (cyt_c.atom_name == "CA")]
    snapshot.add_primitive(
        mvs.Distance(
            start=ca_coord[0],
            end=ca_coord[-1],
            radius=0.15,
            dash_length=0.5,
            color=biotite.colors["darkgreen"],
            label_size=2,
        )
    )
    view

Displaying multiple snapshots
-----------------------------
A :class:`MolView` may also comprise multiple snapshots.
A viewer can step through these snapshots or play them as animation.
If :meth:`MolView.from_atoms()` is given an :class:`.AtomArrayStack`, it creates
a snapshot for each model.

.. jupyter-execute::

    # Fetch an NMR ensemble
    pdbx_file = pdbx.BinaryCIFFile.read(rcsb.fetch("1L2Y", "bcif"))
    tc5b = pdbx.get_structure(pdbx_file, include_bonds=True)
    print("Number of models:", tc5b.stack_depth())

    view = mvs.MolView.from_atoms(tc5b, "1L2Y", duration=0.5)
    for snapshot in view.snapshots:
        snapshot.add_representation(
            mvs.Cartoon(colors=[mvs.Color(biotite.colors["lightgreen"])])
        )
    view

As each snapshot is an independent object, the snapshots may differ in any aspect,
including the structure they show.
In this case create each :class:`Snapshot` separately and pass them to the
:class:`MolView` constructor.
