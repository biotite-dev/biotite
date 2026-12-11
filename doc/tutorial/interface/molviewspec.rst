.. include:: /tutorial/preamble.rst

Interface to MolViewSpec
========================

.. currentmodule:: biotite.interface.molviewspec

`MolViewSpec <https://molstar.org/mol-view-spec/>`_ is a file format that describes
a molecular scene:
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

Creating a view
---------------
The central class of the subpackage is the :class:`MolView`, which represents a
complete visualization.
It contains one or multiple :class:`Snapshot` objects, each one describing a scene
that shows a structure.
For now we stick to a single snapshot:
:meth:`MolView.from_atoms()` creates a view with one snapshot for the given
:class:`.AtomArray`.
This snapshot is filled step by step with the things we would like to see.
As the structure does not show up by itself, we need to add at least one
:class:`Representation`, such as a :class:`Cartoon`.

.. jupyter-execute::

    import numpy as np
    import biotite
    import biotite.database.rcsb as rcsb
    import biotite.interface.molviewspec as mvs
    import biotite.structure as struc
    import biotite.structure.io.pdbx as pdbx

    # Fetch and load cytochrome C structure and remove water
    pdbx_file = pdbx.BinaryCIFFile.read(rcsb.fetch("1C75", "bcif"))
    structure = pdbx.get_structure(pdbx_file, model=1, include_bonds=True)
    cyt_c = structure[structure.res_name != "HOH"]

    view = mvs.MolView.from_atoms(cyt_c, "1C75")
    snapshot = view.snapshots[0]
    snapshot.add_representation(mvs.Cartoon())
    view

The canvas above is not a static image:
You can rotate, move and zoom the scene with the mouse.
Hovering over an atom shows which atom it is, including the name that was given to
the structure.

.. note::

    Displaying a :class:`MolView` as interactive canvas is a feature of this
    documentation, which embeds the *Mol** viewer for this purpose.
    How to display a view on your own device is explained at the
    :ref:`end of this tutorial <molviewspec_export>`.

Selecting atoms
---------------
Most classes in :mod:`biotite.interface.molviewspec` take a `mask` parameter that
defines which atoms they apply to.
This is a boolean mask, as you already know it from indexing an :class:`.AtomArray`.
Hence, you can use the entire toolset of *Biotite* to select atoms, instead of
learning a new selection language.
If the mask is omitted, all atoms are selected.

Here we give each part of the cytochrome C its own representation:
the protein is shown as cartoon, the heme group as ball-and-stick model and the
iron ion as sphere.

.. jupyter-execute::

    is_protein = struc.filter_amino_acids(cyt_c)
    is_heme = cyt_c.res_name == "HEC"
    is_iron = cyt_c.element == "FE"

    view = mvs.MolView.from_atoms(cyt_c, "1C75")
    snapshot = view.snapshots[0]
    snapshot.add_representation(mvs.Cartoon(is_protein))
    snapshot.add_representation(mvs.BallAndStick(is_heme & ~is_iron))
    snapshot.add_representation(mvs.Spacefill(is_iron))
    view

Have a look at the reference page of :mod:`biotite.interface.molviewspec` to see all
available representations and their parameters.

Coloring
--------
Each representation takes a list of :class:`Color` objects.
The color itself is either given as color name, as hexadecimal code or as RGB tuple.
Like the representation, a :class:`Color` may have a mask, which restricts the color
to a part of the representation.
The colors are applied in the given order, i.e. later colors override earlier ones.

.. jupyter-execute::

    view = mvs.MolView.from_atoms(cyt_c, "1C75")
    snapshot = view.snapshots[0]
    snapshot.add_representation(
        mvs.Cartoon(
            is_protein,
            colors=[
                mvs.Color("lightgray"),
                # Highlight the two cysteine residues that bind the heme group
                mvs.Color(biotite.colors["darkgreen"], cyt_c.res_name == "CYS"),
            ],
        )
    )
    snapshot.add_representation(
        mvs.BallAndStick(
            is_heme & ~is_iron,
            # RGB values are in the range from 0 to 1
            colors=[mvs.Color((1.0, 0.6, 0.2))],
        )
    )
    snapshot.add_representation(
        mvs.Spacefill(is_iron, colors=[mvs.Color(biotite.colors["darkorange"])])
    )
    view

A common use case is coloring atoms by their element.
For this purpose :meth:`Color.from_elements()` creates the corresponding list of
:class:`Color` objects.
The following snippet also shows two parameters that are available for every
representation:
`opacity` makes a representation transparent and `size_factor` scales it.

.. jupyter-execute::

    view = mvs.MolView.from_atoms(cyt_c, "1C75")
    snapshot = view.snapshots[0]
    snapshot.add_representation(
        mvs.Surface(is_protein, colors=[mvs.Color("white")], opacity=0.3)
    )
    snapshot.add_representation(
        mvs.BallAndStick(
            is_heme,
            # Use the default element colors, but replace the color of carbon
            colors=mvs.Color.from_elements(
                cyt_c, is_heme, {"C": biotite.colors["lightorange"]}
            ),
            size_factor=1.5,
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

    # The residues whose side chains are bound to the heme group
    is_binding = is_protein & np.isin(cyt_c.res_name, ["CYS", "HIS", "MET"])
    is_side_chain = ~np.isin(cyt_c.atom_name, ["N", "C", "O"])

    view = mvs.MolView.from_atoms(cyt_c, "1C75")
    snapshot = view.snapshots[0]
    snapshot.add_representation(mvs.Cartoon(is_protein, colors=[mvs.Color("lightgray")]))
    snapshot.add_representation(
        mvs.BallAndStick(
            is_binding & is_side_chain, colors=[mvs.Color(biotite.colors["dimgreen"])]
        )
    )
    snapshot.add_representation(
        mvs.BallAndStick(is_heme, colors=[mvs.Color(biotite.colors["lightorange"])])
    )
    # A single label for the entire heme group...
    snapshot.add_label(mvs.Label("Heme", is_heme))
    # ...and one label for each binding residue, placed at its CA atom
    is_binding_ca = is_binding & (cyt_c.atom_name == "CA")
    snapshot.add_label(
        mvs.AtomLabels(
            [
                f"{res_name.capitalize()}{res_id}"
                for res_name, res_id in zip(
                    cyt_c.res_name[is_binding_ca], cyt_c.res_id[is_binding_ca]
                )
            ],
            is_binding_ca,
        )
    )
    # Hover over the protein to see the tooltip
    snapshot.add_tooltip(mvs.Tooltip("Cytochrome c-553", is_protein))
    view

Adjusting the camera
--------------------
By default, the viewer chooses the camera position, so that the entire scene is
visible.
To zoom onto a region of interest, set the ``camera`` attribute to a :class:`Focus`.
Optionally, the viewing direction can be chosen.

.. jupyter-execute::

    snapshot.camera = mvs.Focus(
        is_heme,
        # Look from the outside onto the heme group...
        direction=struc.centroid(cyt_c[is_protein]) - struc.centroid(cyt_c[is_heme]),
        # ...but keep some of its environment in view
        radius_factor=1.5,
    )
    view

If you need full control, a :class:`Camera` sets the exact position and orientation
of the camera instead.
Likewise, the background color is set via the ``canvas`` attribute, which takes a
:class:`Canvas`.

Drawing custom shapes
---------------------
In addition to the molecule itself, a snapshot may contain geometric shapes, such as
arrows, boxes or text at arbitrary positions.
These are called *primitives*.
In contrast to representations and labels, primitives are not attached to atoms:
Their positions are given as coordinates, which are of course easily obtained from
the :class:`.AtomArray`.
A special type of primitive is the :class:`Distance`, which draws a dashed line and
automatically labels it with the measured distance.

In this example we measure the distances between the iron ion and the two atoms
of the protein that coordinate it.

.. jupyter-execute::

    iron_coord = cyt_c.coord[is_iron][0]
    # The nitrogen and sulfur atom of the protein in direct vicinity of the iron ion
    is_coordinating = (
        is_protein
        & np.isin(cyt_c.element, ["N", "S"])
        & (struc.distance(cyt_c, iron_coord) < 2.5)
    )
    coord_1, coord_2 = cyt_c.coord[is_coordinating]

    view = mvs.MolView.from_atoms(cyt_c, "1C75")
    snapshot = view.snapshots[0]
    is_shown = is_heme | (is_binding & is_side_chain)
    snapshot.add_representation(
        mvs.BallAndStick(
            is_shown,
            colors=mvs.Color.from_elements(cyt_c, is_shown, {"C": "lightgray"}),
            ignore_hydrogens=True,
        )
    )
    for coord in (coord_1, coord_2):
        snapshot.add_primitive(
            mvs.Distance(start=iron_coord, end=coord, color="black", label_size=1.0)
        )

    # Look at the heme group from the side
    axis = coord_1 - coord_2
    axis /= np.linalg.norm(axis)
    direction = np.cross(axis, [1, 0, 0])
    direction /= np.linalg.norm(direction)
    snapshot.camera = mvs.Focus(is_heme, direction=direction, up=axis, radius_factor=1.5)

    # Point at the heme group from the side
    side = np.cross(axis, direction)
    snapshot.add_primitive(
        mvs.Arrow(
            start=iron_coord + 12 * side,
            end=iron_coord + 8 * side,
            tube_radius=0.15,
            color=biotite.colors["darkorange"],
        )
    )
    snapshot.add_primitive(
        mvs.Text(
            position=iron_coord + 14 * side, text="Heme", size=1.5, color="black"
        )
    )
    view

Displaying multiple snapshots
-----------------------------
A :class:`MolView` may also comprise multiple snapshots.
A viewer can step through these snapshots or play them as animation.
If :meth:`MolView.from_atoms()` is given an :class:`.AtomArrayStack`, it creates
a snapshot for each model.
The duration each snapshot is shown, is set via the `duration` parameter.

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
        snapshot.add_representation(
            mvs.BallAndStick(
                tc5b.res_name == "TRP",
                colors=[mvs.Color(biotite.colors["dimorange"])],
                ignore_hydrogens=True,
            )
        )
    view

As each snapshot is an independent object, the snapshots may differ in any aspect,
including the structure they show.
In this case create each :class:`Snapshot` separately and pass them to the
:class:`MolView` constructor.

.. _molviewspec_export:

Exporting a view
----------------
To use a view outside of this documentation, convert it into a *MolViewSpec* state
with :meth:`MolView.serialize()`.
The result is a dictionary that only needs to be written into a JSON file with the
``.mvsj`` suffix.

.. jupyter-execute::

    import json
    from tempfile import NamedTemporaryFile

    state = view.serialize()
    print(state["kind"])
    print(state["metadata"]["version"])

    temp = NamedTemporaryFile("w", suffix=".mvsj")
    json.dump(state, temp)
    temp.flush()

The file is self-contained, as the structure itself is embedded into it.
For large structures or many models the file may become quite large.
In this case ``serialize(compress=True)`` reduces its size considerably.
Hence, it can be opened by any program supporting *MolViewSpec* without
further ado, for example by dragging it into the
`Mol* viewer <https://molstar.org/viewer/>`_.
Furthermore, the `molviewspec <https://pypi.org/project/molviewspec/>`_ Python
package is able to display such a state in a *Jupyter* notebook.

.. jupyter-execute::
    :hide-code:

    temp.close()
