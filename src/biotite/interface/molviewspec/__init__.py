"""
This subpackage provides an interface to
`MolViewSpec <https://molstar.org/mol-view-spec/>`_ (*MVS*), a declarative format
for describing molecular visualizations.
A :class:`Snapshot` describes how an :class:`.AtomArray` is visualized.
One or multiple snapshots are combined into a :class:`MolView`, which can be
serialized into the *MolViewSpec* JSON format (*MVSJ*) and displayed by any
compatible viewer, most notably `Mol* <https://molstar.org/>`_.

In contrast to the other interfaces, this subpackage requires no additional package
to be installed:
The structure itself and all atom selections are directly embedded into the
serialized view.

Examples
--------

>>> import json
>>> from os.path import join
>>> snapshot = Snapshot(atom_array)
>>> snapshot.add_representation(
...     Cartoon(
...         colors=[Color("lightgray"), Color("red", atom_array.res_name == "TRP")]
...     )
... )
>>> view = MolView(snapshot)
>>> with open(join(path_to_directory, "view.mvsj"), "w") as file:
...     json.dump(view.serialize(), file)
"""

__name__ = "biotite.interface.molviewspec"
__author__ = "Patrick Kunzmann"

from .model import *
from .primitives import *
from .representation import *
