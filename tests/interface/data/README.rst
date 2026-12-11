Datasets for testing interfaces
===============================

- ``smiles.txt``: Randomly selected SMILES strings from the
  ``pdbx_chem_comp_descriptor.descriptor`` of the CCD.
- ``molviewspec.schema.json``: JSON schema (draft 2020-12) for *MolViewSpec* states
  (*MVSJ*).
  It was generated from the tree schema of *Mol** 5.13.1, the reference
  implementation of *MolViewSpec*:
  ``MVSTreeSchema`` and ``MVSAnimationSchema`` from the ``molstar`` NPM package
  (``lib/extensions/mvs/tree/``) were loaded in a browser and for each node kind
  the allowed parents and the name, type, description and optionality of each
  parameter were dumped.
  A script converted this dump into the schema, with one definition per node kind.
  The color names were taken from ``lib/mol-util/color/names.js``, the selector
  expressions from ``tree/mvs/param-types.js`` and the metadata from
  ``mvs-data.d.ts``.

  The schema is stricter than the validation of *Mol** in the following aspects:

  - Unknown properties are forbidden everywhere, except in ``custom``.
  - ``kind`` is also required for a state with a single snapshot.
  - At least one snapshot is required for ``"kind": "multiple"``.
  - Vectors must have exactly 3, rotation matrices 9 and transformation matrices
    16 elements.
  - Opacities must be in the range from 0 to 1.
  - Durations, ``size_factor`` and ``radius_factor`` must not be negative.
  - The version must consist of dot-separated numbers.
  - Two colors combined via ``/`` are not accepted as color.

  It is not checked whether a *MolQL* expression is valid.
