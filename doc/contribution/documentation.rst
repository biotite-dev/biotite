Writing the documentation
=========================

Having good documentation on a package is arguably as important as the
code itself.
Hence, *Biotite* provides in addition to the API reference documented in
docstrings, a comprehensive documentation residing in the ``doc/`` directory
containing tutorials, examples and more.

Documentation generation
------------------------
*Biotite* uses the widely used `Sphinx <https://www.sphinx-doc.org>`_ package
for generating its documentation.
Therefore, the documentation is based on *reStructuredText* files.
The line length of these ``*.rst`` files is also limited to 79 characters
where reasonable.

To build the documentation, run from the root directory of the repository

.. code-block:: console

    $ sphinx-build doc build/doc

or in a ``pixi``-managed environment

.. code-block:: console

    $ pixi install -e test-mmseqs
    $ env PATH="$PWD/.pixi/envs/test-mmseqs/bin:$PATH" pixi run -e doc doc-full

The additional environment allows running *MMseqs2* and *Foldseek* without introducing
their incompatible dependencies into the documentation environment itself.

Viewing the documentation
^^^^^^^^^^^^^^^^^^^^^^^^^
The built pages can be opened directly from ``build/doc`` in the browser.
However, the interactive molecular viewer is not available this way, as browsers
forbid pages from the local file system to load the displayed scenes:
A static image is shown instead.
To enable the interactive viewer, serve the documentation from a local server

.. code-block:: console

    $ python -m http.server --directory build/doc

and open ``http://localhost:8000`` in the browser.

Documentation structure
-----------------------
*Biotite* employs the
`Divio documentation system <https://documentation.divio.com>`_.
In short, the documentation is split into four different parts that
address different purposes and audiences:

.. list-table:: Documentation sections
    :widths: 10 20 20
    :header-rows: 1

    * - Part
      - Summary
      - Section in *Biotite*
    * - `Tutorials <https://documentation.divio.com/tutorials.html>`_
      - Learning of basic concepts via simple examples
      - Tutorial
    * - `How-to guides <https://documentation.divio.com/how-to.html>`_
      - Step-by-step instructions for specific real-world tasks
      - Example gallery
    * - `Explanation <https://documentation.divio.com/explanation.html>`_
      - Detailed explanation of concepts
      - Literature citations, contributor guide
    * - `Reference <https://documentation.divio.com/reference.html>`_
      - Technical description in a consistent format
      - API reference

When adding new content, please consider which part of the documentation
it fits best and adhere to the purpose of that part.
You might also consider splitting the content into multiple parts
(e.g. into an example for the gallery and a tutorial), if you think your
content fulfills a mixture of different purposes.

.. _example_gallery:

Example gallery
---------------
For gallery generation the package *sphinx-gallery* is used.
Please refer to its
`documentation <http://sphinx-gallery.readthedocs.io>`_
for further information on script formatting.
The example scripts are placed in ``doc/examples/scripts`` in the subdirectory
that best fits the topic of the example.
Choose a title for the example that focuses on the employed method rather than
the biological context.
For example,
'*Homology search and multiple sequence alignment of protein sequences*'
would be a better name than
'*Similarities of lysozyme variants*'.

Building the example gallery for the first time may take a while, as all
scripts are executed.
To build the documentation without the gallery and the tutorial, run

.. code-block:: console

    $ sphinx-build -D plot_gallery=0 doc build/doc

or, equivalently,

.. code-block:: console

    $ pixi run -e doc doc

You may also ask the *Biotite* maintainers to run the example script and check
the generated page, if building the gallery on your device is not possible.

Static images
^^^^^^^^^^^^^
Static images can be included by adding the following comment in the
corresponding code block:

.. code-block:: python

    # sphinx_gallery_static_image = <name_of_the_image>.png

The image file must be stored in the same directory as the example script.

Molecular visualizations
^^^^^^^^^^^^^^^^^^^^^^^^
Molecular structures are visualized with the `Mol* <https://molstar.org/>`_ viewer,
which is embedded into the documentation and downloaded when the documentation is
built.
The scene to be shown is described with :mod:`biotite.interface.molviewspec`:
Each :class:`biotite.interface.molviewspec.MolView` object in an example script
is automatically displayed as interactive canvas below the code block in which it
was created or changed.
For consistency all views are displayed in the same *illustrative* style.

Under the hood, the *MolViewSpec* state of each view is written as JSON file into
``doc/static/molviewspec``, from where the page loads it into the viewer.
In addition each view is rendered into an image.
It is shown in place of the canvas, until the canvas is ready, and stays there if
the browser of the reader is not able to create the canvas.
The image is also used for the thumbnail of the example.
The size of the thumbnail in pixels can be adapted by a comment in the code block
that creates the view, for example

.. code-block:: python

    # molview_image_size = (1500, 600)

This requires a headless browser, which is installed by

.. code-block:: console

    $ playwright install chromium-headless-shell

The ``doc-full`` task of ``pixi`` already includes this step.

Tutorial
--------
When adding new content for a broad audience, it is appreciated to update the
tutorial pages (``doc/tutorial/``) as well.
The tutorial uses `jupyter-sphinx <https://jupyter-sphinx.readthedocs.io>`_ to
run the code snippets and show the results.
This has the advantage that the output of code snippets is not static but
dynamically generated based on the current state of the *Biotite* source
code.

Make sure to add

.. code-block:: rst

    .. include:: /tutorial/preamble.rst

at the beginning of the tutorial page.

To display a :class:`biotite.interface.molviewspec.MolView` as interactive canvas
in the tutorial, put the object in the last line of a code snippet.
As for the example gallery, this requires a headless browser.

API reference
-------------
Each  *Biotite* subpackage has a dedicated reference page, describing
its classes and functions.
The categories and classes/functions that are assigned to it can be set
in ``doc/apidoc.json``.
Classes/functions that are not assigned to any category are placed in
the 'Miscellaneous' category or, if no class/function is assigned,
in the 'Content' category.

Citing articles
---------------
*Biotite* uses
`sphinxcontrib-bibtex <https://sphinxcontrib-bibtex.readthedocs.io>`_ for
creating references in docstrings, examples, etc.
The references are stored in ``doc/references.bib`` with citation keys
in ``[Author][year]`` format.
References are cited with the ``:footcite:`` role and the bibliography
is rendered where the ``.. footbibliography::`` directive is placed.

Adding articles to bibliography
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
The recommended way to add articles to the bibliography is not to add them
directly to ``references.bib``, but to update the *Biotite*
`Zotero <https://www.zotero.org/>`_ library.
As this step is a bit more involved, you may also ask the *Biotite* maintainers
to add the article for you.

After installation of *Zotero* and
`Better BibTeX <https://retorque.re/zotero-better-bibtex/>`_, import the
`Biotite library <https://www.zotero.org/groups/5533833/biotite_documentation>`_.
Then, edit the citation format (``Preferences > Better BibTeX``):

- ``Citation keys > Citation key formula``:

  .. code-block:: none

      auth.capitalize + year

- ``Export > Fields > Fields to omit from export``:

  .. code-block:: none

      file, langid, abstract, urldate, copyright, keywords, annotation

- ``Export > Export unicode as plain text latex commands``: uncheck

To update ``references.bib``, export the library as ``Better BibTeX``.

Setting NCBI API key
--------------------
The example gallery as well as the tutorial use :mod:`biotite.database.entrez`
to fetch sequence data.
Hence, these scripts may raise a ``RequestError`` due to
a high number of requests to the NCBI Entrez database.
This can be fixed by exporting the ``NCBI_API_KEY`` environment variable,
containing an
`NCBI API key <https://ncbiinsights.ncbi.nlm.nih.gov/2017/11/02/new-api-keys-for-the-e-utilities/>`_.
