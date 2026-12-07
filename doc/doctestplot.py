"""
Show the figures created by doctests in the API reference.
"""

__author__ = "Patrick Kunzmann"

import doctest
from os import makedirs
from os.path import join
import matplotlib.pyplot as plt
from sphinx.errors import ExtensionError
from tests.util import DOCTEST_CONTEXT, doctest_globals

# The resolution of the figures in dots per inch...
DPI = 200
# ...and the scale in percent at which they are displayed
SCALE = 50


class _OutputIgnorer(doctest.OutputChecker):
    """
    Accept any output of a doctest example, as checking the output is the task of
    the tests.
    """

    def check_output(self, want, got, optionflags):
        return True


def plot_doctest(app, what, name, obj, options, lines):
    """
    Run the doctest of a docstring that uses *Matplotlib* and append the created
    figures to the docstring.

    This function is a handler for the ``autodoc-process-docstring`` event.
    The doctest is run in the same environment as in the tests.
    """
    if not any("matplotlib" in line for line in lines):
        return
    # Find the package the documented object belongs to
    package_name = name
    while package_name not in DOCTEST_CONTEXT:
        package_name, _, _ = package_name.rpartition(".")
        if not package_name:
            return

    test = doctest.DocTestParser().get_doctest(
        "\n".join(lines), doctest_globals(package_name), name, None, None
    )
    runner = doctest.DocTestRunner(checker=_OutputIgnorer(), verbose=False)
    # Remove figures that may be left from other code
    plt.close("all")
    messages = []
    runner.run(test, out=messages.append)
    if runner.failures > 0:
        raise ExtensionError(f"The doctest of '{name}' failed:\n" + "".join(messages))

    plot_dir = join(app.srcdir, "apidoc", "plots")
    makedirs(plot_dir, exist_ok=True)
    for i, figure_number in enumerate(plt.get_fignums()):
        file_name = f"{name}_{i}.png"
        plt.figure(figure_number).savefig(join(plot_dir, file_name), dpi=DPI)
        # The 'Examples' section is the last section of a docstring
        lines += [
            "",
            f".. image:: /apidoc/plots/{file_name}",
            f"    :scale: {SCALE}",
            "",
        ]
    plt.close("all")
