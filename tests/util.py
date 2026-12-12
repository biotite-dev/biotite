import shutil
import tempfile
import urllib.error
import urllib.request
from importlib import import_module
from pathlib import Path
import numpy as np


def data_dir(subdir):
    return Path(__file__).resolve().parent / subdir / "data"


### Functions for conditional test skips ###

tested_urls = {}


def cannot_connect_to(url):
    if url not in tested_urls:
        try:
            urllib.request.urlopen(url)
            tested_urls[url] = False
        except urllib.error.URLError:
            tested_urls[url] = True
    return tested_urls[url]


def is_not_installed(program):
    return shutil.which(program) is None


### Environment of the doctests ###

# The packages whose attributes are available in the doctests of a package,
# in addition to the attributes of the package itself
DOCTEST_CONTEXT = {
    "biotite": [],
    "biotite.sequence": ["biotite.sequence.align"],
    "biotite.sequence.align": ["biotite.sequence"],
    "biotite.sequence.phylo": ["biotite.sequence"],
    "biotite.sequence.graphics": ["biotite.sequence"],
    "biotite.sequence.io": ["biotite.sequence"],
    "biotite.sequence.io.fasta": ["biotite.sequence"],
    "biotite.sequence.io.fastq": ["biotite.sequence"],
    "biotite.sequence.io.genbank": ["biotite.sequence", "biotite.database.entrez"],
    "biotite.sequence.io.gff": ["biotite.sequence", "biotite.sequence.io.fasta"],
    "biotite.structure": ["biotite.structure.io", "biotite.structure.info"],
    "biotite.structure.graphics": ["biotite.structure"],
    "biotite.structure.io": ["biotite.structure"],
    "biotite.structure.io.pdb": ["biotite.structure", "biotite"],
    "biotite.structure.io.pdbx": ["biotite.structure"],
    "biotite.structure.io.pdbqt": ["biotite.structure", "biotite.structure.info"],
    "biotite.structure.io.mol": ["biotite.structure", "biotite.structure.info"],
    "biotite.structure.info": ["biotite.structure"],
    "biotite.structure.alphabet": ["biotite.structure"],
    "biotite.database.entrez": [],
    "biotite.database.rcsb": [],
    "biotite.database.afdb": [],
    "biotite.database.uniprot": [],
    "biotite.database.pubchem": ["biotite.structure.info"],
    "biotite.application": ["biotite.application.clustalo", "biotite.sequence"],
    "biotite.application.muscle": ["biotite.sequence"],
    "biotite.application.clustalo": ["biotite.sequence"],
    "biotite.application.mafft": ["biotite.sequence"],
    "biotite.application.sra": ["biotite.sequence"],
    "biotite.application.tantan": ["biotite.sequence"],
    "biotite.application.viennarna": [
        "biotite.sequence",
        "biotite.sequence.align",
        "biotite.structure",
        "biotite.structure.io.pdbx",
    ],
    "biotite.application.mmseqs": [
        "biotite.sequence",
        "biotite.sequence.align",
        "biotite.sequence.io.fasta",
    ],
    "biotite.application.diamond": [
        "biotite.sequence",
        "biotite.sequence.align",
    ],
    "biotite.application.dssp": ["biotite.structure"],
    "biotite.application.autodock": ["biotite.structure", "biotite.structure.info"],
    "biotite.interface.rdkit": ["biotite.structure", "biotite.structure.info"],
}


def doctest_globals(package_name):
    """
    Create the variables that are available in the doctests of the given package.

    Besides the tests, the documentation uses this function to run the doctests that
    create figures.
    """
    import biotite.structure.io.pdbx as pdbx

    # Collect all attributes of this package and its context packages
    globs = {}
    # The package itself is also used as context
    for name in DOCTEST_CONTEXT[package_name] + [package_name]:
        context_package = import_module(name)
        globs.update(
            {attr: getattr(context_package, attr) for attr in dir(context_package)}
        )

    # Add fixed names for certain paths
    globs["path_to_directory"] = tempfile.gettempdir()
    globs["path_to_structure_data"] = data_dir("structure")
    globs["path_to_structures"] = globs["path_to_structure_data"] / "pdb"
    globs["path_to_sequences"] = data_dir("sequence")
    # Add frequently used modules
    globs["np"] = np
    # Add frequently used objects
    atoms = pdbx.get_structure(
        pdbx.BinaryCIFFile.read(globs["path_to_structures"] / "1l2y.bcif"),
        include_bonds=True,
    )
    globs["atom_array_stack"] = atoms
    globs["atom_array"] = globs["atom_array_stack"][0]

    return globs
