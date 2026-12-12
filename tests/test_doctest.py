__author__ = "Patrick Kunzmann"

import doctest
from importlib import import_module
import numpy as np
import pytest
from tests.util import cannot_connect_to, doctest_globals, is_not_installed

NCBI_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/"
RCSB_URL = "https://www.rcsb.org/"
AFDB_URL = "https://alphafold.ebi.ac.uk/"
UNIPROT_URL = "https://www.uniprot.org/"
PUBCHEM_URL = "https://pubchem.ncbi.nlm.nih.gov/"


# Optional dependencies that are required by the doctests of the respective package
REQUIRED_MODULES = {
    "biotite.sequence.graphics": "matplotlib",
    "biotite.structure.graphics": "matplotlib",
    "biotite.interface.rdkit": "rdkit",
}

# Keep test parameters in separate variable to generate IDs from them
TEST_PARAMETERS = [
    pytest.param("biotite"),
    pytest.param("biotite.sequence"),
    pytest.param("biotite.sequence.align"),
    pytest.param("biotite.sequence.phylo"),
    pytest.param("biotite.sequence.graphics"),
    pytest.param("biotite.sequence.io"),
    pytest.param("biotite.sequence.io.fasta"),
    pytest.param("biotite.sequence.io.fastq"),
    pytest.param(
        "biotite.sequence.io.genbank",
        marks=pytest.mark.skipif(
            cannot_connect_to(NCBI_URL), reason="NCBI Entrez is not available"
        ),
    ),
    pytest.param(
        "biotite.sequence.io.gff", marks=pytest.mark.filterwarnings("ignore:")
    ),
    pytest.param("biotite.structure"),
    pytest.param("biotite.structure.graphics"),
    pytest.param("biotite.structure.io"),
    pytest.param("biotite.structure.io.pdb"),
    pytest.param("biotite.structure.io.pdbx"),
    pytest.param("biotite.structure.io.pdbqt"),
    pytest.param("biotite.structure.io.mol"),
    pytest.param("biotite.structure.info"),
    pytest.param("biotite.structure.alphabet"),
    pytest.param(
        "biotite.database.entrez",
        marks=pytest.mark.skipif(
            cannot_connect_to(NCBI_URL), reason="NCBI Entrez is not available"
        ),
    ),
    pytest.param(
        "biotite.database.rcsb",
        marks=pytest.mark.skipif(
            cannot_connect_to(RCSB_URL), reason="RCSB PDB is not available"
        ),
    ),
    pytest.param(
        "biotite.database.afdb",
        marks=[
            pytest.mark.skipif(
                cannot_connect_to(AFDB_URL), reason="AlphaFold DB is not available"
            ),
            # TODO: Check if AFDB tests in CI are still flaky
            pytest.mark.skip("Currently, AFDB is regularly busy"),
        ],
    ),
    pytest.param(
        "biotite.database.uniprot",
        marks=pytest.mark.skipif(
            cannot_connect_to(UNIPROT_URL), reason="UniProt is not available"
        ),
    ),
    pytest.param(
        "biotite.database.pubchem",
        marks=[
            pytest.mark.skipif(
                cannot_connect_to(PUBCHEM_URL), reason="PubChem is not available"
            ),
            pytest.mark.skip("Server is regularly busy"),
        ],
    ),
    pytest.param(
        "biotite.application",
        marks=pytest.mark.skipif(
            is_not_installed("clustalo"), reason="Software is not installed"
        ),
    ),
    pytest.param(
        "biotite.application.muscle",
        marks=[
            pytest.mark.skipif(
                is_not_installed("muscle"), reason="Software is not installed"
            ),
            pytest.mark.skip("Possible version clash with Muscle software"),
        ],
    ),
    pytest.param(
        "biotite.application.clustalo",
        marks=pytest.mark.skipif(
            is_not_installed("clustalo"), reason="Software is not installed"
        ),
    ),
    pytest.param(
        "biotite.application.mafft",
        marks=pytest.mark.skipif(
            is_not_installed("mafft"), reason="Software is not installed"
        ),
    ),
    pytest.param(
        "biotite.application.sra",
        marks=pytest.mark.skipif(
            is_not_installed("fasterq-dump"), reason="Software is not installed"
        ),
    ),
    pytest.param(
        "biotite.application.tantan",
        marks=pytest.mark.skipif(
            is_not_installed("tantan"), reason="Software is not installed"
        ),
    ),
    pytest.param(
        "biotite.application.viennarna",
        marks=pytest.mark.skipif(
            is_not_installed("RNAfold") | is_not_installed("RNAplot"),
            reason="Software is not installed",
        ),
    ),
    pytest.param(
        "biotite.application.mmseqs",
        marks=pytest.mark.skipif(
            is_not_installed("mmseqs") | is_not_installed("foldseek"),
            reason="Software is not installed",
        ),
    ),
    pytest.param(
        "biotite.application.diamond",
        marks=pytest.mark.skipif(
            is_not_installed("diamond"), reason="Software is not installed"
        ),
    ),
    pytest.param(
        "biotite.application.dssp",
        marks=pytest.mark.skipif(
            is_not_installed("mkdssp"), reason="Software is not installed"
        ),
    ),
    pytest.param(
        "biotite.application.autodock",
        marks=pytest.mark.skipif(
            is_not_installed("vina"), reason="Software is not installed"
        ),
    ),
    pytest.param("biotite.interface.rdkit"),
]


@pytest.mark.parametrize(
    "package_name",
    TEST_PARAMETERS,
    ids=[param.values[0] for param in TEST_PARAMETERS],
)
def test_doctest(package_name):
    """
    Run all doctest strings in all Biotite subpackages.
    """
    required_module = REQUIRED_MODULES.get(package_name)
    if required_module is not None:
        pytest.importorskip(required_module)

    globs = doctest_globals(package_name)

    # Adjust NumPy print formatting
    np.set_printoptions(precision=3, floatmode="maxprec_equal")

    # Run doctests
    # This test does not use 'testfile()' or 'testmod()'
    # due to problems with doctest identification for attributes
    # implemented in the Rust extension module
    # More information below
    package = import_module(package_name)
    runner = doctest.DocTestRunner(
        verbose=False,
        optionflags=doctest.ELLIPSIS
        | doctest.REPORT_ONLY_FIRST_FAILURE
        | doctest.NORMALIZE_WHITESPACE,
    )
    for test in doctest.DocTestFinder(exclude_empty=False).find(
        package,
        package.__name__,
        # It is necessary to set 'module' to 'False', as otherwise
        # functions and classes from the Rust extension module would be
        # falsely identified as members of an external module by
        # 'DocTestFinder._find()' and consequently would be ignored
        #
        # Setting 'module=False' omits this check
        # This check is not necessary as the biotite subpackages
        # ('__init__.py' modules) should only contain attributes, that
        # are part of the package itself.
        module=False,
        extraglobs=globs,
    ):
        runner.run(test)
    results = doctest.TestResults(runner.failures, runner.tries)
    try:
        assert results.failed == 0
    except AssertionError:
        print(f"Failing doctest in module {package}")
        raise
