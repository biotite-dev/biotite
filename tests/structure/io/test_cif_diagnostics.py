from io import StringIO
import pytest
from biotite.file import DeserializationError
from biotite.structure.io.pdbx import CIFFile


@pytest.mark.parametrize(
    "contents",
    ["_example_label one\n", "loop_\n_example_label\none\ntwo\n"],
)
def test_explain_non_pdbx_data_names(contents):
    cif = CIFFile.read(StringIO("data_example\n" + contents))
    with pytest.raises(
        DeserializationError, match=r"PDBx/mmCIF.*_example_label.*_category\.column"
    ):
        _ = cif.block


def test_read_pdbx_data_names():
    cif = CIFFile.read(StringIO("data_example\nloop_\n_example.label\none\ntwo\n"))
    assert cif.block["example"]["label"].as_array().tolist() == ["one", "two"]


def test_non_pdbx_block_preserves_typed_cause():
    text = (
        "data_valid\n_example.label one\n"
        "data_invalid\n_example.label two\n_example_units arbitrary\n"
    )
    cif = CIFFile.read(StringIO(text))
    with pytest.raises(
        DeserializationError, match=r"PDBx/mmCIF block 'invalid'.*_example_units"
    ) as error:
        _ = cif["invalid"]
    assert isinstance(error.value.__cause__, DeserializationError)
    assert "_category.column" in str(error.value.__cause__)
    assert cif["valid"]["example"]["label"].as_item() == "one"
