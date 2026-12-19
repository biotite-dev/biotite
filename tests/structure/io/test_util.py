import numpy as np
import pytest
from biotite.structure.io.util import (
    convert_uint32_to_unicode,
    convert_unicode_to_uint32,
)


@pytest.mark.parametrize("order", ["<", ">"])
def test_unicode(order):
    """Check Unicode conversion against known code points in both byte orders."""
    strings = np.array(["A", "αβ"], dtype=order + "U2")
    codes = np.array([[65, 0], [945, 946]], dtype=order + "u4")
    np.testing.assert_array_equal(convert_unicode_to_uint32(strings), codes)
    np.testing.assert_array_equal(convert_uint32_to_unicode(codes), strings)
