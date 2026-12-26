from types import SimpleNamespace

import numpy as np

from biotite.sequence.align.alignment import find_terminal_gaps


def test_gap_only_sequence():
    alignment = SimpleNamespace(trace=np.array([[0, -1], [1, -1]]))
    assert find_terminal_gaps(alignment) == (0, 0)
