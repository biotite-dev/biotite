from pathlib import Path
import numpy as np
import pytest
import biotite.sequence as seq
import biotite.structure.alphabet as struc_alph


@pytest.mark.parametrize(
    "scheme_path",
    sorted((Path(seq.__file__).parent / "graphics" / "color_schemes").glob("*.json")),
    ids=lambda path: path.name,
)
def test_load(scheme_path):
    pytest.importorskip("matplotlib")
    from matplotlib.colors import to_rgb
    import biotite.sequence.graphics as graphics

    supported_alphabets = [
        seq.NucleotideSequence.alphabet_ambiguous,
        seq.ProteinSequence.alphabet_ambiguous,
        struc_alph.I3DSequence.alphabet,
        struc_alph.ProteinBlocksSequence.alphabet,
    ]

    test_scheme = graphics.ColorScheme.load(scheme_path)

    assert isinstance(test_scheme, graphics.ColorScheme)
    assert test_scheme.alphabet in supported_alphabets
    assert len(test_scheme.colors) == len(test_scheme.alphabet)
    for color in test_scheme.colors:
        if color is not None:
            # Should not raise error
            to_rgb(color)
    # The fitted scheme replaces undefined colors by the default
    fitted = test_scheme.fit(test_scheme.alphabet, default="black")
    assert len(fitted) == len(test_scheme.alphabet)
    assert None not in fitted


def test_color_scheme_fit():
    """
    Fitting a scheme to a smaller alphabet gives the colors of the
    respective symbols, while an incompatible alphabet is rejected.
    """
    pytest.importorskip("matplotlib")
    import biotite.sequence.graphics as graphics

    alphabet = seq.NucleotideSequence.alphabet_ambiguous
    scheme = graphics.ColorScheme(
        "test", alphabet, [f"C{i}" for i in range(len(alphabet))]
    )
    unamb_alphabet = seq.NucleotideSequence.alphabet_unambiguous
    assert scheme.fit(unamb_alphabet) == ["C0", "C1", "C2", "C3"]
    assert scheme.fit(alphabet) == scheme.colors
    with pytest.raises(ValueError):
        scheme.fit(seq.ProteinSequence.alphabet_ambiguous)
    with pytest.raises(ValueError):
        graphics.ColorScheme("test", alphabet, ["C0"])


@pytest.mark.parametrize(
    "heights, expected_limits, expected_spans",
    [
        # A conserved position contributes two bits, a uniform one none.
        (None, (0, 2), [(0, 2)]),
        (
            np.array([[1, -2, -1, 2], [0, 0, -4, 0]]),
            (-4, 3),
            [(-4, 0), (-3, -1), (-1, 0), (0, 1), (1, 3)],
        ),
        (np.zeros((2, 4)), (0, 1), []),
    ],
)
def test_sequence_logo(heights, expected_limits, expected_spans):
    """Check the vertical extents of the letters in default and signed logos."""
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure
    import biotite.sequence.graphics as graphics

    profile = seq.SequenceProfile(
        np.array([[1, 0, 0, 0], [1, 1, 1, 1]]),
        np.zeros(2, dtype=int),
        seq.NucleotideSequence.alphabet_unambiguous,
    )
    axes = Figure().subplots()
    graphics.plot_sequence_logo(axes, profile, heights=heights)
    assert axes.get_ylim() == expected_limits
    # Allow for the small offset of each glyph from its baseline.
    spans = sorted(tuple(p.get_path().get_extents().intervaly) for p in axes.patches)
    np.testing.assert_allclose(spans, expected_spans, atol=1e-4)
