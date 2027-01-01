from __future__ import annotations

__name__ = "biotite.sequence.graphics"
__author__ = "Patrick Kunzmann"
__all__ = ["plot_sequence_logo"]

from typing import Any
import numpy as np
from matplotlib.axes import Axes
from biotite.sequence.alphabet import LetterAlphabet
from biotite.sequence.graphics.colorschemes import ColorScheme, get_color_scheme
from biotite.sequence.profile import SequenceProfile
from biotite.typing import K, N, NDArray2
from biotite.visualize import plot_scaled_text


def plot_sequence_logo(
    axes: Axes,
    profile: SequenceProfile,
    scheme: str | ColorScheme | None = None,
    *,
    heights: NDArray2[N, K, np.floating | np.integer] | None = None,
    **kwargs: Any,
) -> None:
    """
    Create a sequence logo. :footcite:`Schneider1990`

    A sequence logo visualizes the positional composition and
    conservation of a profile encoded in the size of the letters.
    By default, each position displays all symbols that occur at this
    position stacked on each other, with their relative heights depicting
    their relative frequency.
    The height of such a stack depicts its conservation.
    It is the maximum possible Shannon entropy of the alphabet
    subtracted by the positional entropy.

    Parameters
    ----------
    axes : Axes
        The axes to draw the logo on.
    profile : SequenceProfile
        The logo is created based on this profile.
    scheme : str or ColorScheme, optional
        Either a valid built-in color scheme name
        (e.g. ``"flower"``, ``"clustalx"``, ``blossom``, etc.)
        or a :class:`ColorScheme`.
        The alphabet of the scheme must equal or extend the alphabet
        used by the `profile`.
        By default, the ``"flower"`` scheme is used.
    heights : ndarray, shape=(n,k), optional
        Finite letter heights in place of the information content.
        Rows correspond to positions and columns to symbols in the
        same order as in `profile.symbols`.
        Positive and negative values are stacked separately above and
        below zero, respectively. Letters of height zero are omitted.
    **kwargs
        Additional parameters for the :class:`matplotlib.font_manager.FontProperties`
        of the text or the created :class:`matplotlib.patches.PathPatch`.

    References
    ----------

    .. footbibliography::
    """
    alphabet = profile.alphabet
    if not isinstance(alphabet, LetterAlphabet):
        raise TypeError("The sequences' alphabet must be a letter alphabet")

    if scheme is None:
        colors = get_color_scheme("flower", alphabet)
    elif isinstance(scheme, str):
        colors = get_color_scheme(scheme, alphabet)
    elif isinstance(scheme, ColorScheme):
        colors = scheme.fit(alphabet)
    else:
        raise TypeError(
            "Expected a color scheme name or 'ColorScheme', "
            f"but got '{type(scheme).__name__}'"
        )

    # 'color' and 'size' properties are not passed on to text
    kwargs.pop("color", None)
    kwargs.pop("size", None)

    if heights is None:
        frequencies, entropies, max_entropy = _get_entropy(profile)
        stack_heights = np.maximum(max_entropy - entropies, 0)
        symbol_heights = stack_heights[:, np.newaxis] * frequencies
        y_min, y_max = 0.0, max_entropy
    else:
        symbol_heights = np.asarray(heights, dtype=float)
        if symbol_heights.shape != profile.symbols.shape:
            raise ValueError(f"Expected heights of shape {profile.symbols.shape}")
        if not np.isfinite(symbol_heights).all():
            raise ValueError("Letter heights must be finite")
        y_min = y_max = 0.0

    # Stack the smallest letters closest to zero on either side.
    for i, order in enumerate(np.argsort(np.abs(symbol_heights), axis=1)):
        bottom = top = 0.0
        for j in order:
            height = symbol_heights[i, j]
            if height > 0:
                start_height = top
                top += height
            elif height < 0:
                bottom += height
                start_height = bottom
            else:
                continue
            plot_scaled_text(
                axes,
                alphabet.decode(int(j)),
                i + 0.5,
                start_height,
                width=1,
                height=abs(height),
                color=colors[j],
                **kwargs,
            )
        y_min = min(y_min, bottom)
        y_max = max(y_max, top)

    axes.set_xlim(0.5, len(profile.symbols) + 0.5)
    # Avoid identical limits if all heights are zero.
    axes.set_ylim(y_min, y_max if y_max > y_min else 1)


def _get_entropy(
    profile: SequenceProfile,
) -> tuple[np.ndarray, np.ndarray, float]:
    freq = profile.symbols
    freq = freq / np.sum(freq, axis=1)[:, np.newaxis]
    # 0 * log2(0) = 0 -> Convert NaN to 0
    no_zeros = freq != 0
    pre_entropies = np.zeros(freq.shape)
    pre_entropies[no_zeros] = freq[no_zeros] * np.log2(freq[no_zeros])
    entropies = -np.sum(pre_entropies, axis=1)
    max_entropy = np.log2(len(profile.alphabet))
    return freq, entropies, max_entropy
