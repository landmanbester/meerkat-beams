"""MeerKAT receiver bands: nominal passbands, and naming the band an observation used.

``BAND_FREQ_RANGES_HZ`` holds the nominal receiver passbands of the bands that
``cache.SUPPORTED_BANDS`` names. They identify a receiver from an observation's
frequencies. The range a beam product can evaluate is a separate fact, which
``BeamWizard.freq_range`` reports (design-decisions D19, D23).

This module needs only the standard library, so the lightweight install can
import it.
"""

import math
from collections.abc import Iterable

# Nominal receiver passbands in Hz, closed at both ends. S0-S4 are the five
# S-band tunings, each 875 MHz wide and offset by 218.75 MHz.
BAND_FREQ_RANGES_HZ: dict[str, tuple[float, float]] = {
    "U": (544e6, 1088e6),
    "L": (856e6, 1712e6),
    "S0": (1750e6, 2625e6),
    "S1": (1968.75e6, 2843.75e6),
    "S2": (2187.5e6, 3062.5e6),
    "S3": (2406.25e6, 3281.25e6),
    "S4": (2625e6, 3500e6),
}

# Receiver names that mean a band but are not its key.
_BAND_ALIASES = {"UHF": "U"}


def normalise_band_label(label: object) -> str | None:
    """Return the band a receiver label names, or None when it names none.

    Matching ignores case, surrounding space and a ``-band`` or ``band``
    suffix, and maps ``UHF`` to ``U``. Labels such as ``spw0`` or an empty
    string name no band. Measurement Sets store these labels as free text.
    """
    if label is None:
        return None
    text = str(label).strip().upper()
    for suffix in ("-BAND", " BAND", "BAND"):
        if text.endswith(suffix) and len(text) > len(suffix):
            text = text.removesuffix(suffix).strip()
            break
    text = _BAND_ALIASES.get(text, text)
    return text if text in BAND_FREQ_RANGES_HZ else None


def matching_bands(lo_hz: float, hi_hz: float) -> list[str]:
    """Return the bands whose nominal passband contains ``[lo_hz, hi_hz]``, in registry order."""
    return [band for band, (start, stop) in BAND_FREQ_RANGES_HZ.items() if start <= lo_hz and hi_hz <= stop]


def identify_band(
    lo_hz: float,
    hi_hz: float,
    *,
    labels: Iterable[object] = (),
    edge_widths: tuple[float, float] = (0.0, 0.0),
) -> str:
    """Name the band of a spectral window from its frequency extent and receiver labels.

    Pass the lowest and highest channel frequency of the whole spectral window,
    not of a frequency selection: a selection can fall inside the overlap of two
    bands. The band whose nominal passband contains the window wins.

    ``labels`` are receiver names recorded with the data, such as the spectral
    window and frequency group names. Labels that name a band must agree, and
    the named band must contain the window. A labelled window may sit where
    several bands overlap. Without a label such a window is ambiguous and
    raises.

    ``edge_widths`` are the absolute widths of the lowest and highest channels.
    A regrid can move an edge channel centre just outside its band. When no
    band (or not the labelled one) contains the window, each edge may move
    inwards by its own channel's width. A non-finite width allows nothing.

    Args:
        lo_hz: lowest channel frequency in Hz.
        hi_hz: highest channel frequency in Hz.
        labels: one receiver name as a string or an iterable of labels.
            Labels that name no band are ignored.
        edge_widths: the lowest and highest channels' widths in Hz.

    Returns:
        A key of ``BAND_FREQ_RANGES_HZ``.

    Raises:
        ValueError: if the frequencies are not finite or ``lo_hz > hi_hz``, if
            labels conflict, if the labelled band does not contain the window,
            or if no band or more than one band fits.
    """
    lo, hi = float(lo_hz), float(hi_hz)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"band identification needs finite channel frequencies, got {lo_hz!r} to {hi_hz!r} Hz")
    if lo > hi:
        raise ValueError(f"lowest frequency {lo:g} Hz exceeds highest {hi:g} Hz")
    if isinstance(labels, str):
        labels = (labels,)
    named = {band for band in map(normalise_band_label, labels) if band is not None}
    if len(named) > 1:
        raise ValueError(f"conflicting receiver labels {sorted(named)}")
    label = next(iter(named), None)

    span = f"{lo / 1e6:g}–{hi / 1e6:g} MHz"
    bands = matching_bands(lo, hi)
    if not bands or (label is not None and label not in bands):
        lo_slack, hi_slack = (abs(w) if math.isfinite(w) else 0.0 for w in map(float, edge_widths))
        bands = matching_bands(lo + lo_slack, hi - hi_slack)
    if label is not None:
        if label not in bands:
            start, stop = BAND_FREQ_RANGES_HZ[label]
            raise ValueError(
                f"the receiver label names {label}, whose band {start / 1e6:g}–{stop / 1e6:g} MHz "
                f"does not contain {span}"
            )
        return label
    if len(bands) == 1:
        return bands[0]
    raise ValueError(
        f"cannot identify one band for {span} (matching bands: {', '.join(bands) or 'none'}); "
        "a receiver label or an explicit band is needed"
    )
