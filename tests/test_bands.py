"""Hermetic tests for meerkat_beams.bands: the nominal passbands and band identification."""

import subprocess
import sys

import pytest

from meerkat_beams import cache
from meerkat_beams.bands import BAND_FREQ_RANGES_HZ, identify_band, matching_bands, normalise_band_label

MHZ = 1e6
L_WIDTH = 856e6 / 4096


@pytest.mark.unit
def test_every_supported_band_has_a_passband_and_no_other():
    assert tuple(BAND_FREQ_RANGES_HZ) == cache.SUPPORTED_BANDS


@pytest.mark.unit
def test_s_band_tunings_are_875_mhz_wide_and_218_75_mhz_apart():
    s_bands = [f"S{i}" for i in range(5)]
    for i, band in enumerate(s_bands):
        start, stop = BAND_FREQ_RANGES_HZ[band]
        assert start == 1750e6 + i * 218.75e6
        assert stop - start == 875e6


@pytest.mark.unit
@pytest.mark.parametrize(
    ("label", "want"),
    [
        ("L", "L"),
        ("l-band", "L"),
        (" L Band ", "L"),
        ("LBAND", "L"),
        ("UHF", "U"),
        ("uhf-band", "U"),
        ("u", "U"),
        ("s2", "S2"),
        ("S", None),
        ("spw0", None),
        ("", None),
        ("BAND", None),
        (None, None),
    ],
)
def test_normalise_band_label(label, want):
    assert normalise_band_label(label) == want


@pytest.mark.unit
def test_matching_bands_uses_closed_passbands_in_registry_order():
    assert matching_bands(2625e6, 2625e6) == ["S0", "S1", "S2", "S3", "S4"]
    assert matching_bands(950e6, 1000e6) == ["U", "L"]
    assert matching_bands(100e6, 200e6) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("lo", "hi", "labels", "want"),
    [
        # A full window identifies its band by frequency alone.
        (856, 1712 - 0.836, (), "L"),
        (544, 1050, (), "U"),
        (1750, 2624.146, (), "S0"),
        (1968.75, 2842.896, (), "S1"),
        (2187.5, 3061.646, (), "S2"),
        (2406.25, 3280.396, (), "S3"),
        (2625, 3499.146, (), "S4"),
        # Labels resolve overlaps.
        (950, 1000, ("UHF",), "U"),
        (950, 1000, ("L",), "L"),
        (2500, 2500, ("S2-band",), "S2"),
        (2900, 2900, ("S4",), "S4"),
        # A single string names one receiver. Individual letters in free text
        # must never disambiguate the U/L overlap.
        (2500, 2500, "S2-band", "S2"),
        (950, 1000, "unknown", "matching bands: U, L"),
        (950, 1000, "cal", "matching bands: U, L"),
        (2406.25, 3280, "S2", "names S2"),
        # Uninformative labels are ignored, and an agreeing pair is accepted.
        (950, 1000, ("spw0", "L-band", "L"), "L"),
        # Overlaps without a label, or windows wider than any band.
        (950, 1000, (), "matching bands: U, L"),
        (2500, 2500, (), "matching bands: S0, S1, S2, S3"),
        (2900, 2900, (), "matching bands: S2, S3, S4"),
        (1600, 2700, (), "matching bands: none"),
        # The labelled band must contain the window.
        (1400, 1400, ("U",), "names U, whose band 544–1088 MHz does not contain 1400–1400 MHz"),
        (950, 1000, ("UHF", "L"), r"conflicting receiver labels \['L', 'U'\]"),
    ],
)
def test_identify_band(lo, hi, labels, want):
    if want in BAND_FREQ_RANGES_HZ:
        assert identify_band(lo * MHZ, hi * MHZ, labels=labels) == want
    else:
        with pytest.raises(ValueError, match=want):
            identify_band(lo * MHZ, hi * MHZ, labels=labels)


@pytest.mark.unit
def test_s1_s2_s3_need_no_label_when_the_whole_window_is_given():
    # Earlier pfb-imaging releases refused these as receivers without a beam.
    assert identify_band(2000e6, 2800e6) == "S1"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("offset", "labels", "want"),
    [
        (-50e3, (), "L"),  # a Doppler regrid moves the low edge below 856 MHz
        (-50e3, ("L",), "L"),
        (-104.5e3, (), "L"),  # channel 0 centred half a channel below the edge
        (-300e3, (), None),  # more than one channel width out
    ],
)
def test_one_channel_width_of_tolerance_at_each_edge(offset, labels, want):
    lo, hi = 856e6 + offset, 856e6 + offset + 4095 * L_WIDTH
    if want is None:
        with pytest.raises(ValueError, match="cannot identify"):
            identify_band(lo, hi, labels=labels, edge_widths=(L_WIDTH, L_WIDTH))
    else:
        assert identify_band(lo, hi, labels=labels, edge_widths=(L_WIDTH, L_WIDTH)) == want


@pytest.mark.unit
@pytest.mark.parametrize(
    ("lo_width", "hi_width", "ok"),
    [(60e3, 160e3, True), (40e3, 160e3, False), (60e3, 100e3, False), (-60e3, -160e3, True)],
)
def test_each_edge_uses_its_own_width(lo_width, hi_width, ok):
    # 50 kHz below L at the bottom and 150 kHz above it at the top. Widths may
    # be signed, as a descending window records them.
    lo, hi = 855.95e6, 1712.15e6
    if ok:
        assert identify_band(lo, hi, edge_widths=(lo_width, hi_width)) == "L"
    else:
        with pytest.raises(ValueError, match="cannot identify"):
            identify_band(lo, hi, edge_widths=(lo_width, hi_width))


@pytest.mark.unit
def test_nominal_match_wins_over_the_tolerance():
    # Inside L only, a large edge width must not widen the candidates to U.
    assert identify_band(1000e6, 1200e6, edge_widths=(500e6, 500e6)) == "L"


@pytest.mark.unit
def test_non_finite_widths_allow_no_tolerance():
    with pytest.raises(ValueError, match="cannot identify"):
        identify_band(855.95e6, 1700e6, edge_widths=(float("nan"), float("inf")))


@pytest.mark.unit
@pytest.mark.parametrize(("lo", "hi"), [(float("nan"), 1e9), (1e9, float("inf")), (1.2e9, 1.1e9)])
def test_bad_frequencies_are_refused(lo, hi):
    with pytest.raises(ValueError, match="finite|exceeds"):
        identify_band(lo, hi)


@pytest.mark.unit
def test_bands_imports_without_the_scientific_stack():
    # The lightweight 3.10 install has no numpy; downstream band checks must still import.
    code = (
        "import sys\n"
        "for name in ('numpy', 'xarray', 'zarr', 'dask'):\n"
        "    sys.modules[name] = None\n"
        "import meerkat_beams.bands as b\n"
        "assert b.identify_band(9e8, 1.5e9) == 'L'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
