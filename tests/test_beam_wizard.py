"""
Unit tests for BeamWizard.

Hermetic: builds a synthetic BDS zarr + a minimal FITS image in tmp_path.
No external data, no env vars required.
"""

import warnings

import astropy.units as u
import numpy as np
import pytest
import xarray
from astropy.coordinates import SkyCoord
from astropy.time import Time
from scipy.ndimage import map_coordinates, spline_filter

from meerkat_beams.utils import BeamWizard
from tests._synthetic import (
    DEC0,
    DELTA,
    FREQS,
    I0,
    N_XY,
    RA0,
    build_synthetic_bds,
    build_synthetic_image,
)


@pytest.fixture(scope="module")
def bw(tmp_path_factory):
    """BeamWizard over a synthetic BDS + FITS image."""
    tmp = tmp_path_factory.mktemp("bw")
    build_synthetic_bds(tmp / "synthetic.bds.zarr")
    build_synthetic_image(tmp / "synthetic.fits")
    return BeamWizard(str(tmp / "synthetic.bds.zarr"), str(tmp / "synthetic.fits"))


@pytest.fixture
def times():
    """5 samples spanning one hour — enough to exercise parallactic-angle rotation."""
    return Time("2024-01-01T00:00:00") + np.linspace(0, 1, 5) * u.hour


# ---------------------------------------------------------------------------
# _get_prefilter + interpolate_beam
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_prefilter_is_cached(bw):
    bw._prefilters.clear()
    a = bw._get_prefilter("nstokes", "I", "I")
    b = bw._get_prefilter("nstokes", "I", "I")
    assert a is b
    assert len(bw._prefilters) == 1
    c = bw._get_prefilter("nstokes", "Q", "Q")
    assert c is not a
    assert len(bw._prefilters) == 2


@pytest.mark.unit
def test_prefilter_cached_dtype_is_float32(bw):
    """_get_prefilter must mirror input dtype (float32), not silently widen to float64."""
    arr = bw._get_prefilter("nstokes", "I", "I")
    assert arr.dtype == np.float32, f"prefilter widened to {arr.dtype}"


@pytest.mark.unit
def test_prefilter_complex_var_is_complex64_without_warning(bw):
    """A complex BDS var (nmueller) must prefilter to complex64 directly.

    The output dtype must be derived from the variable, not hardcoded float32
    and left to scipy's implicit complex promotion (which emits a UserWarning
    and is version-dependent).
    """
    bw._prefilters.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning (e.g. scipy promotion) fails the test
        arr = bw._get_prefilter("nmueller", "U", "V")
    assert arr.dtype == np.complex64, f"complex prefilter has dtype {arr.dtype}"
    # Real vars must still prefilter to float32 (memory-saving contract).
    real_arr = bw._get_prefilter("nstokes", "I", "I")
    assert real_arr.dtype == np.float32


@pytest.mark.unit
def test_on_axis_normalised_beam_is_one(bw):
    """At the BDS centre, the normalised beam equals 1 across all frequencies."""
    xpyp = np.array([[float(bw.bds.attrs["x0"])], [float(bw.bds.attrs["y0"])]])
    vals = bw.interpolate_beam(xpyp, FREQS, var="nstokes", i="I", j="I")
    assert vals.shape == (len(FREQS), 1)
    np.testing.assert_allclose(vals[:, 0], 1.0, atol=1e-5)


@pytest.mark.unit
def test_integer_pixel_matches_raw(bw):
    """At integer (x, y) pixels, interpolation returns the raw array values."""
    xi = np.array([I0 - 2, I0, I0 + 3], dtype=float)
    yi = np.array([I0 + 1, I0, I0 - 4], dtype=float)
    xpyp = np.array([xi, yi])
    vals = bw.interpolate_beam(xpyp, FREQS[:1], var="nstokes", i="I", j="I")
    raw = bw.bds["nstokes"].sel(stokes_i="I", stokes_j="I").values
    expected = raw[0, yi.astype(int), xi.astype(int)]
    np.testing.assert_allclose(vals[0], expected, atol=1e-5)


@pytest.mark.unit
def test_subpixel_matches_direct_scipy(bw):
    """Sub-pixel interpolation matches a direct scipy call with prefilter=False.

    Pins the prefilter=False fix: flipping it back to True would double-filter
    and fail this test.
    """
    xp = np.array([I0 + 0.37, I0 - 1.8, I0 + 2.42])
    yp = np.array([I0 - 0.91, I0 + 0.5, I0 - 3.13])
    xpyp = np.array([xp, yp])

    freq_subset = FREQS[:2]
    vals = bw.interpolate_beam(xpyp, freq_subset, var="nstokes", i="I", j="I")

    raw = bw.bds["nstokes"].sel(stokes_i="I", stokes_j="I").values
    # Match the production prefilter dtype (float32) so the comparison reflects the
    # same precision as the cached prefilter in BeamWizard.
    filtered = spline_filter(raw, output=np.float32)
    freq_idx = bw.freq_to_index(freq_subset)
    fx = np.meshgrid(freq_idx, xp, indexing="ij")
    fy = np.meshgrid(freq_idx, yp, indexing="ij")
    coords = np.vstack([fy] + [fx[1:]])
    expected = map_coordinates(filtered, coords, prefilter=False)

    np.testing.assert_allclose(vals, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.unit
def test_out_of_range_xy_returns_zero(bw):
    """Coords outside the X/Y cube return 0 (pins current cval=0.0 behaviour)."""
    xpyp = np.array([[-5.0, N_XY + 10.0], [-5.0, N_XY + 10.0]])
    vals = bw.interpolate_beam(xpyp, FREQS[:1], var="nstokes", i="I", j="I")
    np.testing.assert_array_equal(vals[0], 0.0)


@pytest.mark.unit
def test_out_of_range_freq_raises(bw):
    """A frequency outside the BDS freq range raises ValueError."""
    xpyp = np.array([[float(I0)], [float(I0)]])
    bad_freq = np.array([FREQS[0] - 1.0e8])
    with pytest.raises(ValueError):
        bw.interpolate_beam(xpyp, bad_freq, var="nstokes", i="I", j="I")


@pytest.mark.unit
def test_interpolate_beam_complex_var_preserves_imaginary(bw):
    """interpolate_beam on a complex var (nmueller) returns complex values with
    the imaginary part intact, matching the raw BDS at integer pixels."""
    xi = np.array([I0 + 1, I0 + 3], dtype=float)
    yi = np.array([I0, I0 - 2], dtype=float)
    xpyp = np.array([xi, yi])
    vals = bw.interpolate_beam(xpyp, FREQS[:1], var="nmueller", i="U", j="V")
    assert np.iscomplexobj(vals), f"complex var returned real dtype {vals.dtype}"
    raw = bw.bds["nmueller"].sel(stokes_i="U", stokes_j="V").values
    expected = raw[0, yi.astype(int), xi.astype(int)]
    np.testing.assert_allclose(vals[0], expected, atol=1e-5)
    assert np.any(np.abs(vals.imag) > 1e-6), "imaginary part was lost"


# ---------------------------------------------------------------------------
# get_source_coordinates, get_time_variable_beamgain,
# get_rotation_averaged_beam, get_time_freq_beam
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_source_coordinates_at_pointing_centre(bw, times):
    """Source at the field centre → xpyp equals (x0, y0) and sep = 0."""
    xpyp, seps, _ = bw.get_source_coordinates(bw.pointing_centre, times=times)
    assert xpyp.shape == (2, len(times))
    np.testing.assert_allclose(xpyp[0], bw.bds.attrs["x0"], atol=1e-6)
    np.testing.assert_allclose(xpyp[1], bw.bds.attrs["y0"], atol=1e-6)
    np.testing.assert_allclose(seps.deg, 0.0, atol=1e-6)


@pytest.mark.unit
def test_time_variable_beamgain_at_centre(bw, times):
    """Normalised beam gain at field centre is 1 at every time/frequency."""
    vals = bw.get_time_variable_beamgain(bw.pointing_centre, times=times, var="nstokes", i="I", j="I")
    assert vals.shape == (len(FREQS), len(times))
    np.testing.assert_allclose(vals, 1.0, atol=1e-5)


@pytest.mark.unit
def test_rotation_averaged_beam_on_axis(bw, times):
    """At (l=0, m=0) the rotated track collapses to the centre pixel → mean=1, var=0."""
    l = np.array([0.0])
    m = np.array([0.0])
    mean, var = bw.get_rotation_averaged_beam(
        l=l,
        m=m,
        times=times,
        freq=FREQS,
        time_stepping=1,
        pixel_stepping=1,
        var="nstokes",
        i="I",
        j="I",
        verbose=0,
    )
    # len(freq) > 1 and spi is None → (NFREQ, NL, NM)
    assert mean.shape == (len(FREQS), 1, 1)
    assert var.shape == (len(FREQS), 1, 1)
    np.testing.assert_allclose(mean, 1.0, atol=1e-5)
    np.testing.assert_allclose(var, 0.0, atol=1e-10)


@pytest.mark.unit
def test_rotation_averaged_beam_complex_var(bw, times):
    """Rotation-averaging a complex var (nmueller) must return a complex mean
    and a real, non-negative variance (E[|b|^2] - |E[b]|^2), not crash on a
    float accumulator."""
    mean, var = bw.get_rotation_averaged_beam(
        l=np.array([2 * DELTA]),
        m=np.array([0.0]),
        times=times,
        freq=FREQS,
        time_stepping=1,
        pixel_stepping=1,
        var="nmueller",
        i="U",
        j="V",
        verbose=0,
    )
    assert mean.shape == (len(FREQS), 1, 1)
    assert var.shape == (len(FREQS), 1, 1)
    assert np.iscomplexobj(mean), "complex var must yield a complex mean"
    assert not np.iscomplexobj(var), "variance of a complex beam must be real"
    assert np.all(var >= -1e-9), "variance must be non-negative"
    # The synthetic (U,V) element is purely imaginary, so the rotation average
    # carries a nonzero imaginary part and ~zero real part.
    assert np.any(np.abs(mean.imag) > 1e-9), "imaginary part lost in the average"
    np.testing.assert_allclose(mean.real, 0.0, atol=1e-6)


@pytest.mark.unit
def test_rotation_averaged_beam_spi_collapses_freq(bw, times):
    """With spi set, the frequency axis collapses and output is 2D."""
    l = np.array([0.0])
    m = np.array([0.0])
    mean, var = bw.get_rotation_averaged_beam(
        l=l,
        m=m,
        times=times,
        freq=FREQS,
        spi=-0.7,
        time_stepping=1,
        pixel_stepping=1,
        var="nstokes",
        i="I",
        j="I",
        verbose=0,
    )
    assert mean.shape == (1, 1)
    assert var.shape == (1, 1)
    np.testing.assert_allclose(mean, 1.0, atol=1e-5)


@pytest.mark.unit
def test_time_freq_beam_writes_zarr(bw, times, tmp_path):
    """get_time_freq_beam writes a zarr with declared dims/shape/coords."""
    out = tmp_path / "tfbeam.zarr"
    l_grid = np.array([-DELTA, 0.0, DELTA])
    m_grid = np.array([-DELTA, 0.0, DELTA])
    bw.get_time_freq_beam(
        filename=str(out),
        var_name="BEAM",
        dim_names=("time", "frequency", "polarization", "l", "m"),
        l=l_grid,
        m=m_grid,
        times=times,
        freq=FREQS[:2],
        pixel_stepping=1,
        time_stepping=1,
        ij_list=[("I", "I")],
        var="nstokes",
        verbose=0,
    )
    # fill_value=None on the zarr means default open_zarr no longer masks
    # genuine zeros as NaN; no mask_and_scale=False workaround required.
    ds = xarray.open_zarr(str(out))
    assert ds["BEAM"].dims == ("time", "frequency", "polarization", "l", "m")
    assert ds["BEAM"].shape == (len(times), 2, 1, 3, 3)
    np.testing.assert_allclose(ds.coords["frequency"].values, FREQS[:2])
    np.testing.assert_allclose(ds.coords["l"].values, l_grid)
    np.testing.assert_allclose(ds.coords["m"].values, m_grid)
    # at (l=0, m=0) the rotated track collapses to the centre pixel → 1.0 everywhere
    np.testing.assert_allclose(ds["BEAM"].isel(l=1, m=1, polarization=0).values, 1.0, atol=1e-5)


@pytest.mark.unit
def test_time_freq_beam_open_default_keeps_real_zeros(bw, times, tmp_path):
    """Regression: rendered zarr must round-trip 0.0 coords/values as real zeros.

    With fill_value=0 + xarray.open_zarr's default mask_and_scale=True, genuine
    zeros (e.g. l=0.0 coord) come back as NaN.
    """
    out = tmp_path / "tfbeam_default_open.zarr"
    l_grid = np.array([-DELTA, 0.0, DELTA])
    m_grid = np.array([-DELTA, 0.0, DELTA])
    bw.get_time_freq_beam(
        filename=str(out),
        var_name="BEAM",
        dim_names=("time", "frequency", "polarization", "l", "m"),
        l=l_grid,
        m=m_grid,
        times=times,
        freq=FREQS[:2],
        pixel_stepping=1,
        time_stepping=1,
        ij_list=[("I", "I")],
        var="nstokes",
        verbose=0,
    )
    ds = xarray.open_zarr(str(out))  # default mask_and_scale=True
    assert not np.isnan(ds.coords["l"].values).any(), "l coord 0.0 masked as NaN"
    assert not np.isnan(ds.coords["m"].values).any(), "m coord 0.0 masked as NaN"
    np.testing.assert_allclose(ds.coords["l"].values, l_grid)
    np.testing.assert_allclose(ds.coords["m"].values, m_grid)


@pytest.mark.unit
def test_time_freq_beam_complex_var_preserves_imaginary(bw, times, tmp_path):
    """Rendering a complex var (nmueller) must write a complex64 store with the
    imaginary part intact, not silently cast to float32.

    Also exercises the Jones/coherency rendering path that previously dropped
    the imaginary part via an unconditional .astype(float32).
    """
    out = tmp_path / "tfbeam_complex.zarr"
    # Off-axis l/m so the synthetic cross-hand term (imaginary, zero on-axis) is
    # nonzero somewhere on the grid.
    l_grid = np.array([-2 * DELTA, 0.0, 2 * DELTA])
    m_grid = np.array([-2 * DELTA, 0.0, 2 * DELTA])
    bw.get_time_freq_beam(
        filename=str(out),
        var_name="BEAM",
        dim_names=("time", "frequency", "polarization", "l", "m"),
        l=l_grid,
        m=m_grid,
        times=times,
        freq=FREQS[:2],
        pixel_stepping=1,
        time_stepping=1,
        ij_list=[("U", "V")],
        var="nmueller",
        verbose=0,
    )
    ds = xarray.open_zarr(str(out))
    assert np.iscomplexobj(ds["BEAM"].values), f"rendered store dtype {ds['BEAM'].dtype} is not complex"
    assert np.any(np.abs(ds["BEAM"].values.imag) > 1e-6), "imaginary part dropped during rendering"


@pytest.mark.unit
def test_time_freq_beam_complex_var_upsamples(bw, times, tmp_path):
    """The pixel_stepping>1 upsample branch must also keep complex dtype + imaginary."""
    out = tmp_path / "tfbeam_complex_px.zarr"
    n = 5
    grid = np.linspace(-2 * DELTA, 2 * DELTA, n)
    bw.get_time_freq_beam(
        filename=str(out),
        var_name="BEAM",
        dim_names=("time", "frequency", "polarization", "l", "m"),
        l=grid,
        m=grid,
        times=times,
        freq=FREQS[:2],
        pixel_stepping=2,
        time_stepping=1,
        ij_list=[("U", "V")],
        var="nmueller",
        verbose=0,
    )
    ds = xarray.open_zarr(str(out))
    assert ds["BEAM"].shape == (len(times), 2, 1, n, n)
    assert np.iscomplexobj(ds["BEAM"].values)
    assert np.any(np.abs(ds["BEAM"].values.imag) > 1e-6), "imaginary part lost during upsampling"


@pytest.mark.unit
def test_time_freq_beam_multi_ij(bw, times, tmp_path):
    """ij_list with more than one element must produce a wider polarization axis."""
    out = tmp_path / "tfbeam_multi_ij.zarr"
    l_grid = np.array([-DELTA, 0.0, DELTA])
    m_grid = np.array([-DELTA, 0.0, DELTA])
    bw.get_time_freq_beam(
        filename=str(out),
        var_name="BEAM",
        dim_names=("time", "frequency", "polarization", "l", "m"),
        l=l_grid,
        m=m_grid,
        times=times,
        freq=FREQS[:2],
        pixel_stepping=1,
        time_stepping=1,
        ij_list=[("I", "I"), ("Q", "Q")],
        var="nstokes",
        verbose=0,
    )
    ds = xarray.open_zarr(str(out))
    assert ds["BEAM"].sizes["polarization"] == 2
    assert list(ds.coords["polarization"].values) == ["II", "QQ"]
    np.testing.assert_allclose(ds["BEAM"].isel(l=1, m=1).values, 1.0, atol=1e-5)


@pytest.mark.unit
def test_time_freq_beam_pixel_stepping_upsamples(bw, times, tmp_path):
    """pixel_stepping > 1 must still produce the requested l/m grid shape."""
    out = tmp_path / "tfbeam_pxstep.zarr"
    n = 5
    grid = np.linspace(-2 * DELTA, 2 * DELTA, n)
    bw.get_time_freq_beam(
        filename=str(out),
        var_name="BEAM",
        dim_names=("time", "frequency", "polarization", "l", "m"),
        l=grid,
        m=grid,
        times=times,
        freq=FREQS[:2],
        pixel_stepping=2,
        time_stepping=1,
        ij_list=[("I", "I")],
        var="nstokes",
        verbose=0,
    )
    ds = xarray.open_zarr(str(out))
    assert ds["BEAM"].shape == (len(times), 2, 1, n, n)
    # Centre value remains the on-axis 1.0 even under upsampling.
    mid = n // 2
    np.testing.assert_allclose(ds["BEAM"].isel(l=mid, m=mid, polarization=0).values, 1.0, atol=1e-4)


@pytest.mark.unit
def test_beam_wizard_requires_one_of_bds_or_band(tmp_path):
    with pytest.raises(ValueError, match="exactly one of bds_name or band"):
        BeamWizard(image_name=str(tmp_path / "x.fits"))


@pytest.mark.unit
def test_beam_wizard_rejects_both_bds_and_band(tmp_path):
    with pytest.raises(ValueError, match="exactly one of bds_name or band"):
        BeamWizard(bds_name="some.bds.zarr", image_name=str(tmp_path / "x.fits"), band="U")


@pytest.fixture
def no_image_paths(tmp_path):
    """Synthetic BDS + FITS on disk; returns (bds_path, fits_path) as strings."""
    bds = tmp_path / "synthetic.bds.zarr"
    img = tmp_path / "synthetic.fits"
    build_synthetic_bds(bds)
    build_synthetic_image(img)
    return str(bds), str(img)


@pytest.mark.unit
def test_construct_without_image(no_image_paths):
    """A BDS-only wizard constructs and supports BDS-only interpolation."""
    bds, _ = no_image_paths
    bw = BeamWizard(bds_name=bds)
    xpyp = np.array([[float(bw.bds.attrs["x0"])], [float(bw.bds.attrs["y0"])]])
    vals = bw.interpolate_beam(xpyp, FREQS, var="nstokes", i="I", j="I")
    np.testing.assert_allclose(vals[:, 0], 1.0, atol=1e-5)


@pytest.mark.unit
def test_no_image_attrs_raise(no_image_paths):
    """Image-derived attrs raise a clear RuntimeError; times is None."""
    bds, _ = no_image_paths
    bw = BeamWizard(bds_name=bds)
    for attr in ("pointing_centre", "phase_centre", "wcs", "l_grid", "m_grid"):
        with pytest.raises(RuntimeError, match="without an image"):
            getattr(bw, attr)
    assert bw.times is None


@pytest.mark.unit
def test_no_image_get_source_coordinates_raises(no_image_paths, times):
    """get_source_coordinates needs a pointing centre; without one it raises RuntimeError."""
    bds, _ = no_image_paths
    bw = BeamWizard(bds_name=bds)
    src = SkyCoord(RA0, DEC0, unit="deg", frame="icrs")
    with pytest.raises(RuntimeError, match="without an image"):
        bw.get_source_coordinates(src, times=times)


@pytest.mark.unit
def test_set_pointing_centre_unblocks_source_coordinates(no_image_paths, times):
    """After set_pointing_centre, get_source_coordinates works without an image;
    the l/m grid stays unavailable."""
    bds, _ = no_image_paths
    bw = BeamWizard(bds_name=bds)
    centre = SkyCoord(RA0, DEC0, unit="deg", frame="icrs")
    bw.set_pointing_centre(centre)
    xpyp, seps, _ = bw.get_source_coordinates(centre, times=times)
    assert xpyp.shape == (2, len(times))
    np.testing.assert_allclose(xpyp[0], bw.bds.attrs["x0"], atol=1e-6)
    np.testing.assert_allclose(xpyp[1], bw.bds.attrs["y0"], atol=1e-6)
    np.testing.assert_allclose(seps.deg, 0.0, atol=1e-6)
    with pytest.raises(RuntimeError, match="without an image"):
        bw.l_grid


@pytest.mark.unit
def test_attach_image_unblocks_grid_methods(no_image_paths, times):
    """attach_image populates centre/l_grid/m_grid and unblocks grid-default methods."""
    bds, img = no_image_paths
    bw = BeamWizard(bds_name=bds)
    bw.attach_image(img)
    assert bw.l_grid is not None and bw.m_grid is not None
    xpyp, seps, _ = bw.get_source_coordinates(bw.pointing_centre, times=times)
    np.testing.assert_allclose(xpyp[0], bw.bds.attrs["x0"], atol=1e-6)
    np.testing.assert_allclose(seps.deg, 0.0, atol=1e-6)


@pytest.mark.unit
def test_beam_wizard_band_routes_through_cache(tmp_path, monkeypatch):
    """band='U' must call ensure_band_bds and feed the result to the existing init."""
    from meerkat_beams import cache

    monkeypatch.setenv("MBEAMS_CACHE_DIR", str(tmp_path))

    fake_bds = tmp_path / "fake.bds.zarr"
    fake_image = tmp_path / "synthetic.fits"
    build_synthetic_bds(fake_bds)
    build_synthetic_image(fake_image)

    calls = []

    def stub_ensure(band):
        calls.append(band)
        return str(fake_bds)

    monkeypatch.setattr(cache, "ensure_band_bds", stub_ensure)
    bw = BeamWizard(image_name=str(fake_image), band="U")
    assert calls == ["U"]
    assert bw.bds is not None


@pytest.mark.unit
def test_fits_branch_sets_times_none_raises_runtimeerror(bw):
    """FITS-image branch must set self.times (plural).

    Pins the fix for the time/times typo: get_source_coordinates called
    without explicit times should raise the documented RuntimeError, not
    an AttributeError from self.times missing on the FITS branch.
    """
    assert bw.times is None
    with pytest.raises(RuntimeError, match="explicit times must be supplied"):
        bw.get_source_coordinates(bw.pointing_centre)


@pytest.mark.unit
def test_enrich_bds_xradio_writes_xradio_schema(bw, times, tmp_path):
    """enrich_bds_xradio must convert l/m to radians, set pol labels, and add direction attrs."""
    from meerkat_beams.utils import enrich_bds_xradio

    out = tmp_path / "enriched.zarr"
    l_deg = np.array([-DELTA, 0.0, DELTA])
    m_deg = np.array([-DELTA, 0.0, DELTA])
    bw.get_time_freq_beam(
        filename=str(out),
        var_name="SKY",
        dim_names=("time", "frequency", "polarization", "l", "m"),
        l=l_deg,
        m=m_deg,
        times=times,
        freq=FREQS[:2],
        pixel_stepping=1,
        time_stepping=1,
        ij_list=[("I", "I")],
        var="nstokes",
        verbose=0,
    )

    enrich_bds_xradio(str(out), bw, "SKY", ["I"])

    ds = xarray.open_zarr(str(out))
    np.testing.assert_allclose(ds.coords["l"].values, np.deg2rad(l_deg), atol=1e-12)
    np.testing.assert_allclose(ds.coords["m"].values, np.deg2rad(m_deg), atol=1e-12)
    assert list(ds.coords["polarization"].values) == ["I"]

    direction = ds.attrs.get("direction")
    assert isinstance(direction, dict)
    assert direction.get("projection") == "SIN"
    assert "reference" in direction


@pytest.mark.unit
def test_time_freq_beam_rejects_non_canonical_dim_names(bw, times, tmp_path):
    """dim_names must be the canonical xradio order; permutation must raise.

    The data layout is always canonical (time, freq, ij, x, y). Until real
    permutation is implemented, non-canonical dim_names would silently produce
    a zarr whose dim labels don't describe its data, so the function rejects
    them.
    """
    out = tmp_path / "tfbeam_perm.zarr"
    l_grid = np.array([-DELTA, 0.0, DELTA])
    m_grid = np.array([-DELTA, 0.0, DELTA])
    with pytest.raises(ValueError, match="canonical xradio order"):
        bw.get_time_freq_beam(
            filename=str(out),
            var_name="BEAM",
            dim_names=("frequency", "time", "polarization", "l", "m"),
            l=l_grid,
            m=m_grid,
            times=times,
            freq=FREQS[:2],
            pixel_stepping=1,
            time_stepping=1,
            ij_list=[("I", "I")],
            var="nstokes",
            verbose=0,
        )


@pytest.mark.integration
def test_beam_wizard_band_l_end_to_end(tmp_path):
    """End-to-end: BeamWizard(band='L', ...) opens a real cached BDS.

    Skipped when MBEAMS_OFFLINE=1 (air-gapped CI). Reuses whatever the
    cache already contains; populates it via ensure_band_bds if needed.
    """
    import os

    if os.environ.get("MBEAMS_OFFLINE") == "1":
        pytest.skip("MBEAMS_OFFLINE=1 set")

    fits_path = tmp_path / "synthetic.fits"
    build_synthetic_image(fits_path)
    bw = BeamWizard(image_name=str(fits_path), band="L")
    assert "FREQ" in bw.bds.coords
    assert bw.bds.attrs["dx"] > 0


# ---------------------------------------------------------------------------
# _resolve_freqs
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_resolve_freqs_defaults_to_bds_freqs(bw):
    freq, weights = bw._resolve_freqs()
    np.testing.assert_array_equal(freq, FREQS)
    assert weights is None


@pytest.mark.unit
def test_resolve_freqs_num_freq_linspace(bw):
    freq, weights = bw._resolve_freqs(num_freq=7)
    assert freq.shape == (7,)
    np.testing.assert_allclose(freq[0], FREQS[0])
    np.testing.assert_allclose(freq[-1], FREQS[-1])
    assert weights is None


@pytest.mark.unit
def test_resolve_freqs_both_args_raises(bw):
    with pytest.raises(ValueError, match="mutually exclusive"):
        bw._resolve_freqs(freq=FREQS, num_freq=4)


@pytest.mark.unit
def test_resolve_freqs_spi_weights_sum_to_one(bw):
    freq, weights = bw._resolve_freqs(spi=-0.7)
    assert weights is not None
    assert weights.shape == freq.shape
    np.testing.assert_allclose(weights.sum(), 1.0, atol=1e-12)
    # Negative spi means lower frequencies should carry more weight.
    assert weights[0] > weights[-1]


@pytest.mark.unit
def test_time_variable_beamgain_spi_collapses_freq(bw, times):
    """spi != None must collapse the frequency axis (single weighted average per time).

    Pins the documented shape contract: with spi=None the return is
    (NFREQ, NTIME); with spi set the frequency axis is collapsed into a
    weighted average so the return is (NTIME,).
    """
    from astropy.coordinates import SkyCoord

    coord = SkyCoord(ra=RA0 * u.deg, dec=DEC0 * u.deg, frame="icrs")
    spi_none = bw.get_time_variable_beamgain(coord, times=times, freq=FREQS[:3], spi=None)
    spi_set = bw.get_time_variable_beamgain(coord, times=times, freq=FREQS[:3], spi=-0.7)

    # spi=None preserves the freq axis (NFREQ, NTIME); spi=-0.7 collapses it (NTIME,).
    assert spi_none.shape == (3, len(times))
    assert spi_set.shape == (len(times),)
    assert spi_set.ndim == spi_none.ndim - 1


@pytest.mark.unit
def test_rotation_averaged_beam_1d_lm_returns_y_x_order(bw, times):
    """1D l (NX) and m (NY) inputs produce (Y, X)-ordered maps — FITS convention.

    Output shape is (NY, NX) (or (NFREQ, NY, NX)), never (NX, NY).
    """
    l = np.linspace(-DELTA, DELTA, 3)  # NX = 3
    m = np.linspace(-DELTA, DELTA, 5)  # NY = 5

    mean, var = bw.get_rotation_averaged_beam(
        l=l,
        m=m,
        times=times,
        freq=FREQS[:1],
        pixel_stepping=1,
        time_stepping=1,
        verbose=0,
    )
    assert mean.shape == (5, 3)
    assert var.shape == (5, 3)

    mean_f, var_f = bw.get_rotation_averaged_beam(
        l=l,
        m=m,
        times=times,
        freq=FREQS,
        pixel_stepping=1,
        time_stepping=1,
        verbose=0,
    )
    assert mean_f.shape == (len(FREQS), 5, 3)
    assert var_f.shape == (len(FREQS), 5, 3)


@pytest.mark.unit
def test_rotation_averaged_beam_map_indexes_as_y_x(bw, times):
    """mean[y_idx, x_idx] equals the single-point evaluation at (l[x_idx], m[y_idx]).

    Uses the x-ramp nmueller (U, V) element so a transposed map would place
    the wrong values at off-diagonal grid points.
    """
    l = np.array([0.0, 2 * DELTA])  # NX = 2
    m = np.array([-2 * DELTA, 0.0, 2 * DELTA])  # NY = 3
    kwargs = dict(
        times=times,
        freq=FREQS[:1],
        pixel_stepping=1,
        time_stepping=1,
        var="nmueller",
        i="U",
        j="V",
        verbose=0,
    )

    full_mean, _ = bw.get_rotation_averaged_beam(l=l, m=m, **kwargs)
    assert full_mean.shape == (3, 2)
    for yi in range(len(m)):
        for xj in range(len(l)):
            point_mean, _ = bw.get_rotation_averaged_beam(l=l[xj : xj + 1], m=m[yi : yi + 1], **kwargs)
            np.testing.assert_allclose(full_mean[yi, xj], point_mean[0, 0], atol=1e-6)


@pytest.mark.unit
def test_rotation_averaged_beam_2d_lm(bw, times):
    """2D l/m grids must propagate to a matching 2D output."""
    l = np.linspace(-DELTA, DELTA, 3)[None, :].repeat(5, axis=0)
    m = np.linspace(-DELTA, DELTA, 5)[:, None].repeat(3, axis=1)
    assert l.shape == m.shape == (5, 3)

    mean, var = bw.get_rotation_averaged_beam(
        l=l,
        m=m,
        times=times,
        freq=FREQS[:1],
        pixel_stepping=1,
        time_stepping=1,
    )
    assert mean.shape == (5, 3)
    assert var.shape == (5, 3)


@pytest.mark.unit
def test_rotation_averaged_beam_mismatched_2d_raises(bw, times):
    """Mismatched 2D l/m shapes must raise ValueError."""
    l = np.zeros((4, 3))
    m = np.zeros((4, 4))
    with pytest.raises(ValueError):
        bw.get_rotation_averaged_beam(
            l=l,
            m=m,
            times=times,
            freq=FREQS[:1],
            pixel_stepping=1,
            time_stepping=1,
        )


def _grid_average(bw, times, **kwargs):
    """A non-square, off-centre grid with more pixels than threads, so chunking matters."""
    args = dict(
        l=np.linspace(-3 * DELTA, 2 * DELTA, 9),
        m=np.linspace(-2 * DELTA, 3 * DELTA, 7),
        times=times,
        freq=FREQS,
        time_stepping=1,
        pixel_stepping=1,
        verbose=0,
    )
    args.update(kwargs)
    return bw.get_rotation_averaged_beam(**args)


@pytest.mark.unit
@pytest.mark.parametrize("nthreads", [2, 4, 100])
def test_rotation_averaged_beam_threads_are_bitwise_identical(bw, times, nthreads):
    """Each pixel's sum over angles is independent of the chunking, so threading
    must not change a single bit -- including more threads than pixels."""
    mean1, var1 = _grid_average(bw, times)
    mean, var = _grid_average(bw, times, nthreads=nthreads)
    assert np.array_equal(mean, mean1)
    assert np.array_equal(var, var1)


@pytest.mark.unit
def test_rotation_averaged_beam_threads_respect_chunk_size(bw, times):
    """A chunk_size smaller than pixels/nthreads is still honoured."""
    mean1, _ = _grid_average(bw, times)
    mean, _ = _grid_average(bw, times, nthreads=2, chunk_size=5)
    assert np.array_equal(mean, mean1)


@pytest.mark.unit
def test_pa_tolerance_weights_merged_angles_by_count(bw, times):
    """Repeated times collapse into one merged angle with weight equal to the
    repeat count, so the merged average equals the unmerged one."""
    repeated = Time([times[0]] * 3 + [times[-1]])
    mean1, var1 = _grid_average(bw, repeated)
    mean, var = _grid_average(bw, repeated, pa_tolerance=1e-6)
    np.testing.assert_allclose(mean, mean1, rtol=0, atol=1e-12)
    # the unmerged path squares in the beam's float32 (kept bitwise as before),
    # a merged group in float64, so the variance agrees to float32 precision
    np.testing.assert_allclose(var, var1, rtol=0, atol=1e-7)


def _count_evaluations(bw, monkeypatch):
    """Count interpolate_beam calls: one per (merged) angle per chunk."""
    calls = []
    real = bw.interpolate_beam

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(bw, "interpolate_beam", counting)
    return calls


@pytest.mark.unit
def test_pa_tolerance_merges_to_the_mean_angle(bw, times, monkeypatch):
    """The widest tolerance merges the track into at most two groups (bins centred on
    0, 180 and 360 deg), each evaluated at its mean angle: close to the unmerged
    average (the first-order error cancels), not equal."""
    mean1, _ = _grid_average(bw, times)
    calls = _count_evaluations(bw, monkeypatch)
    mean, _ = _grid_average(bw, times, pa_tolerance=180.0)
    assert 1 <= len(calls) <= 2 < len(times), "the angles were not merged"
    assert not np.array_equal(mean, mean1)
    np.testing.assert_allclose(mean, mean1, rtol=0, atol=1e-3)


@pytest.mark.unit
def test_pa_tolerance_evaluates_each_group_once(bw, times, monkeypatch):
    repeated = Time([times[0]] * 3 + [times[-1]])
    calls = _count_evaluations(bw, monkeypatch)
    _grid_average(bw, repeated, pa_tolerance=1e-6)
    assert len(calls) == 2  # one chunk, two distinct angles


@pytest.mark.unit
@pytest.mark.parametrize("nthreads", [2, 4])
def test_threads_really_use_a_pool(bw, times, monkeypatch, nthreads):
    """Equality alone would pass with threading silently disabled."""
    import meerkat_beams.utils as mbu

    seen = []

    class Recording(mbu.ThreadPoolExecutor):
        def __init__(self, max_workers=None, **kw):
            seen.append(max_workers)
            super().__init__(max_workers=max_workers, **kw)

    monkeypatch.setattr(mbu, "ThreadPoolExecutor", Recording)
    calls = _count_evaluations(bw, monkeypatch)
    _grid_average(bw, times, nthreads=nthreads)
    assert seen == [nthreads]
    assert len(calls) >= nthreads * len(times)  # at least nthreads chunks, every angle


@pytest.mark.unit
@pytest.mark.parametrize(
    "kwargs",
    [{"nthreads": 0}, {"pa_tolerance": -0.1}, {"pa_tolerance": 180.5}, {"pa_tolerance": 1e-310}, {"order": 6}],
)
def test_rotation_averaged_beam_rejects_bad_speed_options(bw, times, kwargs):
    with pytest.raises(ValueError):
        _grid_average(bw, times, **kwargs)


@pytest.mark.unit
@pytest.mark.parametrize("order", [0, 1])
def test_low_orders_skip_the_spline_prefilter(bw, times, order):
    """spline_filter accepts orders 2-5 only; nearest and linear interpolation
    read the samples directly and must not raise."""
    vals = bw.interpolate_beam(np.array([[bw.bds.attrs["x0"]], [bw.bds.attrs["y0"]]]), FREQS, order=order)
    np.testing.assert_allclose(vals, 1.0, atol=1e-5)
    mean, _ = _grid_average(bw, times, order=order)
    mean3, _ = _grid_average(bw, times)
    assert mean.shape == mean3.shape
    assert not np.array_equal(mean, mean3)


@pytest.mark.unit
def test_interpolate_beam_jones_var_and_offdiagonal_stokes(bw):
    """Confirm i/j label-to-index lookup works for jones (0,1) and stokes (Q,I)."""
    xpyp = np.array([[I0, I0 + 1], [I0, I0]])

    # Jones var: (0, 1) is the off-diagonal element. Our synthetic Jones is
    # diag(G, G) so the off-diagonal is identically zero.
    jones_offdiag = bw.interpolate_beam(xpyp, freq=FREQS[:1], var="jones", i=0, j=1)
    assert jones_offdiag.shape == (1, 2)
    np.testing.assert_allclose(jones_offdiag, 0.0, atol=1e-6)

    # Stokes var: (Q, I) is an off-diagonal Mueller element, also zero in our
    # synthetic dataset.
    stokes_qi = bw.interpolate_beam(xpyp, freq=FREQS[:1], var="nstokes", i="Q", j="I")
    assert stokes_qi.shape == (1, 2)
    np.testing.assert_allclose(stokes_qi, 0.0, atol=1e-6)

    # On-axis diagonal Stokes Q is still 1.0 (synthetic Mueller is identity).
    stokes_qq = bw.interpolate_beam(xpyp[:, :1], freq=FREQS[:1], var="nstokes", i="Q", j="Q")
    np.testing.assert_allclose(stokes_qq, 1.0, atol=1e-5)


# ---------------------------------------------------------------------------
# katbeam beam model
# ---------------------------------------------------------------------------

KATBEAM_KWARGS = dict(beam_model="katbeam", npix=32, fov_deg=4.0, num_freq=3)


@pytest.fixture
def synthetic_bds_path(tmp_path):
    """Path to a freshly built synthetic BDS zarr."""
    return str(build_synthetic_bds(tmp_path / "synthetic.bds.zarr"))


@pytest.mark.unit
def test_katbeam_wizard_constructs_without_touching_the_cache(monkeypatch):
    """The whole point of the katbeam model is no download and no zarr."""
    from meerkat_beams import cache

    def _boom(*args, **kwargs):
        raise AssertionError("the katbeam beam model must not touch the BDS cache")

    monkeypatch.setattr(cache, "ensure_band_bds", _boom)

    bwk = BeamWizard(band="L", **KATBEAM_KWARGS)

    assert bwk.beam_model == "katbeam"
    assert bwk.bds.attrs["beam_model"] == "katbeam"
    assert bwk.bds.attrs["x0"] == 16


@pytest.mark.unit
def test_katbeam_wizard_interpolates():
    bwk = BeamWizard(band="L", **KATBEAM_KWARGS)
    freqs = bwk.bds.coords["FREQ"].values

    # On-axis pixel, in beam pixel coordinates.
    xpyp = np.array([[bwk.bds.attrs["x0"]], [bwk.bds.attrs["y0"]]], dtype=float)
    vals = bwk.interpolate_beam(xpyp, freqs, var="nstokes", i="I", j="I")

    assert vals.shape == (len(freqs), 1)
    assert np.all(np.isfinite(vals))
    np.testing.assert_allclose(vals[:, 0], 1.0, atol=1e-2)


@pytest.mark.unit
def test_katbeam_wizard_rejects_unnormalised_variables():
    bwk = BeamWizard(band="L", **KATBEAM_KWARGS)

    with pytest.raises(ValueError, match="on-axis normalised"):
        bwk._get_prefilter("stokes", "I", "I")
    with pytest.raises(ValueError, match="on-axis normalised"):
        bwk._get_prefilter("jones", 0, 0)


@pytest.mark.unit
def test_mdv_wizard_still_reports_its_beam_model(bw):
    assert bw.beam_model == "mdv"


@pytest.mark.unit
def test_invalid_beam_model_raises():
    with pytest.raises(ValueError, match="beam_model"):
        BeamWizard(band="L", beam_model="holography")


@pytest.mark.unit
def test_katbeam_requires_a_band_not_a_bds_path(synthetic_bds_path):
    with pytest.raises(ValueError, match="band"):
        BeamWizard(synthetic_bds_path, beam_model="katbeam")


@pytest.mark.unit
def test_katbeam_rejects_grid_options_for_the_mdv_model(synthetic_bds_path):
    with pytest.raises(ValueError, match="katbeam"):
        BeamWizard(synthetic_bds_path, npix=64)


@pytest.mark.unit
def test_beam_falls_to_zero_outside_the_synthesized_grid():
    """Deliberate: interpolate_beam uses mode='constant', cval=0.0. katbeam
    itself would happily evaluate beyond the grid, so pin that the synthesized
    BDS keeps the same hard off-cube policy as an MdV BDS."""
    bwk = BeamWizard(band="L", **KATBEAM_KWARGS)
    freqs = bwk.bds.coords["FREQ"].values[:1]

    far_outside = np.array([[1000.0], [1000.0]])
    vals = bwk.interpolate_beam(far_outside, freqs, var="nstokes", i="I", j="I")

    np.testing.assert_allclose(vals, 0.0)


# ---------------------------------------------------------------------------
# azimuthal averaging
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_azimuthal_average_needs_no_times():
    """average='azimuth' sweeps a uniform 0..2pi, so it has no time dependence
    and must work on a wizard with no image attached."""
    bwk = BeamWizard(band="L", **KATBEAM_KWARGS)
    l = m = np.linspace(-2.0, 2.0, 9)

    mean, var = bwk.get_rotation_averaged_beam(
        l=l, m=m, average="azimuth", num_angles=16, pixel_stepping=1, num_freq=1, verbose=0
    )

    assert mean.shape == (9, 9)
    assert np.all(np.isfinite(mean))
    assert np.all(var >= -1e-12)


@pytest.mark.unit
def test_azimuthal_average_is_circularly_symmetric():
    """Averaging over a full turn must leave a map that depends only on radius.

    On an l/m grid symmetric about zero, circular symmetry means the map is
    invariant under both axis flips and under transposition, and that all pixels
    at a given radius share one value. Asserting the whole map is far stronger
    than probing a handful of points.
    """
    bwk = BeamWizard(band="L", **KATBEAM_KWARGS)
    l = m = np.linspace(-2.0, 2.0, 9)

    mean, _ = bwk.get_rotation_averaged_beam(
        l=l, m=m, average="azimuth", num_angles=32, pixel_stepping=1, num_freq=1, verbose=0
    )

    np.testing.assert_allclose(mean, mean[::-1, :], rtol=1e-6)  # flip m
    np.testing.assert_allclose(mean, mean[:, ::-1], rtol=1e-6)  # flip l
    np.testing.assert_allclose(mean, mean.T, rtol=1e-6)  # swap l/m

    # Every pixel at a given radius carries the same value.
    ll, mm = np.meshgrid(l, m)
    radius = np.round(np.hypot(ll, mm), 6)
    for r in np.unique(radius):
        vals = mean[radius == r]
        np.testing.assert_allclose(vals, vals[0], rtol=2e-2, err_msg=f"radius {r} is not uniform")


@pytest.mark.unit
def test_azimuthal_matches_pa_average_given_full_pa_coverage():
    """With PA spanning a full turn, the two averages must agree.

    Two things this test needs, and neither is incidental:

    1. **An asymmetric beam.** The synthetic BDS used elsewhere in this file is a
       circularly symmetric Gaussian (``tests/_synthetic.py:gaussian_plane``), and
       *every* rotation average of a circularly symmetric beam equals the beam
       itself — so on that fixture the two modes agree no matter which angles
       either one uses, and the comparison proves nothing. katbeam's beam is
       genuinely elliptical and offset (squint plus differing Hx/Hy FWHM: at
       1.5 deg the beam is 0.078 along l against 0.106 along m), so the angles
       actually have to be right.
    2. **A circumpolar field.** PA does not sweep a full turn at every
       declination. From MeerKAT (latitude -30.711) a sidereal day gives only
       ~165 deg of PA swing at dec = -30 and ~119 deg at dec = 0; full coverage
       needs dec < -(90 - |lat|) = -59.3. Hence dec = -89, which is also where
       agreement is cleanest (see caveat 1).

    Two caveats, so this is not retightened blindly:

    1. PA is non-uniform in time even when the arc is complete, so agreement is
       approximate. It tightens toward the pole, where dPA/dt approaches
       sidereal-uniform -- hence dec = -89 rather than merely circumpolar.
       Measured max|pa - az|: 1.8e-4 at dec -89, 1.3e-3 at dec -75, 1.1e-2 at
       dec -30. At any tolerance with teeth, dec -30 fails for a *legitimate*
       reason.
    2. This pins angular **coverage**, not angular **density**. A 4-angle sweep
       is not caught at any tolerance (3.6e-4 at dec -89) because katbeam's
       total azimuthal asymmetry on this grid is only ~0.016 absolute, so four
       angles already average it away. That blind spot is benign and not worth
       chasing.

    Verified to fail against a single-angle, two-angle, 0..pi/2 and half-turn
    sweep.
    """
    bwk = BeamWizard(band="L", **KATBEAM_KWARGS)
    bwk.set_pointing_centre(SkyCoord(ra=0 * u.deg, dec=-89 * u.deg))

    l = m = np.linspace(-1.5, 1.5, 7)
    times = Time(60000.0, format="mjd") + np.linspace(0, 0.9972, 256) * u.day

    pa_mean, _ = bwk.get_rotation_averaged_beam(
        l=l, m=m, times=times, time_stepping=1, pixel_stepping=1, num_freq=1, verbose=0
    )
    az_mean, _ = bwk.get_rotation_averaged_beam(
        l=l, m=m, average="azimuth", num_angles=64, pixel_stepping=1, num_freq=1, verbose=0
    )

    np.testing.assert_allclose(pa_mean, az_mean, rtol=5e-3, atol=5e-4)


@pytest.mark.unit
def test_invalid_average_mode_raises(bw):
    with pytest.raises(ValueError, match="average"):
        bw.get_rotation_averaged_beam(average="radial")


@pytest.mark.unit
@pytest.mark.parametrize("num_angles", [0, -1, 1])
def test_degenerate_num_angles_raises(num_angles):
    """num_angles=1 is a single unaveraged slice masquerading as an average;
    0 and negative are degenerate outright."""
    bwk = BeamWizard(band="L", **KATBEAM_KWARGS)

    with pytest.raises(ValueError, match="num_angles"):
        bwk.get_rotation_averaged_beam(average="azimuth", num_angles=num_angles, num_freq=1, verbose=0)


@pytest.mark.unit
def test_katbeam_wizard_renders_a_time_freq_zarr(tmp_path):
    """The spec claims every existing BeamWizard method works against a katbeam
    dataset; the rendering path is the one with no other coverage here."""
    build_synthetic_image(tmp_path / "synthetic.fits")

    bwk = BeamWizard(band="L", **KATBEAM_KWARGS)
    bwk.attach_image(str(tmp_path / "synthetic.fits"))

    out = tmp_path / "rendered.zarr"
    bwk.get_time_freq_beam(
        str(out),
        "BEAM",
        l=np.linspace(-0.5, 0.5, 8),
        m=np.linspace(-0.5, 0.5, 8),
        freq=bwk.bds.coords["FREQ"].values[:2],
        times=Time("2024-01-01T00:00:00") + np.linspace(0, 1, 3) * u.hour,
        verbose=0,
    )

    rendered = xarray.open_zarr(out)
    assert rendered.BEAM.shape == (3, 2, 1, 8, 8)
    assert np.all(np.isfinite(rendered.BEAM.values))
    assert np.abs(rendered.BEAM.values).max() <= 1.001


@pytest.mark.unit
@pytest.mark.parametrize("order", [-1, 6, 2.5])
def test_bad_order_is_refused_before_anything_is_cached(bw, order):
    before = len(bw._prefilters)
    with pytest.raises(ValueError, match="spline order"):
        bw._get_prefilter("nstokes", "I", "I", order=order)
    assert len(bw._prefilters) == before


@pytest.mark.unit
def test_chunk_size_bounds_the_pixels_in_flight_across_threads(bw, times, monkeypatch):
    """chunk_size is the working set across all threads, not per thread."""
    sizes = []
    real = bw.interpolate_beam

    def recording(xpyp, *args, **kwargs):
        sizes.append(xpyp.shape[1])
        return real(xpyp, *args, **kwargs)

    monkeypatch.setattr(bw, "interpolate_beam", recording)
    _grid_average(bw, times, nthreads=4, chunk_size=20)  # 63 pixels
    assert max(sizes) == 5


# ---------------------------------------------------------------------------
# lm_to_pixel: the one place sky offsets become BDS pixel coordinates
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_lm_to_pixel_maps_degrees_onto_the_bds_grid(bw):
    """Without an angle: the pointing centre is the BDS centre pixel, one dx per pixel."""
    x0, y0, dx, dy = (bw.bds.attrs[k] for k in ("x0", "y0", "dx", "dy"))
    xp, yp = bw.lm_to_pixel(np.array([0.0, dx, 0.0]), np.array([0.0, 0.0, -2 * dy]))
    np.testing.assert_allclose(xp, [x0, x0 + 1, x0])
    np.testing.assert_allclose(yp, [y0, y0, y0 - 2])


@pytest.mark.unit
def test_lm_to_pixel_with_an_angle_pins_the_sky_to_beam_transform(bw):
    """Literal values of (l, m) -> (m sin a - l cos a, l sin a + m cos a), the default (flip_y off).

    One pixel east of the centre lands one pixel *west* at angle 0 (the
    transform flips l, so angle=0 differs from angle=None) and one pixel north
    at 90 degrees; one pixel north stays one pixel north at 0 and lands one
    pixel east at 90 degrees. A sign change, an axis swap or a proper rotation
    all fail here. angle=None is never transformed.
    """
    assert not bw.flip_y
    x0, y0, dx, dy = (bw.bds.attrs[k] for k in ("x0", "y0", "dx", "dy"))
    east, north = (np.array([dx]), np.array([0.0])), (np.array([0.0]), np.array([dy]))
    np.testing.assert_allclose(bw.lm_to_pixel(*east, angle=0.0), [[x0 - 1], [y0]], atol=1e-12)
    np.testing.assert_allclose(bw.lm_to_pixel(*east, angle=np.pi / 2), [[x0], [y0 + dx / dy]], atol=1e-12)
    np.testing.assert_allclose(bw.lm_to_pixel(*north, angle=0.0), [[x0], [y0 + 1]], atol=1e-12)
    np.testing.assert_allclose(bw.lm_to_pixel(*north, angle=np.pi / 2), [[x0 + dy / dx], [y0]], atol=1e-12)
    np.testing.assert_allclose(bw.lm_to_pixel(*east), [[x0 + 1], [y0]], atol=1e-12)
    np.testing.assert_allclose(bw.lm_to_pixel(*north), [[x0], [y0 + 1]], atol=1e-12)


@pytest.mark.unit
def test_flip_y_on_negates_the_beam_frame_m(bw, monkeypatch):
    """flip_y=True is (l, m) -> (m sin a - l cos a, -(l sin a + m cos a)), the 0.4.0rc1/rc2 default.

    angle=None stays unflipped.
    """
    monkeypatch.setattr(bw, "flip_y", True)
    x0, y0, dx, dy = (bw.bds.attrs[k] for k in ("x0", "y0", "dx", "dy"))
    east, north = (np.array([dx]), np.array([0.0])), (np.array([0.0]), np.array([dy]))
    np.testing.assert_allclose(bw.lm_to_pixel(*east, angle=np.pi / 2), [[x0], [y0 - dx / dy]], atol=1e-12)
    np.testing.assert_allclose(bw.lm_to_pixel(*north, angle=0.0), [[x0], [y0 - 1]], atol=1e-12)
    np.testing.assert_allclose(bw.lm_to_pixel(*north), [[x0], [y0 + 1]], atol=1e-12)
    assert not BeamWizard.flip_y  # the instance override does not leak into the class


@pytest.mark.unit
@pytest.mark.parametrize("flip_y", [True, False])
@pytest.mark.parametrize(("pa_deg", "sep_deg"), [(30.0, 0.4), (200.0, 0.6), (290.0, 0.3)])
def test_source_coordinates_sample_the_rendered_pixel(bw, monkeypatch, flip_y, pa_deg, sep_deg):
    """A point gain samples the beam pixel the renders do at the same time, flipped or not.

    get_source_coordinates takes its beam-frame offsets from an alt-az position
    angle; the renders take sky (l, m) through lm_to_pixel at the parallactic
    angle. They must land on one pixel, or get_time_variable_beamgain and
    get_rotation_averaged_beam disagree off-axis (a 3% gain error at 1.3 GHz
    0.4 deg out on the L cube before flip_y reached get_source_coordinates).
    The synthetic beam is radially symmetric, so pixels are compared, not values.
    """
    monkeypatch.setattr(bw, "flip_y", flip_y)
    times = Time("2024-01-01T00:00:00") + np.linspace(0, 6, 7) * u.hour
    centre = bw.pointing_centre
    src = centre.directional_offset_by(pa_deg * u.deg, sep_deg * u.deg)
    got, _, _ = bw.get_source_coordinates(src, times=times)
    pa, sep = centre.position_angle(src).rad, centre.separation(src).deg
    q = bw._parallactic_angles(times)
    want = np.array(bw.lm_to_pixel(np.full(q.shape, sep * np.sin(pa)), np.full(q.shape, sep * np.cos(pa)), angle=q))
    # up to 24 pixels apart with the old unflipped get_source_coordinates
    np.testing.assert_allclose(got, want, rtol=0, atol=5e-3)


@pytest.mark.unit
@pytest.mark.parametrize("lat_deg", [None, 52.9])
def test_rotation_angle_is_the_textbook_parallactic_angle(bw, lat_deg):
    """The angle the renders rotate by is q = atan2(sin H, tan(lat) cos(dec) - sin(dec) cos H).

    Checked against the closed form to 1 degree (the form ignores precession
    since J2000, worth ~0.3 degrees), at the default site and at a northern one
    so that neither the sign nor the observer location can be dropped.
    """
    from astropy.coordinates import EarthLocation

    loc = None if lat_deg is None else EarthLocation(lat=lat_deg * u.deg, lon=6.6 * u.deg, height=0 * u.m)
    site = bw.default_location if loc is None else loc
    t = Time("2024-01-01T00:00:00") + np.linspace(0, 6, 7) * u.hour
    hour_angle = (t.sidereal_time("apparent", longitude=site.lon) - bw.pointing_centre.ra).rad
    lat, dec = site.lat.rad, bw.pointing_centre.dec.rad
    q = np.arctan2(np.sin(hour_angle), np.tan(lat) * np.cos(dec) - np.sin(dec) * np.cos(hour_angle))
    diff = (bw._parallactic_angles(t, loc) - q + np.pi) % (2 * np.pi) - np.pi
    assert np.abs(diff).max() < np.radians(1.0)
    assert np.ptp(q) > np.radians(10.0)  # the track actually rotates, so a constant would fail


@pytest.mark.unit
def test_pixel_stepping_upsample_is_bilinear(bw, times):
    """pixel_stepping evaluates every other pixel and fills the rest bilinearly.

    A skipped pixel midway between two evaluated ones must be exactly their
    mean. Nearest-neighbour would copy one of them and a cubic would overshoot
    the mean on a curved beam, so this pins order=1; the last assertion shows
    the beam is curved enough here for the three to differ.
    """
    l = np.linspace(-0.8, 0.8, 9)
    m = np.linspace(-0.6, 0.6, 7)
    kw = dict(l=l, m=m, times=times, time_stepping=1, freq=FREQS[:1], verbose=0)
    full, _ = bw.get_rotation_averaged_beam(pixel_stepping=1, **kw)
    stepped, _ = bw.get_rotation_averaged_beam(pixel_stepping=2, **kw)

    coarse = full[::2, ::2]
    np.testing.assert_allclose(stepped[::2, ::2], coarse, rtol=1e-12)
    np.testing.assert_allclose(stepped[1::2, ::2], 0.5 * (coarse[:-1] + coarse[1:]), rtol=1e-12)
    np.testing.assert_allclose(stepped[::2, 1::2], 0.5 * (coarse[:, :-1] + coarse[:, 1:]), rtol=1e-12)
    assert np.abs(stepped[1::2, ::2] - full[1::2, ::2]).max() > 1e-3
    assert np.abs(stepped[1::2, ::2] - coarse[:-1]).max() > 1e-3
