"""
Regression tests for mdv_beams_to_bds().

Runs the refactored conversion on the cached input zarr (cache.input_zarr_path),
then compares the output BDS against a reference BDS produced by
the original suricat-beams.

Reference BDS paths are read from environment variables:
    MBEAMS_REFERENCE_BDS_U   - U (UHF) band
    MBEAMS_REFERENCE_BDS_L   - L band
    MBEAMS_REFERENCE_BDS_S0  - S0 sub-band
    ... (S1-S4 follow the same pattern)

Reference tests skip when the env var is not set or the input data is missing.
The S-band splice and edge checks only need cached inputs.
"""

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
import xarray

from meerkat_beams import cache
from meerkat_beams.utils import require_zarr_xarray_compat

# Tolerance for floating-point comparisons
ATOL = 1e-6
RTOL = 1e-6


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ref_bds_path(band: str) -> str | None:
    """Return the reference BDS path from env, or None."""
    return os.environ.get(f"MBEAMS_REFERENCE_BDS_{band}")


def _input_zarr_path(band: str) -> Path | None:
    """Return the cached input zarr path, or None if absent."""
    p = cache.input_zarr_path(band)
    return p if p.exists() else None


def _run_conversion(input_zarr: Path, output_dir: Path) -> Path:
    """Run mdv_beams_to_bds and return the output BDS path."""
    from meerkat_beams.core.mdv_beams_to_bds import mdv_beams_to_bds

    bds_path = output_dir / "test_output.bds"
    mdv_beams_to_bds(
        mdv_beams=str(input_zarr),
        bds=str(bds_path),
        compress=False,
    )
    return bds_path


# ---------------------------------------------------------------------------
# Parametrized fixture
# ---------------------------------------------------------------------------


@pytest.fixture(params=cache.SUPPORTED_BANDS, scope="session")
def bds_pair(request):
    """
    For each band, run the conversion and yield (new_ds, ref_ds, band).
    Skips if reference BDS env var is unset or input data is missing.
    """
    band = request.param
    ref_path = _ref_bds_path(band)
    if ref_path is None:
        pytest.skip(f"MBEAMS_REFERENCE_BDS_{band} not set")
    if not Path(ref_path).exists():
        pytest.skip(f"Reference BDS not found at {ref_path}")

    input_zarr = _input_zarr_path(band)
    if input_zarr is None:
        pytest.skip(f"Input zarr for band {band} not in the meerkat-beams cache")

    tmpdir = Path(tempfile.mkdtemp(prefix=f"mbeams_test_{band}_"))
    try:
        new_bds_path = _run_conversion(input_zarr, tmpdir)
        new_ds = xarray.open_zarr(str(new_bds_path), chunks=None)
        ref_ds = xarray.open_zarr(ref_path, chunks=None)
        yield new_ds, ref_ds, band
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Tests: coordinates and attributes
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_spliced_s_band_inputs():
    """All three frequency windows must carry the same repaired Jones planes around 2625 MHz."""
    reference = None
    for band, start_mhz in (("S1", 1968.75), ("S2", 2187.5), ("S3", 2406.25)):
        path = _input_zarr_path(band)
        if path is None:
            pytest.skip(f"Input zarr for band {band} not in the meerkat-beams cache")
        require_zarr_xarray_compat()
        with xarray.open_zarr(path, chunks=None) as ds:
            assert ds.attrs["band"] == band
            np.testing.assert_array_equal(ds.chan.values, start_mhz * 1e6 + np.arange(1024) * (875e6 / 1024))
            # S0 channels 1004–1023 and S4 channels 0–20 (ratt-ru/suricat-beams#30).
            join = ds.indexes["chan"].get_loc(2625e6)
            repaired = ds.BEAM.isel(chan=slice(join - 20, join + 21)).values
            assert repaired.shape == (4, 41, 128, 128)
            assert np.isfinite(repaired).all()
            # Raw on-axis HH at 2625 MHz from the Suricat npz array_average.
            # Comparing the three windows alone would also accept an unrepaired splice.
            np.testing.assert_allclose(repaired[0, 20, 64, 64], 0.9997924 + 0.00022062057j, rtol=0, atol=1e-7)
            if reference is None:
                reference = repaired
            else:
                np.testing.assert_array_equal(repaired, reference)


@pytest.mark.integration
@pytest.mark.parametrize(
    "band, start_mhz, edge",
    [("S0", 1750, slice(1004, 1024)), ("S4", 2625, slice(0, 21))],
)
def test_repaired_s_band_edge(band, start_mhz, edge):
    """The two original tunings must agree with S2 at every repaired frequency."""
    path = _input_zarr_path(band)
    reference = _input_zarr_path("S2")
    if path is None or reference is None:
        pytest.skip(f"Cached {band} and S2 inputs required")
    require_zarr_xarray_compat()
    with xarray.open_zarr(path, chunks=None) as ds, xarray.open_zarr(reference, chunks=None) as s2:
        assert ds.attrs["band"] == band
        np.testing.assert_array_equal(ds.chan.values, start_mhz * 1e6 + np.arange(1024) * (875e6 / 1024))
        repaired = ds.BEAM.isel(chan=edge)
        xarray.testing.assert_equal(repaired, s2.BEAM.sel(chan=repaired.chan))
        if band == "S0":
            # The mirror also replaced the bad 1750 MHz plane with channel 1.
            np.testing.assert_array_equal(ds.BEAM.isel(chan=0).values, ds.BEAM.isel(chan=1).values)


@pytest.mark.integration
class TestBdsCoordinatesAndAttributes:
    def test_data_variables_present(self, bds_pair):
        new_ds, ref_ds, band = bds_pair
        assert set(new_ds.data_vars) == set(ref_ds.data_vars)

    def test_freq_coordinate(self, bds_pair):
        new_ds, ref_ds, band = bds_pair
        np.testing.assert_allclose(
            new_ds.coords["FREQ"].values,
            ref_ds.coords["FREQ"].values,
            rtol=1e-12,
        )

    def test_spatial_coordinates(self, bds_pair):
        new_ds, ref_ds, band = bds_pair
        np.testing.assert_allclose(
            new_ds.coords["X"].values,
            ref_ds.coords["X"].values,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            new_ds.coords["Y"].values,
            ref_ds.coords["Y"].values,
            rtol=1e-12,
        )

    def test_receptor_coordinates(self, bds_pair):
        new_ds, ref_ds, band = bds_pair
        np.testing.assert_array_equal(
            new_ds.coords["receptor_i"].values,
            ref_ds.coords["receptor_i"].values,
        )
        np.testing.assert_array_equal(
            new_ds.coords["receptor_j"].values,
            ref_ds.coords["receptor_j"].values,
        )

    def test_stokes_coordinates(self, bds_pair):
        new_ds, ref_ds, band = bds_pair
        np.testing.assert_array_equal(
            new_ds.coords["stokes_i"].values,
            ref_ds.coords["stokes_i"].values,
        )
        np.testing.assert_array_equal(
            new_ds.coords["stokes_j"].values,
            ref_ds.coords["stokes_j"].values,
        )

    def test_scalar_attributes(self, bds_pair):
        new_ds, ref_ds, band = bds_pair
        for key in ("x0", "y0", "dx", "dy"):
            assert new_ds.attrs[key] == ref_ds.attrs[key], (
                f"[{band}] attr {key}: new={new_ds.attrs[key]}, ref={ref_ds.attrs[key]}"
            )

    def test_fits_header(self, bds_pair):
        new_ds, ref_ds, band = bds_pair
        new_hdr = new_ds.attrs["fits_header"]
        ref_hdr = ref_ds.attrs["fits_header"]
        assert set(new_hdr.keys()) == set(ref_hdr.keys())
        for key in ref_hdr:
            assert new_hdr[key] == ref_hdr[key], f"[{band}] fits_header[{key}]: new={new_hdr[key]}, ref={ref_hdr[key]}"

    def test_freqs_attribute(self, bds_pair):
        new_ds, ref_ds, band = bds_pair
        np.testing.assert_allclose(
            np.array(new_ds.attrs["freqs"]),
            np.array(ref_ds.attrs["freqs"]),
            rtol=1e-12,
        )


# ---------------------------------------------------------------------------
# Tests: data variables
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestBdsDataVariables:
    @pytest.mark.parametrize("var", ["jones", "njones", "stokes", "nstokes"])
    def test_shape(self, bds_pair, var):
        new_ds, ref_ds, band = bds_pair
        assert new_ds[var].shape == ref_ds[var].shape, (
            f"[{band}] {var} shape: new={new_ds[var].shape}, ref={ref_ds[var].shape}"
        )

    @pytest.mark.parametrize("var", ["jones", "njones", "stokes", "nstokes"])
    def test_values(self, bds_pair, var):
        new_ds, ref_ds, band = bds_pair
        np.testing.assert_allclose(
            new_ds[var].values,
            ref_ds[var].values,
            atol=ATOL,
            rtol=RTOL,
            err_msg=f"[{band}] {var} values differ",
        )
