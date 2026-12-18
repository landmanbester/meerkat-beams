"""
Shared utilities for meerkat-beams.

Contains:
- Logging setup (log, LOGGER, set_console_logging_level)
- Zarr compression defaults and zarr-python 2/3 compatibility helpers
- Jones / Mueller / Stokes algebra
- Baseline-group (MM / MPM / MPMP) dataset assembly
- resolve_elements, the element grammar shared by the rendering commands
- BeamWizard class for beam interpolation
- xradio zarr enrichment helpers
"""

import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple, Union

import astropy.units as u
import numpy as np
import numpy.linalg
import scipy.interpolate
import xarray
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from numcodecs import Blosc
from scipy.ndimage import map_coordinates, spline_filter

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

CONSOLE = None


def create_logger():
    """Create a console logger"""
    log = logging.getLogger("meerkat_beams")
    cfmt = logging.Formatter("%(name)s - %(asctime)s %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    log.setLevel(logging.DEBUG)
    global CONSOLE
    CONSOLE = logging.StreamHandler(sys.stdout)
    CONSOLE.setLevel(logging.INFO)
    CONSOLE.setFormatter(cfmt)
    log.addHandler(CONSOLE)
    return log


def set_console_logging_level(level: int):
    CONSOLE.setLevel(level)


log = LOGGER = create_logger()

# ---------------------------------------------------------------------------
# Zarr compression defaults
# ---------------------------------------------------------------------------

# Blosc alone, losslessly. No Delta filter: on floats its cumulative-sum decode
# loses precision, and a NaN fill value in a partly-filled edge chunk turns the
# rest of that chunk into NaN on read.
ZARR_COMPRESSOR = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)

# zarr is unpinned so downstream applications can pick their own major version.
# Every store we write is zarr format 2 regardless, so its output stays readable
# by consumers still on zarr-python 2 (zarr 3 reads and writes v2; zarr 2 cannot
# read v3). Pass this to xarray's to_zarr as zarr_format=ZARR_FORMAT.
ZARR_FORMAT = 2


def is_zarr_group(path) -> bool:
    """True if ``path`` is a zarr group store in either on-disk format (v2 or v3)."""
    return (Path(path) / ".zgroup").exists() or (Path(path) / "zarr.json").exists()


def _zarr_major() -> int:
    import zarr

    return int(zarr.__version__.split(".")[0])


# xarray dropped zarr-python 2: 2026.4 raised its zarr floor to 3.0 and 2026.9
# removed the compatibility code, so every open_zarr/to_zarr raises a TypeError.
XARRAY_ZARR2_CAP = "2026.9"


class IncompatibleZarrStackError(ImportError):
    """zarr-python 2 is installed alongside an xarray that cannot drive it.

    An ``ImportError`` so the generated CLIs' ``--backend auto`` falls back to
    the container, whose stack is consistent.
    """


def _zarr_xarray_incompatible() -> bool:
    from packaging.version import Version

    # .release ignores pre/dev suffixes, so 2026.9.0rc1 counts as 2026.9
    return _zarr_major() < 3 and Version(xarray.__version__).release >= Version(XARRAY_ZARR2_CAP).release


def require_zarr_xarray_compat():
    """Raise a clear error when zarr-python 2 is paired with an xarray that cannot drive it.

    zarr is unpinned so downstream applications can stay on zarr-python 2 (D18),
    but no dependency spec can cap xarray only for them; call this before any
    xarray zarr I/O, and before any download feeding it, instead of letting
    xarray fail deep in its backend. Raw zarr calls do not need it.
    """
    if _zarr_xarray_incompatible():
        raise IncompatibleZarrStackError(
            f"xarray {xarray.__version__} cannot read or write zarr under zarr-python 2; "
            f"pin 'xarray<{XARRAY_ZARR2_CAP}' or upgrade to 'zarr>=3'"
        )


def require_readable_zarr(path):
    """Raise a clear error for a zarr v3 input when only zarr-python 2 is installed.

    Inputs may be either format (zarr 3 writes v3 by default), but zarr-python 2
    cannot read v3, and its own error does not say why.
    """
    require_zarr_xarray_compat()
    p = Path(path)
    if (p / "zarr.json").exists() and not (p / ".zgroup").exists() and _zarr_major() < 3:
        raise ValueError(f"{path} is a zarr format 3 store; reading it needs zarr-python>=3")


def zarr_open_group(path, mode: str):
    """Open a zarr group under zarr 2 or 3; a store created with ``mode="w"``/``"w-"`` is ``ZARR_FORMAT``.

    Other modes open an existing store in whatever format it has.
    """
    import zarr

    if _zarr_major() >= 3 and mode in ("w", "w-"):
        return zarr.open_group(path, mode=mode, zarr_format=ZARR_FORMAT)
    return zarr.open_group(path, mode=mode)


_ZARR_DEFAULT_COMPRESSOR = object()


def zarr_create_array(group, name: str, compressor=_ZARR_DEFAULT_COMPRESSOR, filters=None, **kwargs):
    """Create an array in ``group`` with zarr-2-style codec arguments under zarr 2 or 3.

    zarr 3 removed ``Group.create_dataset`` in favour of ``create_array``, which
    spells the codec argument ``compressors``. Both keep ``create_dataset``'s
    semantics: omitting ``compressor`` gives zarr's default compressor, while
    ``compressor=None`` writes the array uncompressed.
    """
    zarr3 = _zarr_major() >= 3
    if compressor is not _ZARR_DEFAULT_COMPRESSOR:
        kwargs["compressors" if zarr3 else "compressor"] = compressor
    if zarr3:
        return group.create_array(name, filters=filters, **kwargs)
    return group.create_dataset(name, filters=filters, **kwargs)


def zarr_compressor_encoding(compressor) -> dict:
    """xarray ``to_zarr`` encoding entry selecting ``compressor`` under zarr 2 or 3.

    zarr 3 spells the key ``compressors``; xarray>=2026.9 accepts only that
    spelling, while xarray under zarr-python 2 needs ``compressor`` (#44).
    """
    return {"compressors" if _zarr_major() >= 3 else "compressor": compressor}


# ---------------------------------------------------------------------------
# Pixel-stepping helpers shared by the rotation-averaged and time/freq renders
# ---------------------------------------------------------------------------


def _coarsen_grid(ll: np.ndarray, mm: np.ndarray, pixel_stepping: int):
    """Subsample a 2-D l/m grid by ``pixel_stepping`` along both axes.

    Returns ``(ll_flat, mm_flat, coarse_shape, upsample_coords)``. The flat
    arrays are the coarse grid, ravelled. ``upsample_coords`` are the fractional
    coarse-grid coordinates of every full-resolution pixel, for
    ``_upsample_planes``; it is None when the coarse grid is the full grid.
    """
    full_shape = ll.shape
    if pixel_stepping > 1:
        ll = ll[::pixel_stepping, ::pixel_stepping]
        mm = mm[::pixel_stepping, ::pixel_stepping]
    coarse_shape = ll.shape
    if pixel_stepping > 1 and coarse_shape != full_shape:
        fi = np.arange(full_shape[0]) / pixel_stepping
        fj = np.arange(full_shape[1]) / pixel_stepping
        fi2d, fj2d = np.meshgrid(fi, fj, indexing="ij")
        upsample_coords = np.array([fi2d.ravel(), fj2d.ravel()])
    else:
        upsample_coords = None
    return ll.ravel(), mm.ravel(), coarse_shape, upsample_coords


def _upsample_planes(planes: np.ndarray, upsample_coords: np.ndarray, full_shape: Tuple[int, int]) -> np.ndarray:
    """Bilinearly interpolate coarse ``(..., ny, nx)`` planes back to ``full_shape``."""
    out = np.empty(planes.shape[:-2] + tuple(full_shape), dtype=planes.dtype)
    for idx in np.ndindex(planes.shape[:-2]):
        out[idx] = map_coordinates(planes[idx], upsample_coords, order=1, mode="nearest").reshape(full_shape)
    return out


# ---------------------------------------------------------------------------
# Phase centre -> pointing centre geometry
# ---------------------------------------------------------------------------

# Where phase_to_pointing_lm sends a direction the pointing-frame SIN plane does
# not cover. Far enough off every BDS grid that interpolate_beam returns its
# off-cube value (0, D2) whatever the parallactic-angle rotation does to it.
OFF_SKY_DEG = 1.0e6


def _local_frame(ra: float, dec: float) -> np.ndarray:
    """3x3 matrix whose columns are the east, north and radial unit vectors at ``(ra, dec)`` (radians)."""
    sa, ca, sd, cd = np.sin(ra), np.cos(ra), np.sin(dec), np.cos(dec)
    return np.array(
        [
            [-sa, -sd * ca, cd * ca],
            [ca, -sd * sa, cd * sa],
            [0.0, cd, sd],
        ]
    )


def sky_rotation_matrix(pointing_centre: SkyCoord, phase_centre: SkyCoord) -> np.ndarray:
    """Rotation taking SIN direction cosines about ``phase_centre`` to those about ``pointing_centre``.

    ``M = R(pointing)^T R(phase)``, where ``R(ra, dec)`` holds the local east,
    north and radial unit vectors as columns. A direction with direction cosines
    ``s_f = (l, m, n)`` about the phase centre has ``s_0 = M s_f`` about the
    pointing centre. Both centres are taken to ICRS first. When they coincide the
    result is exactly ``np.eye(3)``, so callers can short-circuit the
    single-field case without a round-off tolerance.
    """
    pointing = pointing_centre.icrs
    phase = phase_centre.icrs
    ra0, dec0 = float(pointing.ra.rad), float(pointing.dec.rad)
    raf, decf = float(phase.ra.rad), float(phase.dec.rad)
    if ra0 == raf and dec0 == decf:
        return np.eye(3)
    return _local_frame(ra0, dec0).T @ _local_frame(raf, decf)


def phase_to_pointing_lm(l, m, rotation: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map ``(l, m)`` about the phase centre to ``(l', m')`` about the pointing centre.

    ``l`` and ``m`` are in degrees, meaning ``rad2deg`` of the SIN direction
    cosine (the unit of the BDS feed-plane grids, see ``GLOSSARY.md``), East and
    North positive. ``rotation`` is ``sky_rotation_matrix(pointing, phase)``.
    The arithmetic is float64 whatever the input dtype.

    Returns ``(l', m', valid)``, each shaped like the broadcast of ``l`` and
    ``m``. ``valid`` is False where the input is off the sky (``l² + m² ≥ 1`` in
    direction cosines) or the direction lies on the far hemisphere of the
    pointing centre; there ``l'`` and ``m'`` are ``OFF_SKY_DEG``, which every
    interpolation in this package treats as off-cube. With the identity rotation
    ``l'`` and ``m'`` are ``l`` and ``m`` themselves.
    """
    l = np.asarray(l, dtype=float)
    m = np.asarray(m, dtype=float)
    l, m = np.broadcast_arrays(l, m)
    lr, mr = np.deg2rad(l), np.deg2rad(m)
    r2 = lr * lr + mr * mr
    on_sky = r2 < 1.0
    if np.array_equal(rotation, np.eye(3)):
        lp, mp = l, m
        valid = on_sky
    else:
        n = np.sqrt(np.where(on_sky, 1.0 - r2, 0.0))
        s0 = np.einsum("ij,j...->i...", rotation, np.stack([lr, mr, n]))
        valid = on_sky & (s0[2] > 0.0)
        lp, mp = np.rad2deg(s0[0]), np.rad2deg(s0[1])
    # np.where also copies, so the broadcast (read-only) views of the inputs never leak out
    return np.where(valid, lp, OFF_SKY_DEG), np.where(valid, mp, OFF_SKY_DEG), valid


def _uniform_axis(axis, name: str) -> Tuple[float, float]:
    """``(start, step)`` of a uniform 1-D axis with at least two points; raises otherwise.

    The step spans the whole axis, ``(last - first) / (n - 1)``, so the end points
    land on integer indices. Uniformity is judged against that line, allowing for
    the axis's own storage precision: a float32 ``linspace`` is uniform even though
    its rounded intervals differ by ~1e-7 (Greptile review of #60).
    """
    raw = np.asarray(axis)
    values = raw.astype(float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError(f"{name} must be 1-D with at least two points, got shape {values.shape}")
    step = (values[-1] - values[0]) / (values.size - 1)
    if step == 0:
        raise ValueError(f"{name} must be uniformly spaced: its end points are equal")
    eps = np.finfo(raw.dtype if np.issubdtype(raw.dtype, np.floating) else float).eps
    tolerance = 1e-6 * abs(step) + 4 * eps * np.abs(values).max()
    if np.abs(values - (values[0] + step * np.arange(values.size))).max() > tolerance:
        raise ValueError(f"{name} must be uniformly spaced: bilinear indexing assumes a regular grid")
    return float(values[0]), float(step)


def beam_on_grid(
    beam: np.ndarray,
    l_beam: np.ndarray,
    m_beam: np.ndarray,
    pointing_centre: SkyCoord,
    phase_centre: SkyCoord,
    l_out: np.ndarray,
    m_out: np.ndarray,
    out: Optional[np.ndarray] = None,
    nthreads: int = 1,
) -> np.ndarray:
    """Place stored beam maps about the pointing centre onto an image grid about the phase centre.

    The fast path for beams that already exist as arrays: a rotation-averaged
    map stored per partition, or one evaluated once on a small grid. Each output
    pixel is mapped through ``sky_rotation_matrix(pointing_centre,
    phase_centre)`` onto the beam grid and bilinearly interpolated there. When
    the beam must be exact at every pixel, evaluate it on the image grid instead
    with ``BeamWizard.get_rotation_averaged_beam(phase_centre=...)``; this
    function's error is bilinear in the stored grid's spacing (see
    ``docs/wiki/beamwizard.md``, "beam_on_grid").

    Args:
        beam: ``(..., NYb, NXb)`` maps in **(Y, X)** order, real or complex, on
              the axes ``m_beam`` x ``l_beam``. Every leading plane is resampled.
        l_beam: ``(NXb,)`` uniform, degrees, East positive, about the pointing
                centre. Ascending or descending.
        m_beam: ``(NYb,)`` uniform, degrees, North positive, about the pointing
                centre.
        pointing_centre: Where the dishes point (the centre of ``beam``).
        phase_centre: Tangent point of the output grid.
        l_out: ``(NX,)`` degrees, East positive, about the phase centre, any order
               (e.g. pfb-model-spec's ``pixel_lm``, ``--target`` offsets
               included, converted to degrees).
        m_out: ``(NY,)`` degrees, North positive, about the phase centre.
        out: Optional caller-owned ``(..., NY, NX)`` C-contiguous buffer to write
             into, with ``beam``'s leading shape and a dtype that holds
             ``beam``'s values (complex for a complex beam). Returned. It may be
             ``beam`` itself (the input is then copied first).
        nthreads: Threads over output rows (default 1, clamped to numba's
                  maximum). With 1 the kernel runs on the calling thread and
                  many Python threads may call at once. Above 1 it launches a
                  numba parallel region; concurrent such calls are serialised
                  by a process-wide lock, because numba's ``workqueue``
                  threading layer (the fallback without TBB or OpenMP, as in
                  this package's slim container) aborts the process otherwise.

    Returns:
        ``(..., NY, NX)`` in (Y, X) order and ``beam``'s dtype (or ``out``).
        Degrees are ``rad2deg`` of the SIN direction cosine throughout. A pixel
        is 0 where it is off the sky, on the pointing's far hemisphere, or
        outside the beam grid (fractional index outside ``[0, n - 1]`` by more
        than 1e-6 pixel, so rounding never drops an edge sample), as the
        wizard's off-cube policy (D2). No ``1/n`` term: that is the caller's.
    """
    from meerkat_beams import _resample

    beam = np.asarray(beam)
    if beam.ndim < 2:
        raise ValueError(f"beam must be (..., NY, NX), got shape {beam.shape}")
    nyb, nxb = beam.shape[-2:]
    l0b, dlb = _uniform_axis(l_beam, "l_beam")
    m0b, dmb = _uniform_axis(m_beam, "m_beam")
    if (np.size(l_beam), np.size(m_beam)) != (nxb, nyb):
        raise ValueError(
            f"beam's trailing shape {beam.shape[-2:]} must be (len(m_beam), len(l_beam)) = "
            f"({np.size(m_beam)}, {np.size(l_beam)}): maps are (Y, X)"
        )
    l_out = np.asarray(l_out, dtype=float)
    m_out = np.asarray(m_out, dtype=float)
    if l_out.ndim != 1 or m_out.ndim != 1:
        raise ValueError("l_out and m_out must be 1-D axes; the output grid is their outer product")
    if nthreads < 1:
        raise ValueError(f"nthreads must be at least 1, got {nthreads}")

    lead = beam.shape[:-2]
    shape = lead + (m_out.size, l_out.size)
    if out is None:
        out = np.empty(shape, dtype=beam.dtype)
    else:
        if out.shape != shape:
            raise ValueError(f"out has shape {out.shape}, expected {shape}")
        if not out.flags.c_contiguous:
            raise ValueError("out must be C-contiguous")
        if np.iscomplexobj(beam) and not np.iscomplexobj(out):
            raise ValueError("out must be complex for a complex beam: the imaginary part would be dropped")

    planes = np.ascontiguousarray(beam.reshape((-1, nyb, nxb)))
    target = out.reshape((-1, m_out.size, l_out.size))  # a view: out is C-contiguous
    if np.shares_memory(planes, target):
        # out=beam: writing a pixel could overwrite a beam sample a later pixel reads
        planes = planes.copy()
    rotation = sky_rotation_matrix(pointing_centre, phase_centre)

    args = (planes, l0b, dlb, m0b, dmb, rotation, np.deg2rad(l_out), np.deg2rad(m_out), target)
    nthreads = min(nthreads, _resample.numba.config.NUMBA_NUM_THREADS)
    if nthreads == 1:
        # no parallel region: safe from any number of concurrent Python threads
        _resample.bilinear_serial(*args)
        return out
    numba = _resample.numba
    # numba's workqueue layer aborts the process on concurrent parallel launches
    with _resample.PARALLEL_LOCK:
        previous = numba.get_num_threads()
        numba.set_num_threads(nthreads)
        try:
            _resample.bilinear_parallel(*args)
        finally:
            numba.set_num_threads(previous)
    return out


# ---------------------------------------------------------------------------
# BeamWizard
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Jones / Mueller / Stokes conversions
# ---------------------------------------------------------------------------

# S converts Stokes to coherency; Sinv converts coherency to Stokes. Shared by
# mdv_beams_to_bds and the katbeam synthesizer so both beam models go through
# one conversion path -- if this is wrong, the katbeam-vs-JimBeam.I() check in
# tests/test_katbeam_bds.py fails.
STOKES_TO_COHERENCY = np.array([[1, 1, 0, 0], [0, 0, 1, 1j], [0, 0, 1, -1j], [1, -1, 0, 0]])
COHERENCY_TO_STOKES = numpy.linalg.inv(STOKES_TO_COHERENCY)

# Element bookkeeping for resolve_elements(): BDS receptor indices, and the
# output polarization label each receptor maps to when a Jones element is
# rendered as a single-plane cube.
_JONES_MAP = {"X": 0, "Y": 1}
_JONES_OUTPUT_POL = {"X": "I", "Y": "Q"}


def _check_order(order: int) -> None:
    """Refuse a spline order map_coordinates cannot use, before anything is cached."""
    if order not in range(6):
        raise ValueError(f"spline order must be an integer from 0 to 5, got {order!r}")


def jones_to_mueller_cross(j1: np.ndarray, j2: np.ndarray) -> np.ndarray:
    """Outer product of one Jones matrix with the conjugate of another.

    For a baseline between antennas p and q the visibility is
    ``V_pq = J_p X J_q^H``, so the coherency-basis Mueller block is
    ``kron(J_p, conj(J_q))``. When ``j1 is j2`` this is the ordinary
    auto-Mueller of a single Jones cube.

    Args:
        j1: Jones cube of the FIRST antenna, with exactly three leading axes
            then the matrix axes, i.e. (FREQ, Y, X, ROW, COL) with
            ROW == COL == 2.
        j2: Jones cube of the SECOND antenna, same shape as ``j1``.

    Returns:
        (FREQ, Y, X, 4, 4) coherency-basis Mueller matrix. Complex in general;
        real only up to numerical noise when ``j1`` and ``j2`` describe the
        same antenna.
    """
    if j1.shape != j2.shape:
        raise ValueError(f"j1 and j2 must have the same shape, got {j1.shape} and {j2.shape}")
    mshape = list(j1.shape[:-2]) + [4, 4]
    return np.einsum("fyxij,fyxkl->fyxikjl", j1, np.conj(j2)).reshape(mshape)


def jones_to_mueller(jones: np.ndarray) -> np.ndarray:
    """Outer product of a Jones matrix with its own conjugate.

    Thin wrapper over :func:`jones_to_mueller_cross` for the single-telescope
    case. See that function for the axis contract.
    """
    return jones_to_mueller_cross(jones, jones)


def mueller_to_stokes(mueller: np.ndarray) -> np.ndarray:
    """Rotate a coherency-basis Mueller matrix into the Stokes basis.

    The basis matrices are complex128 literals, so they are cast down to the
    input's precision first: the (FREQ, Y, X, 4, 4) Mueller array is the largest
    intermediate in either beam pipeline, and promoting a complex64 input to
    complex128 here doubles its footprint for nothing -- both callers cast the
    result back down to complex64/float32 immediately afterwards.
    """
    if mueller.dtype == np.complex64:
        sinv = COHERENCY_TO_STOKES.astype(np.complex64)
        s = STOKES_TO_COHERENCY.astype(np.complex64)
    else:
        sinv, s = COHERENCY_TO_STOKES, STOKES_TO_COHERENCY
    return sinv @ mueller @ s


# ---------------------------------------------------------------------------
# Baseline-group beam assembly
# ---------------------------------------------------------------------------

# Expected (telescope_p, telescope_q) per group. p is the FIRST antenna of the
# baseline and q the second: for the mixed group that is MeerKAT then
# MeerKAT+, matching MS antenna indexing where MKE antennas follow the
# MeerKAT ones. See docs/wiki/data-model.md.
GROUP_TELESCOPES = {
    "MM": ("MeerKAT", "MeerKAT"),
    "MPM": ("MeerKAT", "MeerKAT Extension"),
    "MPMP": ("MeerKAT Extension", "MeerKAT Extension"),
}

# Channel centres are compared with this absolute tolerance rather than for
# equality: a 1e9 Hz centre round-tripped through float32 moves by ~64 Hz, and
# the narrowest MdV channel is 13.375 MHz, so 1 kHz separates "the same
# channel" from "a different channel" with three orders of magnitude to spare.
FREQ_MATCH_ATOL_HZ = 1.0e3


def _check_group_telescope(bds: xarray.Dataset, expected: str, side: str, group: str) -> None:
    actual = bds.attrs.get("telescope")
    if actual is None:
        log.warning(
            f"BDS for side {side} of group {group} carries no 'telescope' attr, so the pairing "
            f"cannot be verified; assuming it is {expected!r}. Rebuild it with a current "
            f"mdv-beams-to-bds to record provenance."
        )
    elif actual != expected:
        raise ValueError(
            f"group {group!r} expects telescope {expected!r} on side {side}, but that BDS reports telescope {actual!r}"
        )


def _align_group_freqs(bds_p: xarray.Dataset, bds_q: xarray.Dataset):
    """Slice both datasets to their common channels, matching within tolerance."""
    fp = bds_p.coords["FREQ"].values
    fq = bds_q.coords["FREQ"].values
    if fp.shape == fq.shape and np.allclose(fp, fq, rtol=0, atol=FREQ_MATCH_ATOL_HZ):
        return bds_p, bds_q
    hits = np.abs(fp[:, None] - fq[None, :]) <= FREQ_MATCH_ATOL_HZ
    ip, iq = np.nonzero(hits)
    if ip.size == 0:
        raise ValueError(
            f"the two beam datasets have no overlapping channels within {FREQ_MATCH_ATOL_HZ:.0f} Hz: "
            f"side p spans [{fp.min() * 1e-6:.3f}, {fp.max() * 1e-6:.3f}] MHz, "
            f"side q spans [{fq.min() * 1e-6:.3f}, {fq.max() * 1e-6:.3f}] MHz"
        )
    # np.nonzero does not require the match to be injective: two of p's
    # channels can both land on one of q's, which would use that plane twice
    # while leaving both sides the same length -- an alias nothing downstream
    # could notice. Unreachable with MdV spacing (13.375 MHz vs a 1 kHz
    # tolerance), so treat it as a corrupt input rather than something to
    # resolve by picking a nearest match.
    if np.unique(ip).size != ip.size or np.unique(iq).size != iq.size:
        raise ValueError(
            f"ambiguous channel match between the two beam datasets within "
            f"{FREQ_MATCH_ATOL_HZ:.0f} Hz: {ip.size} pairs cover only "
            f"{np.unique(ip).size} (p) and {np.unique(iq).size} (q) distinct channels. "
            f"Channel centres closer together than the match tolerance cannot be paired."
        )
    # The BDS carries a FITS header whose FREQ axis is linear (CRVAL3 + k*CDELT3).
    # A gapped intersection -- q missing an interior channel, say -- cannot be
    # described that way: one CDELT3 misplaces every plane after the gap. Refuse
    # rather than emit a dataset whose documented header contradicts its data.
    kept = fp[ip]
    if kept.size > 2:
        spacing = np.diff(kept)
        if not np.allclose(spacing, spacing[0], rtol=0, atol=FREQ_MATCH_ATOL_HZ):
            raise ValueError(
                f"the common channels of the two beam datasets are unevenly spaced "
                f"({spacing.min() * 1e-6:.3f} to {spacing.max() * 1e-6:.3f} MHz), so the BDS "
                f"FITS header's linear FREQ axis cannot describe them. The two products do not "
                f"share a contiguous channel range; no resampling is performed."
            )
    log.info(f"aligning group beams on {ip.size} common channels of {fp.size} (p) and {fq.size} (q)")
    return bds_p.isel(FREQ=ip), bds_q.isel(FREQ=iq)


def _check_group_grids(bds_p: xarray.Dataset, bds_q: xarray.Dataset) -> None:
    for key in ("x0", "y0", "dx", "dy"):
        if not np.isclose(bds_p.attrs[key], bds_q.attrs[key], rtol=0, atol=1e-9):
            raise ValueError(
                f"the two beam datasets have different {key}: "
                f"{bds_p.attrs[key]} (p) vs {bds_q.attrs[key]} (q); spatial grids differ"
            )
    for axis in ("X", "Y"):
        ap, aq = bds_p.coords[axis].values, bds_q.coords[axis].values
        if ap.shape != aq.shape or not np.allclose(ap, aq, rtol=0, atol=1e-9):
            raise ValueError(
                f"the two beam datasets have different {axis} axes "
                f"({ap.shape} vs {aq.shape}); spatial grids differ. Group beams require a "
                f"matched pair from the same MdV generation; no resampling is performed."
            )


def _build_group_bds(bds_p: xarray.Dataset, bds_q: xarray.Dataset, group: str) -> xarray.Dataset:
    """Assemble an in-memory BDS for a baseline group from two single-telescope BDSs.

    ``bds_p`` is the FIRST antenna of the baseline and ``bds_q`` the second, so
    the coherency-basis block is ``kron(J_p, conj(J_q))``. For the mixed group
    that block is genuinely complex and is kept as complex64; when both sides
    are the same telescope it is real up to numerical noise and the Stokes
    variables take the real part, exactly as a single-telescope BDS does.

    ``jones``/``njones`` are carried through only when both sides are the same
    telescope: a cross baseline has no single Jones matrix.
    """
    if group not in GROUP_TELESCOPES:
        raise ValueError(f"group must be one of {tuple(GROUP_TELESCOPES)}, got {group!r}")
    expected_p, expected_q = GROUP_TELESCOPES[group]
    _check_group_telescope(bds_p, expected_p, "p", group)
    _check_group_telescope(bds_q, expected_q, "q", group)
    _check_group_grids(bds_p, bds_q)
    bds_p, bds_q = _align_group_freqs(bds_p, bds_q)

    same_telescope = expected_p == expected_q
    freqs = bds_p.coords["FREQ"].values
    degs_x = bds_p.coords["X"].values
    degs_y = bds_p.coords["Y"].values
    scoords = dict(stokes_i=list("IQUV"), stokes_j=list("IQUV"), X=degs_x, Y=degs_y, FREQ=freqs)
    sdims = ("stokes_i", "stokes_j", "FREQ", "Y", "X")

    data_vars = {}
    for jvar, mvar, svar in (("jones", "mueller", "stokes"), ("njones", "nmueller", "nstokes")):
        # BDS Jones is (receptor_i, receptor_j, FREQ, Y, X); the Mueller helpers
        # want the matrix axes last.
        jp = bds_p[jvar].values.transpose(2, 3, 4, 0, 1)
        jq = bds_q[jvar].values.transpose(2, 3, 4, 0, 1)
        m = jones_to_mueller_cross(jp, jq)
        s = mueller_to_stokes(m).transpose(3, 4, 0, 1, 2)
        data_vars[mvar] = xarray.DataArray(m.transpose(3, 4, 0, 1, 2).astype(np.complex64), dims=sdims, coords=scoords)
        s = s.real.astype(np.float32) if same_telescope else s.astype(np.complex64)
        data_vars[svar] = xarray.DataArray(s, dims=sdims, coords=scoords)

    if same_telescope:
        jcoords = dict(receptor_i=[0, 1], receptor_j=[0, 1], X=degs_x, Y=degs_y, FREQ=freqs)
        jdims = ("receptor_i", "receptor_j", "FREQ", "Y", "X")
        for jvar in ("jones", "njones"):
            data_vars[jvar] = xarray.DataArray(bds_p[jvar].values, dims=jdims, coords=jcoords)

    xds = xarray.Dataset(data_vars)
    xds.attrs.update(bds_p.attrs)
    # fits_header is part of the BDS contract, so it must describe the data
    # actually present: a frequency intersection leaves p's NAXIS3/CRVAL3/CDELT3
    # describing the unsliced cube. Copy before editing -- attrs.update() above
    # aliases the opened store's dict.
    hdr = dict(xds.attrs.get("fits_header", {}))
    if hdr:
        hdr["NAXIS3"] = len(freqs)
        hdr["CRVAL3"] = float(freqs[0])
        if len(freqs) > 1:
            hdr["CDELT3"] = float(freqs[1] - freqs[0])
        xds.attrs["fits_header"] = hdr
    if not same_telescope:
        # Side p's single-telescope provenance would be misleading on a cross
        # block; telescope_p/telescope_q below carry both sides instead.
        for key in ("telescope", "antenna", "source_file", "source_doc"):
            xds.attrs.pop(key, None)
    xds.attrs.update(
        freqs=freqs,
        group=group,
        telescope_p=bds_p.attrs.get("telescope", expected_p),
        telescope_q=bds_q.attrs.get("telescope", expected_q),
    )
    return xds


def resolve_elements(
    beam_type: str,
    elements: Optional[List[str]],
    output_pol: Optional[List[str]],
) -> Tuple[list, list]:
    """Resolve the (ij_list, output_pol) pair for a beam_type and its elements.

    Shared by every core module that renders selected BDS variables, so the
    element grammar and its error messages stay identical across output
    formats (see ``core/bds_to_xradio.py`` and ``core/bds_to_fits.py``).

    - ``stokes``/``nstokes``: IQUV element pairs; default ``["II"]``; the output
      polarization label is the output Stokes (``e[1]``) for backward compatibility.
    - ``mueller``/``nmueller``: complex coherency Mueller, same IQUV labels; default
      ``["II"]``; labelled by the full 2-char element (e.g. ``"IQ"``) so a 16-term
      cube has unique polarization labels.
    - ``jones``/``njones``: XY element pairs; default ``["XX"]``; labelled via
      ``{X: I, Y: Q}``.
    """
    elements = list(elements) if elements else []
    output_pol = list(output_pol) if output_pol else []
    ij_list: list = []
    output_pol_auto: list = []

    if beam_type in ("nstokes", "stokes", "mueller", "nmueller"):
        if not elements:
            elements = ["II"]
        label_by_element = beam_type in ("mueller", "nmueller")
        for e in elements:
            if len(e) != 2 or e[0] not in "IQUV" or e[1] not in "IQUV":
                raise ValueError(f"Invalid Stokes matrix element '{e}'")
            ij_list.append(tuple(e))
            output_pol_auto.append(e if label_by_element else e[1])
    elif beam_type in ("njones", "jones"):
        if not elements:
            elements = ["XX"]
        for e in elements:
            if len(e) != 2 or e[0] not in "XY" or e[1] not in "XY":
                raise ValueError(f"Invalid Jones matrix element '{e}'")
            ij_list.append(tuple(_JONES_MAP[c] for c in e))
            output_pol_auto.append(_JONES_OUTPUT_POL[e[1]])
    else:
        raise ValueError(
            f"Unknown beam_type '{beam_type}', expected 'nstokes', 'stokes', "
            f"'mueller', 'nmueller', 'njones', or 'jones'"
        )

    if not output_pol:
        output_pol = output_pol_auto
    elif len(output_pol) != len(output_pol_auto):
        raise ValueError("Length of output_pol must match length of elements")
    return ij_list, output_pol


class BeamWizard(object):
    """Attaches to a beam dataset and provides beam-interpolation conveniences.

    ``beam_model`` selects the source: ``"mdv"`` (default) opens a BDS zarr of
    MdV holographic beams, ``"katbeam"`` synthesizes one analytically from
    katbeam with no download and nothing on disk (see
    ``katbeam_bds.synthesize_katbeam_bds``, and ``npix``/``fov_deg``/``num_freq``
    which only apply to it). A katbeam dataset carries only the normalised
    variables, since katbeam beams are on-axis normalised by construction.

    ``group`` selects a baseline group instead of a single telescope: ``"MM"``
    (MeerKAT-MeerKAT), ``"MPM"`` (MeerKAT-MeerKAT+) or ``"MPMP"``
    (MeerKAT+-MeerKAT+). It requires ``band`` (currently only ``"L"``), is
    mutually exclusive with ``bds_name`` and with ``beam_model="katbeam"``, and
    switches to the MdV-2026 beam generation so all three groups are mutually
    consistent. The mixed group's ``stokes``/``nstokes`` are complex64 and its
    ``jones``/``njones`` are absent, since a cross baseline has no single Jones
    matrix. With ``group=None`` (the default) nothing changes.

    ``image_name`` is optional. Without an image the wizard runs in BDS-only
    mode: ``interpolate_beam`` and the prefilter/frequency helpers work, but
    ``pointing_centre``/``phase_centre``/``wcs``/``l_grid``/``m_grid`` raise
    ``RuntimeError`` and ``times`` is ``None``. Call ``attach_image(image_name)``
    to populate all image-derived state from a FITS/xradio image, or
    ``set_pointing_centre(pointing_centre)`` to supply just a pointing centre
    (e.g. for beam gain at a fixed source).

    Two directions matter and may differ. The **pointing centre** is where the
    dishes track; the beam is centred on it and turns about it with parallactic
    angle. The **phase centre** is the tangent point that image or model ``l``/``m``
    are measured from. An attached image sets the phase centre (its reference
    direction). The pointing defaults to the original HCI field direction if
    present, otherwise the phase centre. Override it with ``set_pointing_centre``
    or a method's ``pointing_centre=``. The render methods
    take ``phase_centre=`` too and map ``l``/``m`` onto the pointing centre's SIN
    plane before evaluating the beam; when the two coincide nothing is mapped.

    ``freq_extrapolation`` sets what happens to a requested frequency outside
    the BDS ``FREQ`` range. ``"raise"`` (default) refuses it. ``"scale"``
    evaluates it on the nearest edge plane ``nu_e`` with the pixel offsets from
    ``(x0, y0)`` scaled by ``nu / nu_e`` (the beam scales as lambda/D), logging
    one warning per wizard, as long as it lies within ``max_freq_extrapolation``
    Hz of the edge (default: one BDS channel spacing, which reaches the receiver
    band edges of every MdV product); further out it still raises. ``"scale"``
    is refused for ``beam_model="katbeam"``. ``freq_range`` and ``check_freqs``
    expose the evaluable range so callers can validate up front.

    ``flip_y`` (class attribute, default ``False``) flips the supplied beam
    patterns vertically in the beam frame, after the parallactic rotation, in
    the renders and in ``get_source_coordinates`` alike. The MdV arrays store
    ``m`` ascending (+m up, de Villiers & Cotton 2022 Eqs 1-2), so the
    patterns are used as supplied; ``docs/beam_orientation_diagram.pdf``'s
    "flip patterns vertically" describes the figure, not the array (issue
    #9). Set ``wizard.flip_y = True`` to reproduce the 0.4.0rc1/rc2 default.
    See ``docs/wiki/beam-orientation.md``.
    """

    flip_y: bool = False

    def __init__(
        self,
        bds_name: Optional[str] = None,
        image_name: Optional[str] = None,
        *,
        band: Optional[str] = None,
        group: Optional[str] = None,
        beam_model: str = "mdv",
        npix: Optional[int] = None,
        fov_deg: Optional[float] = None,
        num_freq: Optional[int] = None,
        freq_extrapolation: str = "raise",
        max_freq_extrapolation: Optional[float] = None,
    ):
        if beam_model not in ("mdv", "katbeam"):
            raise ValueError(f"beam_model must be 'mdv' or 'katbeam', got {beam_model!r}")
        if freq_extrapolation not in ("raise", "scale"):
            raise ValueError(f"freq_extrapolation must be 'raise' or 'scale', got {freq_extrapolation!r}")
        if freq_extrapolation == "scale" and beam_model == "katbeam":
            raise ValueError(
                "freq_extrapolation='scale' is not available for beam_model='katbeam': katbeam "
                "refuses frequencies outside its own table by design, so there is no edge plane "
                "to extrapolate from. Use freq_extrapolation='raise' (the default) with katbeam."
            )
        if max_freq_extrapolation is not None and max_freq_extrapolation < 0:
            raise ValueError(f"max_freq_extrapolation must be >= 0 Hz, got {max_freq_extrapolation!r}")
        self.freq_extrapolation = freq_extrapolation
        self._freq_extrapolation_warned = False
        if group is not None:
            if group not in GROUP_TELESCOPES:
                raise ValueError(f"group must be one of {tuple(GROUP_TELESCOPES)}, got {group!r}")
            if beam_model != "mdv":
                raise ValueError(
                    f"group={group!r} is not available for beam_model={beam_model!r}: katbeam "
                    "provides only per-correlation power beams and has no MeerKAT+ model."
                )
        self.beam_model = beam_model
        self.group = group
        self.telescope_p = None
        self.telescope_q = None
        self.log = log

        if beam_model == "katbeam":
            # katbeam is analytic: there is nothing to download and nothing on
            # disk, so a BDS path is meaningless here.
            if bds_name is not None:
                raise ValueError(
                    "beam_model='katbeam' takes a band, not a bds_name: the beams are "
                    "synthesized analytically and no BDS is read."
                )
            if band is None:
                raise ValueError("beam_model='katbeam' requires band (one of U, L, S0..S4)")
            from meerkat_beams.katbeam_bds import synthesize_katbeam_bds

            self.bds = synthesize_katbeam_bds(band, npix=npix, fov_deg=fov_deg, num_freq=num_freq)
        elif group is not None:
            if bds_name is not None:
                raise ValueError(
                    "group and bds_name are mutually exclusive: a baseline group is assembled "
                    "from a matched pair of cached beam datasets, so pass band= instead"
                )
            if band is None:
                raise ValueError("group requires band")
            if npix is not None or fov_deg is not None or num_freq is not None:
                raise ValueError("npix, fov_deg and num_freq only apply to beam_model='katbeam'")
            from meerkat_beams import cache

            require_zarr_xarray_compat()  # before a cold cache downloads the inputs
            path_p, path_q = cache.ensure_group_bds(band, group)
            log.info(f"opening group {group} beam datasets: p={path_p}, q={path_q}")
            ds_p = xarray.open_zarr(path_p)
            ds_q = ds_p if path_q == path_p else xarray.open_zarr(path_q)
            self.bds = _build_group_bds(ds_p, ds_q, group)
            self.telescope_p = self.bds.attrs["telescope_p"]
            self.telescope_q = self.bds.attrs["telescope_q"]
        else:
            if (bds_name is None) == (band is None):
                raise ValueError("exactly one of bds_name or band must be provided")
            if npix is not None or fov_deg is not None or num_freq is not None:
                raise ValueError("npix, fov_deg and num_freq only apply to beam_model='katbeam'")
            require_zarr_xarray_compat()  # before a cold cache downloads the inputs
            if band is not None:
                from meerkat_beams import cache

                bds_name = cache.ensure_band_bds(band)
            log.info(f"opening BDS {bds_name}")
            self.bds = xarray.open_zarr(bds_name)
        freqs = self.bds.coords["FREQ"].values
        log.info(f"frequency range is {freqs[0] * 1e-6:.0f} to {freqs[-1] * 1e-6:.0f} MHz")
        if max_freq_extrapolation is None:
            # one channel reaches the receiver band edge on every MdV product (D19)
            max_freq_extrapolation = float(np.diff(freqs).max()) if len(freqs) > 1 else 0.0
        self.max_freq_extrapolation = float(max_freq_extrapolation)
        self.index_to_freq = scipy.interpolate.interp1d(np.arange(len(freqs)), freqs)
        self.freq_to_index = scipy.interpolate.interp1d(freqs, np.arange(len(freqs)))

        # location could be made configurable
        self.default_location = EarthLocation.of_site("MeerKAT")
        log.info(f"location is MeerKAT ({self.default_location})")
        self._prefilters = {}

        # Image-derived state; unset until an image is attached or a pointing
        # centre is supplied. See attach_image() / set_pointing_centre().
        self._wcs = None
        self._pointing_centre = None
        self._pointing_override = None
        self._pointing_error = None
        self._phase_centre = None
        self._times = None
        self._l_grid = None
        self._m_grid = None

        if image_name is not None:
            self.attach_image(image_name)
        else:
            log.warning(
                "BeamWizard constructed without an image: operating in BDS-only mode. "
                "Methods needing a pointing centre, time axis, or default l/m grid "
                "(get_source_coordinates, get_rotation_averaged_beam, get_time_freq_beam) "
                "will raise until you call attach_image(image_name) or "
                "set_pointing_centre(pointing_centre=...)."
            )

    @property
    def pointing_centre(self) -> SkyCoord:
        """Explicit pointing, original HCI field direction, or the image phase centre, in that order."""
        if self._pointing_override is not None:
            return self._pointing_override
        if self._pointing_error is not None:
            raise ValueError(self._pointing_error)
        if self._pointing_centre is not None:
            return self._pointing_centre
        if self._phase_centre is not None:
            return self._phase_centre
        raise RuntimeError(
            "BeamWizard.pointing_centre is unavailable: this wizard was constructed without an image. "
            "Call attach_image(image_name) or set_pointing_centre(pointing_centre=...) first."
        )

    @property
    def phase_centre(self) -> SkyCoord:
        """Tangent point of the attached image's l/m grid; the pointing centre if no image is attached."""
        if self._phase_centre is not None:
            return self._phase_centre
        if self._pointing_override is not None:
            return self._pointing_override
        raise RuntimeError(
            "BeamWizard.phase_centre is unavailable: this wizard was constructed without an image. "
            "Call attach_image(image_name) or set_pointing_centre(pointing_centre=...) first."
        )

    @property
    def wcs(self):
        if self._wcs is None:
            raise RuntimeError(
                "BeamWizard.wcs is unavailable: this wizard was constructed without an image. "
                "Call attach_image(image_name) first."
            )
        return self._wcs

    @property
    def l_grid(self):
        if self._l_grid is None:
            raise RuntimeError(
                "BeamWizard.l_grid is unavailable: this wizard was constructed without an image. "
                "Call attach_image(image_name) first, or pass l/m explicitly."
            )
        return self._l_grid

    @property
    def m_grid(self):
        if self._m_grid is None:
            raise RuntimeError(
                "BeamWizard.m_grid is unavailable: this wizard was constructed without an image. "
                "Call attach_image(image_name) first, or pass l/m explicitly."
            )
        return self._m_grid

    @property
    def times(self):
        # None is a valid state (FITS images and BDS-only wizards have no time
        # axis). Callers handle None by requiring an explicit times= argument.
        return self._times

    def attach_image(self, image_name: str) -> None:
        """Attach an image (FITS or xradio zarr), populating the phase centre,
        time axis, and default l/m grid from its WCS.

        May be called after construction to upgrade a BDS-only wizard, or to
        swap the image on an existing wizard. An explicit pointing survives
        a swap. HCI cubes with multiple pointings require an override.
        """
        image_name = str(image_name)  # accept path-like, e.g. the CLI's UPath (#38)
        ds = None
        time_dim = "TIME"
        times = None
        if image_name.endswith(".fits"):
            log.info(f"obtaining WCS from FITS image {image_name}")
            with fits.open(image_name) as hdul:
                fitshdr = hdul[0].header
        elif is_zarr_group(image_name):
            require_readable_zarr(image_name)
            log.info(f"obtaining WCS from dataset {image_name}")
            ds = xarray.open_zarr(image_name, chunks=None)
            if "fits_header" in ds.attrs:
                fitshdr = fits.Header(dict(ds.attrs["fits_header"]))
            elif "coordinate_system_info" in ds.attrs:
                fitshdr = _hci_xradio_header(ds)
                time_dim = "time"
            else:
                raise ValueError("Expected an HCI image with fits_header or coordinate_system_info")
            times = Time(ds.coords[time_dim].values / 86400, format="mjd")
            log.info(f"time axis is {times[0].iso} to {times[-1].iso}")
        else:
            raise RuntimeError(f"unable to determine type of image {image_name}")
        wcs = WCS(fitshdr)
        # drop WCS axes >2
        while len(wcs.axis_type_names) > 2:
            log.debug(f"dropping WCS axis {wcs.axis_type_names[-1]}")
            wcs = wcs.dropaxis(len(wcs.axis_type_names) - 1)
        # Construct default l/m grid from image pixels
        nx, ny = fitshdr["NAXIS1"], fitshdr["NAXIS2"]
        crpix1, crpix2 = fitshdr["CRPIX1"], fitshdr["CRPIX2"]
        cdelt1, cdelt2 = fitshdr["CDELT1"], fitshdr["CDELT2"]
        phase = wcs.pixel_to_world(crpix1 - 1, crpix2 - 1)
        log.info(f"image phase centre is at {phase}")
        # Keep the image default separate so clearing an override restores
        # this image's pointing, including a refusal for a multi-field cube.
        try:
            self._pointing_centre = _hci_pointing(ds, time_dim, phase) if ds is not None else None
            self._pointing_error = None
        except ValueError as err:
            # Callers can still set a pointing after attachment or per call.
            self._pointing_centre = None
            self._pointing_error = f"{err}. Supply pointing_centre or --pointing-centre explicitly."
        if self._pointing_override is not None:
            log.info(f"keeping explicit pointing centre {self._pointing_override}")
        elif self._pointing_error is not None:
            log.warning(self._pointing_error)
        elif self._pointing_centre is not None:
            log.info(f"pointing centre from orig_phase_dir_ra and orig_phase_dir_dec is {self._pointing_centre}")
        else:
            log.info("pointing centre defaults to the image phase centre")
        self._wcs = wcs
        self._times = times
        self._phase_centre = phase
        # l/m are offsets from center in degrees (l increases east, m north)
        self._l_grid = (np.arange(nx) - (crpix1 - 1)) * cdelt1
        self._m_grid = (np.arange(ny) - (crpix2 - 1)) * cdelt2
        log.info(
            f"default l/m grid: {nx}x{ny} pixels, "
            f"l=[{self._l_grid[0]:.4f}, {self._l_grid[-1]:.4f}], "
            f"m=[{self._m_grid[0]:.4f}, {self._m_grid[-1]:.4f}] deg"
        )

    def set_pointing_centre(self, pointing_centre: Optional[SkyCoord], times: Optional[Time] = None) -> None:
        """Set the pointing centre — and optionally the time axis.

        Works with or without an attached image. Without one, use it for
        workflows that only need beam values at explicit source positions (e.g.
        beam gain at a calibrator); the WCS and default l/m grid stay
        unavailable, so methods that fall back to the image grid still require
        explicit l/m. With one, it overrides the image-derived pointing,
        and the image grid is then mapped onto the pointing centre's SIN
        plane by the render methods. ``pointing_centre`` is an astropy
        ``SkyCoord`` or ``None`` to clear the override. ``times`` is an astropy ``Time``.
        """
        self._pointing_override = pointing_centre
        if times is not None:
            self._times = times
        if pointing_centre is None:
            log.info("cleared pointing centre override")
        else:
            log.info(f"pointing centre set to {pointing_centre}")

    def _phase_rotation(self, pointing_centre: Optional[SkyCoord], phase_centre: Optional[SkyCoord]) -> np.ndarray:
        """``sky_rotation_matrix`` for one call: the l/m grid's phase centre onto the pointing centre.

        ``phase_centre`` defaults to the stored one (an attached image's) and
        ``pointing_centre`` to ``self.pointing_centre``. With no phase centre
        either way, l/m are already about the pointing centre and the result is
        exactly the identity without a pointing centre being needed at all (so
        ``average="azimuth"`` keeps working on a bare wizard). Nothing is stored.
        """
        if phase_centre is None:
            phase_centre = self._phase_centre
        if phase_centre is None:
            return np.eye(3)
        pointing = self.pointing_centre if pointing_centre is None else pointing_centre
        return sky_rotation_matrix(pointing, phase_centre)

    def _effective_phase_centre(
        self, pointing_centre: Optional[SkyCoord], phase_centre: Optional[SkyCoord]
    ) -> SkyCoord:
        """The phase centre a render's l/m are about: the argument, else the stored one, else the pointing."""
        if phase_centre is not None:
            return phase_centre
        if self._phase_centre is not None:
            return self._phase_centre
        return self.pointing_centre if pointing_centre is None else pointing_centre

    def _to_pointing_frame(self, ll: np.ndarray, mm: np.ndarray, rotation: np.ndarray):
        """``phase_to_pointing_lm`` without the mask, and a no-op (same arrays) for the identity."""
        if np.array_equal(rotation, np.eye(3)):
            return ll, mm
        lp, mp, _ = phase_to_pointing_lm(ll, mm, rotation)
        return lp, mp

    def _get_prefilter(self, var: str, i: Union[str, int], j: Union[str, int], order: int = 3, verbose=1):
        # order is included in the cache key: spline_filter coefficients depend on
        # the spline order, so callers requesting different orders must not collide.
        key = var, i, j, order
        _check_order(order)
        if var not in self.bds:
            available = sorted(self.bds.data_vars)
            if self.beam_model == "katbeam" and var in ("jones", "stokes", "mueller"):
                raise ValueError(
                    f"var={var!r} is not available for beam_model='katbeam' (katbeam "
                    f"beams are on-axis normalised by construction; use 'n{var}'). "
                    f"Available: {', '.join(available)}."
                )
            if self.group is not None and var in ("jones", "njones"):
                raise ValueError(
                    f"var={var!r} is not available for group={self.group!r}: a cross baseline has "
                    f"no single Jones matrix, only the Mueller/Stokes outer product. "
                    f"Available: {', '.join(available)}."
                )
            raise ValueError(f"var={var!r} is not in this beam dataset. Available: {', '.join(available)}.")
        if key not in self._prefilters:
            if verbose > 0:
                self.log.debug(f"computing spline prefilter for {var}[{i},{j}] (order={order})")
            da = self.bds[var]
            # Use the variable's actual first two dims (receptor_i/j or stokes_i/j)
            sel = {da.dims[0]: i, da.dims[1]: j}
            # Mirror the variable's dtype: float32 for real beams (stokes/nstokes),
            # complex64 for complex ones (jones/njones/mueller/nmueller). Passing a
            # real output dtype for complex input makes scipy implicitly promote it
            # (UserWarning, version-dependent), so pick the dtype explicitly here.
            out_dtype = np.complex64 if np.iscomplexobj(da) else np.float32
            if order <= 1:
                # nearest and linear interpolation take the samples themselves;
                # spline_filter only accepts orders 2-5
                self._prefilters[key] = np.asarray(da.sel(**sel).values, dtype=out_dtype)
            else:
                self._prefilters[key] = spline_filter(da.sel(**sel), order=order, output=out_dtype)
        return self._prefilters[key]

    def lm_to_pixel(self, l, m, angle=None) -> Tuple[np.ndarray, np.ndarray]:
        """Map ``(l, m)`` offsets from the pointing centre, in degrees, to BDS pixel coordinates.

        With ``angle`` (radians, the parallactic angle) the sky-frame offsets
        are first taken into the beam frame, ``(l, m) -> (m sin a - l cos a,
        l sin a + m cos a)``. That map is a rotation combined with a flip of
        ``l`` (its determinant is -1), so ``angle=0`` gives ``(-l, m)`` and is
        NOT the same as ``angle=None``, which applies no transform at all.
        With ``flip_y`` (off by default) the beam-frame ``m`` is then negated,
        flipping the supplied pattern vertically, so ``angle=0`` gives
        ``(-l, -m)``. ``angle=None`` is never flipped: it is the plain
        degrees-to-pixel scaling that ``get_source_coordinates`` (which applies
        ``flip_y`` itself, beforehand) and ``bds_to_fits`` use in the BDS's own
        frame.

        This is the only place the sky-to-beam transform of the rendered beams
        (``get_rotation_averaged_beam``, ``get_time_freq_beam``) and the
        degrees-to-pixel scaling are written down. ``get_source_coordinates``
        derives its beam-frame offsets separately, from a separation and
        position angle, applies the same ``flip_y`` and uses this method for
        the scaling only. The
        orientation convention is still provisional, see
        ``docs/wiki/beam-orientation.md``.

        Returns ``(xp, yp)``, each shaped like its input, ready to be stacked
        into the ``xpyp`` argument of ``interpolate_beam``.
        """
        if angle is not None:
            l, m = m * np.sin(angle) - l * np.cos(angle), l * np.sin(angle) + m * np.cos(angle)
            if self.flip_y:
                m = -m
        xp = l / self.bds.attrs["dx"] + self.bds.attrs["x0"]
        yp = m / self.bds.attrs["dy"] + self.bds.attrs["y0"]
        return xp, yp

    def _resolve_times(self, times: Optional[Time]) -> Time:
        """``times`` if given, else the attached image's time axis; raises if there is neither."""
        if times is None:
            if self.times is None:
                raise RuntimeError(
                    "explicit times must be supplied, since BeamWizard was constructed without observational time info"
                )
            times = self.times
        return times

    def _parallactic_angles(
        self, times: Time, loc: Optional[EarthLocation] = None, pointing_centre: Optional[SkyCoord] = None
    ) -> np.ndarray:
        """Parallactic angle of the pointing centre at each time, in radians.

        ``pointing_centre=None`` uses the wizard's own pointing centre (which
        raises if there is none). A supplied one is used here and nowhere else:
        nothing is stored, so one wizard can serve many pointings.
        """
        frame = AltAz(obstime=times, location=self.default_location if loc is None else loc)
        altaz_centre = (self.pointing_centre if pointing_centre is None else pointing_centre).transform_to(frame)
        # position angle from the centre to the north celestial pole
        ncp = SkyCoord(ra=0 * u.deg, dec=90 * u.deg)
        return altaz_centre.position_angle(ncp.transform_to(frame)).rad

    def get_source_coordinates(
        self,
        srcpos: SkyCoord,
        times: Optional[Time] = None,
        loc: Optional[EarthLocation] = None,
        signs=(1, 1),
        swap=False,
        pointing_centre: Optional[SkyCoord] = None,
    ):
        """Derive the in-beam coordinates (beam pixels) of a sky position at each time.

        The offsets are taken in the beam frame from the alt-az separation and
        position angle, then ``signs``/``swap`` apply, then ``flip_y`` negates
        the beam-frame ``m`` exactly as ``lm_to_pixel``'s ``angle`` path does
        for the renders, so ``get_time_variable_beamgain`` samples the pixel
        ``get_rotation_averaged_beam`` would at the same time.

        ``pointing_centre=None`` uses the wizard's own pointing centre (which
        raises if there is none). A supplied one is used for this call only and
        is not stored, so one wizard can serve many pointings, as for
        ``_parallactic_angles``.
        """
        if loc is None:
            loc = self.default_location
        times = self._resolve_times(times)
        # convert positions to alt-az
        frame = AltAz(obstime=times, location=loc)
        altaz_src = srcpos.transform_to(frame)
        altaz_centre = (self.pointing_centre if pointing_centre is None else pointing_centre).transform_to(frame)
        # get angle and separation of source w.r.t. centre
        angles = altaz_centre.position_angle(altaz_src)
        seps = altaz_centre.separation(altaz_src)
        # convert to pixel position
        # confused about angles, but experiments show that 0 is up and +90 is right
        x = signs[0] * seps.deg * np.sin(angles.rad)
        y = signs[1] * seps.deg * np.cos(angles.rad)
        if swap:
            x, y = y, x
        # the same vertical flip lm_to_pixel's angle path gives the renders, so a
        # point gain samples the pixel the rendered maps do
        if self.flip_y:
            y = -y
        return np.array(self.lm_to_pixel(x, y)), seps, angles

    @property
    def freq_range(self) -> Tuple[float, float]:
        """Range of frequencies (Hz) this wizard evaluates: the BDS range, widened by the margin under 'scale'."""
        bds_freqs = self.bds.coords["FREQ"].values
        fmin, fmax = float(bds_freqs.min()), float(bds_freqs.max())
        if self.freq_extrapolation == "scale":
            return fmin - self.max_freq_extrapolation, fmax + self.max_freq_extrapolation
        return fmin, fmax

    def check_freqs(self, freq) -> np.ndarray:
        """Return ``freq`` as a float array, raising ValueError if any value is outside ``freq_range``."""
        freq = np.asarray(freq, dtype=float)
        if not np.isfinite(freq).all():
            # NaN would make the range comparisons below False and slip through
            raise ValueError(f"requested frequencies must be finite, got {freq}")
        bds_freqs = self.bds.coords["FREQ"].values
        fmin, fmax = float(bds_freqs.min()), float(bds_freqs.max())
        lo, hi = self.freq_range
        # the widened bounds tolerate round-off: the 2026 bottom edge lands exactly on the margin
        slack = FREQ_MATCH_ATOL_HZ if self.freq_extrapolation == "scale" else 0.0
        if freq.size and (freq.min() < lo - slack or freq.max() > hi + slack):
            margin = (
                f" (extrapolation margin ±{self.max_freq_extrapolation * 1e-6:.3f} MHz)"
                if self.freq_extrapolation == "scale"
                else ""
            )
            raise ValueError(
                f"requested frequencies [{freq.min() * 1e-6:.3f}, {freq.max() * 1e-6:.3f}] MHz "
                f"fall outside the BDS frequency range [{fmin * 1e-6:.3f}, {fmax * 1e-6:.3f}] MHz{margin}"
            )
        return freq

    def interpolate_beam(
        self,
        xpyp: np.ndarray,
        freq: Union[List[float], np.ndarray],
        var: str = "nstokes",
        i="I",
        j="I",
        order: int = 3,
    ):
        # beam is I,J,FREQ,Y,X
        freq = self.check_freqs(freq)
        bds_freqs = self.bds.coords["FREQ"].values
        f_eval = np.clip(freq, bds_freqs.min(), bds_freqs.max())
        scale = freq / f_eval if freq.size else freq  # exactly 1.0 in range
        out = scale != 1.0
        nfreq = len(freq)
        n_xy = xpyp.shape[1]
        x_grid = np.broadcast_to(xpyp[0], (nfreq, n_xy))
        y_grid = np.broadcast_to(xpyp[1], (nfreq, n_xy))
        if out.any():
            # lambda/D: the beam at nu is the edge plane nu_e with offsets scaled by nu/nu_e.
            # Only out-of-range rows are rewritten, so in-range results stay bit-identical.
            if not self._freq_extrapolation_warned:
                self.log.warning(
                    f"requested frequencies [{freq.min() * 1e-6:.3f}, {freq.max() * 1e-6:.3f}] MHz extend "
                    f"beyond the BDS frequency range [{bds_freqs.min() * 1e-6:.3f}, {bds_freqs.max() * 1e-6:.3f}] "
                    f"MHz; extrapolating with freq_extrapolation='scale' (lambda/D scaling of the edge plane, "
                    f"margin ±{self.max_freq_extrapolation * 1e-6:.3f} MHz). Logged once per BeamWizard."
                )
                self._freq_extrapolation_warned = True
            x0, y0 = self.bds.attrs["x0"], self.bds.attrs["y0"]
            x_grid = x_grid.copy()
            y_grid = y_grid.copy()
            x_grid[out] = x0 + (xpyp[0] - x0) * scale[out, None]
            y_grid[out] = y0 + (xpyp[1] - y0) * scale[out, None]
        freq = self.freq_to_index(f_eval)
        freq_grid = np.broadcast_to(freq[:, None], (nfreq, n_xy))
        coords = np.array([freq_grid, y_grid, x_grid])
        # prefilter=False because _get_prefilter already applied spline_filter;
        # mode="constant", cval=0.0 makes the off-cube extrapolation policy explicit.
        return map_coordinates(
            self._get_prefilter(var, i, j, order=order),
            coords,
            order=order,
            prefilter=False,
            mode="constant",
            cval=0.0,
        )

    def _resolve_freqs(
        self, freq: Optional[np.ndarray] = None, num_freq: Optional[int] = None, spi: Optional[float] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Resolve frequency array and compute spectral weights.

        Helper method that determines which frequencies to use and optionally
        computes spectral weights based on a spectral index.

        Args:
            freq: Explicit frequency array in Hz. If None, uses beam dataset frequencies.
            num_freq: Number of linearly spaced frequencies between min and max
                      beam frequencies. Mutually exclusive with freq.
            spi: Spectral index for computing frequency weights as (freq/freq[0])^spi.
                 If None, no weights are computed.

        Returns:
            Tuple of (frequencies, weights) where:
                - frequencies: 1D array of frequencies in Hz
                - weights: 1D array of normalized spectral weights, or None if spi is None

        Raises:
            ValueError: If both freq and num_freq are specified.
        """
        if freq is not None and num_freq is not None:
            raise ValueError("freq and num_freq are mutually exclusive")
        if freq is None:
            bds_freqs = self.bds.coords["FREQ"].values
            if num_freq is not None:
                freq = np.linspace(bds_freqs[0], bds_freqs[-1], num_freq)
            else:
                freq = bds_freqs
        if spi is not None:
            norm_weights = (freq / freq[0]) ** spi
            norm_weights /= norm_weights.sum()
        else:
            norm_weights = None
        return freq, norm_weights

    def get_time_variable_beamgain(
        self,
        coord: SkyCoord,
        times: Optional[Time] = None,
        loc: Optional[EarthLocation] = None,
        freq: Optional[np.ndarray] = None,
        num_freq: Optional[int] = None,
        spi: Optional[float] = None,
        var: str = "nstokes",
        i: str = "I",
        j: str = "I",
        pointing_centre: Optional[SkyCoord] = None,
    ) -> np.ndarray:
        """
        Compute time-variable beam gain for a source at fixed sky coordinates.

        Given a source position, computes the beam gain at that source as a function
        of time. As the parallactic angle changes, the source traces a path through
        the beam, and this method returns the beam value along that path.

        Args:
            coord: Source sky coordinate (RA/Dec)
            times: Times to sample. If None, uses times from image/dataset.
            loc: Observer location. If None, uses MeerKAT.
            freq: Explicit frequency array in Hz. If None, uses beam dataset frequencies.
            num_freq: Number of linearly spaced frequencies. Mutually exclusive with freq.
            spi: Spectral index. If provided, returns frequency-averaged beam gain
                 weighted by (freq/freq[0])^spi.
            var: Beam variable to interpolate ('nstokes', 'stokes', 'njones', 'jones')
            i, j: Stokes or Jones indices (e.g., "I", "Q", 0, 1)
            pointing_centre: Where the dishes point. If None (default), uses the
                    wizard's pointing_centre, which raises if unavailable.
                    A supplied SkyCoord is used for this call only and is not
                    stored, so one wizard can serve many pointings (for example
                    every snapshot of an on-the-fly scan).

        Returns:
            Beam gain values as np.ndarray:
                - If spi is None: shape (NFREQ, NTIME) - beam gain per frequency and time
                - If spi is not None: shape (NTIME,) - frequency-averaged beam gain per time

        Raises:
            RuntimeError: If times are not available and not provided.
            ValueError: If both freq and num_freq are specified.
        """
        xpyp, seps, angles = self.get_source_coordinates(coord, times=times, loc=loc, pointing_centre=pointing_centre)

        freq, norm_weights = self._resolve_freqs(freq, num_freq, spi)

        beam_vals = self.interpolate_beam(xpyp, freq, var=var, i=i, j=j)

        if spi is not None:
            beam_vals = (beam_vals * norm_weights[:, np.newaxis]).sum(axis=0)

        return beam_vals

    def get_rotation_averaged_beam(
        self,
        l: Optional[np.ndarray] = None,
        m: Optional[np.ndarray] = None,
        times: Optional[Time] = None,
        loc: Optional[EarthLocation] = None,
        freq: Optional[np.ndarray] = None,
        num_freq: Optional[int] = None,
        spi: Optional[float] = None,
        time_stepping: int = 4,
        pixel_stepping: int = 4,
        chunk_size: int = 1024**2,
        var: str = "nstokes",
        i: str = "I",
        j: str = "I",
        average: str = "pa",
        num_angles: int = 64,
        verbose: int = 1,
        pointing_centre: Optional[SkyCoord] = None,
        phase_centre: Optional[SkyCoord] = None,
        nthreads: int = 1,
        pa_tolerance: float = 0.0,
        order: int = 3,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute the rotation-averaged beam at specified l/m coordinates.

        Given a grid of l/m coordinates (in degrees, relative to the phase
        centre), computes the average beam value at each position by rotating
        through the parallactic angles corresponding to the given times.

        Args:
            l: 1D or 2D array of l coordinates in degrees (east offset from the
               phase centre). If None, uses image grid. If 1D, will be meshed with m.
            m: 1D or 2D array of m coordinates in degrees (north offset from the
               phase centre). If None, uses image grid. If 1D, will be meshed with l.
            times: Times to average over. If None, uses times from image/dataset.
            loc: Observer location. If None, uses MeerKAT.
            freq: Explicit frequency array in Hz. If None, uses beam dataset frequencies.
            num_freq: Number of linearly spaced frequencies. Mutually exclusive with freq.
            spi: Spectral index. If provided, averages over frequency with weights
                 (freq/freq[0])^spi, returning 2D spatial arrays.
            time_stepping: Use every Nth timeslot (default 4) to reduce computation
                           while maintaining representative parallactic angle coverage.
            pixel_stepping: Compute on every Nth pixel in l and m (default 4), then
                            interpolate back to the full grid. Reduces computation for
                            large images; use 1 to disable.
            chunk_size: Number of spatial pixels in flight at once, across all
                        threads (default 1024^2). Controls memory usage for large
                        grids: each thread works on chunk_size // nthreads pixels.
            var: Beam variable to interpolate ('nstokes', 'stokes', 'njones', 'jones')
            i, j: Stokes or Jones indices (e.g., "I", "Q", 0, 1)
            average: "pa" (default) averages over the parallactic angles derived
                     from `times`, which must then be available. "azimuth"
                     averages over a uniform sweep of `num_angles` angles across
                     a full turn, which needs no times and returns a circularly
                     symmetric map -- usually enough for image-space mosaicing.
            num_angles: number of angles for average="azimuth" (default 64).
                        Must be at least 2. Ignored when average="pa".
            pointing_centre: Where the dishes point: the parallactic angles are
                    computed for it and the beam is centred on it. If None
                    (default), uses the wizard's pointing_centre, which raises
                    if unavailable. A supplied SkyCoord is used
                    for this call only and is not stored, so one wizard can
                    serve many pointings.
            phase_centre: Tangent point l/m are measured from. If None
                    (default), uses an attached image's phase centre, else the
                    pointing centre. When it differs from the pointing centre,
                    l/m are mapped onto the pointing centre's SIN plane before
                    the beam is evaluated; directions that plane does not cover
                    get 0. Not stored.
            nthreads: Threads to spread the pixels over (default 1). The pixels
                      are split into at least nthreads chunks, each accumulated
                      over every angle on its own thread; scipy's map_coordinates
                      releases the GIL, and since each pixel's sum is unchanged
                      the result is bitwise identical to nthreads=1.
            pa_tolerance: Bin width in degrees for merging angles (default 0.0, no
                          merging; at most 180). Angles are binned on
                          round(angle / pa_tolerance), so a group spans less than
                          pa_tolerance, though two angles closer than that can still
                          fall in neighbouring bins. Each group is evaluated once, at
                          its mean angle, and weighted by its size, so the cost
                          follows the range of angles covered rather than the number
                          of times. Taking the mean cancels the first-order error;
                          what remains is second order in the group's spread.
            order: Spline interpolation order, 0 to 5 (default 3). 1 is several
                   times faster; see the wiki for how far it departs from 3.

        Returns:
            Tuple of (mean_beam, variance_beam) as np.ndarray in (Y, X) index
            order (FITS convention: axis 0 is m/north, axis 1 is l/east):
                - If spi is None and len(freq) > 1: both arrays have shape (NFREQ, NY, NX)
                - If spi is not None or len(freq) == 1: both arrays have shape (NY, NX)
                Where NX = len(l) and NY = len(m) for 1D inputs. 2D l/m inputs
                must already be (Y, X)-shaped grids (e.g. from np.meshgrid(l, m))
                and are passed through in that orientation.

        Raises:
            RuntimeError: If average="pa" and times are not available and not provided.
            ValueError: If both freq and num_freq are specified, if average is
                        not "pa" or "azimuth", if num_angles < 2, if nthreads < 1,
                        if pa_tolerance is outside [0, 180] or so small that the
                        binning overflows, or if order is outside [0, 5].
        """
        if average not in ("pa", "azimuth"):
            raise ValueError(f"average must be 'pa' or 'azimuth', got {average!r}")
        if nthreads < 1:
            raise ValueError(f"nthreads must be at least 1, got {nthreads}")
        if not 0 <= pa_tolerance <= 180:
            # above 180 deg a bin can hold angles from both sides of the 0/360 wrap,
            # whose mean is the opposite direction
            raise ValueError(f"pa_tolerance must be in [0, 180] degrees, got {pa_tolerance}")
        _check_order(order)

        if average == "azimuth":
            # A uniform sweep over a full turn: no time dependence, so times,
            # time_stepping and loc are all irrelevant here. The result is
            # circularly symmetric -- often what image-space mosaicing wants,
            # where tracking the real PA coverage is overkill.
            if num_angles < 2:
                raise ValueError(
                    f"num_angles must be at least 2 for average='azimuth', got {num_angles}; "
                    "a single angle is not an average."
                )
            angles = np.linspace(0, 2 * np.pi, num_angles, endpoint=False)
        else:
            times = self._resolve_times(times)
            if time_stepping > 1:
                times = times[::time_stepping]

        freq, norm_weights = self._resolve_freqs(freq, num_freq, spi)

        if l is None:
            l = self.l_grid
        if m is None:
            m = self.m_grid

        # Set up l/m grid in (Y, X) index order — FITS convention, matching the
        # cubes produced by breifast and the pfb-imaging hci command:
        # - if both are 1D, create a meshgrid (default indexing="xy" gives
        #   shape (len(m), len(l)) = (NY, NX));
        # - if both are 2D, use them directly as (Y, X)-shaped grids
        #   (shapes must match);
        # - otherwise, raise an error.
        if l.ndim == 1 and m.ndim == 1:
            ll, mm = np.meshgrid(l, m)
        elif l.ndim == 2 and m.ndim == 2:
            if l.shape != m.shape:
                raise ValueError(
                    f"Inconsistent shapes for 2D l and m grids: l.shape={l.shape}, m.shape={m.shape}. "
                    "When both l and m are 2D, they must have the same shape."
                )
            ll, mm = l, m
        else:
            raise ValueError(
                f"Inconsistent dimensions for l and m: l.ndim={l.ndim}, m.ndim={m.ndim}. "
                "Both must be either 1D (to form a meshgrid) or 2D (pre-constructed grid with matching shapes)."
            )

        # Pixel stepping: evaluate on a subsampled grid, interpolate back at the end
        full_shape = ll.shape
        ll_flat, mm_flat, shape, upsample_coords = _coarsen_grid(ll, mm, pixel_stepping)
        # l/m are about the phase centre; the beam is about the pointing centre.
        # The map is pointwise, so applying it after coarsening (per chunk,
        # below) is exact.
        rotation = self._phase_rotation(pointing_centre, phase_centre)

        if average == "pa":
            angles = self._parallactic_angles(times, loc, pointing_centre)

        n_times = len(angles)
        if pa_tolerance > 0:
            # evaluate each group of nearby angles once, at its mean angle, weighted
            # by its size; with bins of at most 180 deg, angles either side of the
            # 0/2pi wrap land in different groups, which costs one extra evaluation
            # and nothing in accuracy
            bins = np.round(angles / np.radians(pa_tolerance))
            if not np.isfinite(bins).all():
                raise ValueError(f"pa_tolerance={pa_tolerance} is too small to bin the angles")
            _, group, counts = np.unique(bins, return_inverse=True, return_counts=True)
            angles = np.bincount(group, weights=angles) / counts
            weights = counts.astype(float)
        else:
            weights = np.ones(n_times)
        n_pixels = len(ll_flat)
        # at least one chunk per thread, and chunk_size pixels in flight across all
        # threads, so the working set does not grow with nthreads; each pixel's sum
        # over angles is independent of the chunking, so the result is unchanged
        chunk_size = max(1, min(chunk_size // nthreads, -(-n_pixels // nthreads)))
        n_chunks = (n_pixels + chunk_size - 1) // chunk_size
        stepping_info = f", pixel_stepping={pixel_stepping}" if pixel_stepping > 1 else ""
        if verbose > 0:
            self.log.info(
                f"computing {average}-averaged beam over {n_times} angles"
                f"{f' ({len(angles)} after merging)' if pa_tolerance > 0 else ''}, "
                f"range {np.degrees(angles.min()):.1f} to {np.degrees(angles.max()):.1f} deg, "
                f"{len(freq)} frequency planes, {n_pixels} pixels in {n_chunks} chunks"
                f"{stepping_info}"
            )

        # Precompute the spline filter so the threads below only read the cache
        self._get_prefilter(var, i, j, order=order)

        # Allocate output arrays. For complex beams the running sum is complex
        # so the mean stays complex; the sum of squares accumulates |b|^2 so the
        # returned variance is real and non-negative. For real beams |b|^2 == b**2,
        # so behaviour is unchanged.
        is_complex = np.iscomplexobj(self.bds[var])
        out_shape = (n_pixels,) if spi is not None else (len(freq), n_pixels)
        beam_sum = np.zeros(out_shape, dtype=complex if is_complex else float)
        beam_sum_sq = np.zeros(out_shape)  # |b|^2 is always real

        # Process in spatial chunks to limit memory; each chunk writes its own
        # disjoint slice of the outputs, so the chunks can run on separate threads
        def accumulate_chunk(chunk_idx):
            chunk_start = chunk_idx * chunk_size
            chunk_end = min(chunk_start + chunk_size, n_pixels)
            if verbose > 0:
                self.log.info(f"processing chunk {chunk_idx + 1}/{n_chunks} (pixels {chunk_start}-{chunk_end})")
            # mapped per chunk so the float64 temporaries stay inside chunk_size
            ll_chunk, mm_chunk = self._to_pointing_frame(
                ll_flat[chunk_start:chunk_end], mm_flat[chunk_start:chunk_end], rotation
            )

            # Accumulate over time for this chunk
            chunk_sum = np.zeros(
                (chunk_end - chunk_start,) if spi is not None else (len(freq), chunk_end - chunk_start),
                dtype=complex if is_complex else float,
            )
            chunk_sum_sq = np.zeros_like(chunk_sum, dtype=float)

            for pa_t, w in zip(angles, weights):
                # Rotate into the beam frame and interpolate the beam there
                xpyp = np.array(self.lm_to_pixel(ll_chunk, mm_chunk, pa_t))
                beam_vals = self.interpolate_beam(xpyp, freq, var=var, i=i, j=j, order=order)

                # Average over frequency if spectral index is given
                if spi is not None:
                    beam_vals = (beam_vals * norm_weights[:, np.newaxis]).sum(axis=0)

                if w == 1.0:
                    chunk_sum += beam_vals
                    chunk_sum_sq += np.abs(beam_vals) ** 2
                else:
                    # widen first: under numpy < 2's value-based casting a float64
                    # scalar times a float32 array stays float32
                    wide = beam_vals.astype(chunk_sum.dtype)
                    chunk_sum += w * wide
                    chunk_sum_sq += w * np.abs(wide) ** 2

            # Store chunk results
            if spi is not None:
                beam_sum[chunk_start:chunk_end] = chunk_sum
                beam_sum_sq[chunk_start:chunk_end] = chunk_sum_sq
            else:
                beam_sum[:, chunk_start:chunk_end] = chunk_sum
                beam_sum_sq[:, chunk_start:chunk_end] = chunk_sum_sq

        if nthreads > 1 and n_chunks > 1:
            with ThreadPoolExecutor(max_workers=nthreads) as pool:
                # list() re-raises the first exception from any chunk
                list(pool.map(accumulate_chunk, range(n_chunks)))
        else:
            for chunk_idx in range(n_chunks):
                accumulate_chunk(chunk_idx)

        # Compute mean and variance over time. Variance uses |E[b]|^2 so it is
        # real and non-negative for complex beams (and identical to mean**2 for
        # real beams).
        beam_mean = beam_sum / n_times
        beam_var = beam_sum_sq / n_times - np.abs(beam_mean) ** 2

        # Reshape to coarse grid
        if spi is not None or len(freq) == 1:
            beam_mean = beam_mean.reshape(shape)
            beam_var = beam_var.reshape(shape)
        else:
            beam_mean = beam_mean.reshape((len(freq),) + shape)
            beam_var = beam_var.reshape((len(freq),) + shape)

        # Interpolate back to full resolution if pixel_stepping was applied
        if upsample_coords is not None:
            beam_mean = _upsample_planes(beam_mean, upsample_coords, full_shape)
            beam_var = _upsample_planes(beam_var, upsample_coords, full_shape)

        return beam_mean, beam_var

    def partition_mueller(
        self,
        *,
        pointing_centre: SkyCoord,
        times: Time,
        freq: float,
        l: np.ndarray,
        m: np.ndarray,
        stokes_out: str = "IQUV",
        stokes_in: str = "I",
        location: Optional[EarthLocation] = None,
        phase_centre: Optional[SkyCoord] = None,
        time_stepping: int = 1,
        pixel_stepping: int = 1,
        normalised: bool = True,
        weights: Optional[np.ndarray] = None,
        nthreads: int = 1,
        pa_tolerance: float = 0.0,
        order: int = 3,
    ) -> np.ndarray:
        """Rotation-averaged Stokes-basis Mueller block for one data partition.

        Answers "what is the average beam over this chunk of data, on this image
        grid?" so that an intrinsic Stokes model can be turned into an apparent
        one before degridding::

            apparent_stokes[i] = sum_j  M[i, j] * model_stokes[j]

        The beam source is the wizard: whatever ``bds_name``/``band``/``group`` it
        was constructed with is what this serves. Deciding which visibilities
        belong to which baseline group, time chunk or frequency chunk is the
        calling application's job, so a mixed array means one wizard per group.

        Args:
            pointing_centre: Where the dishes point. Parallactic angles are
                          computed for this direction and the beam is centred on
                          it. Not stored: one wizard serves many partitions with
                          different pointings.
            times: The chunk's timestamps. The parallactic-angle average runs over
                   these. A scalar Time (a single timestamp) is accepted.
            freq: The chunk's effective frequency in Hz, a scalar.
            l: Output grid in degrees, East positive, relative to the phase centre.
            m: Output grid in degrees, North positive, relative to the phase centre.
               1D l/m are meshed internally; 2D l/m must already be (Y, X)-shaped
               and are passed through in that orientation.
            stokes_out: Subset of "IQUV" selecting the block's rows, in the order
                        given. Defaults to the full "IQUV".
            stokes_in: Subset of "IQUV" selecting the block's columns, in the order
                       given. Defaults to "I" -- the apparent-from-intrinsic-I
                       column, which is what a total-intensity model needs.
            location: Observer EarthLocation. None means MeerKAT.
            phase_centre: Tangent point of the model grid that l/m are measured
                          from. None means an attached image's phase centre, else
                          pointing_centre (no mapping). A model whose tangent point
                          is not the pointing passes it here; the block is then the
                          beam seen on the model's own grid. Not stored.
            time_stepping: Use every Nth timestamp. Defaults to 1, unlike
                           get_rotation_averaged_beam's 4, because a data partition
                           is already a narrow time range.
            pixel_stepping: Compute every Nth pixel and interpolate back to the
                            full grid. Defaults to 1.
            normalised: True (default) reads ``nstokes``, False reads ``stokes``.
                        **A caller predicting apparent flux wants the default.**
                        ``nstokes`` is pre-multiplied by the inverse of the
                        central-pixel Jones matrix, so the on-axis response is the
                        identity and the intrinsic model's flux scale survives the
                        multiplication. Raw ``stokes`` additionally folds the
                        absolute voltage gain into the prediction, which is
                        degenerate with the flux scale that calibration has already set.
            weights: Reserved; must be None. See the NotImplementedError text.
            nthreads, pa_tolerance, order: Passed to get_rotation_averaged_beam,
                          which documents them. The defaults reproduce the
                          single-threaded, unmerged, cubic average exactly.

        Returns:
            ``(len(stokes_out), len(stokes_in), NY, NX)`` in **(Y, X)** index order
            -- axis -2 is m/north, axis -1 is l/east, the FITS convention -- where
            NY = len(m) and NX = len(l) for 1D inputs. dtype follows the data:
            float32 for a single telescope and for the ``MM``/``MPMP`` baseline
            groups, complex64 for ``MPM``, whose first antenna is MeerKAT by fixed
            convention and which therefore has no real-valued Mueller block.

            This is the **bare** beam: no ``1/n`` geometric term. Folding the
            gridder's n-term in is the caller's concern and stays on their side of
            the fence.

        Notes:
            Pure numpy -- no dask, no Ray. The two consumers distribute completely
            differently, so distribution stays in the applications.

            Cost: the spline prefilter cache holds one filtered cube per
            ``(var, i, j, order)`` key for as long as the wizard lives, so the
            first call pays for ``len(stokes_out) * len(stokes_in)`` of them and
            later calls pay nothing. That is why this is a method -- hold one
            wizard per worker and reuse it. Sizes: a legacy 128x128x1024 float32
            BDS is ~67 MB per cube (~270 MB at the ``stokes_in="I"`` default,
            ~1.1 GB for a full 4x4); the MdV-2026 64x64x63 products are ~1 MB per
            cube (~16 MB for a full 4x4), or ~2 MB per complex64 cube for ``MPM``.

        Raises:
            ValueError: If the wizard uses beam_model='katbeam', if freq is not a
                        scalar, if stokes_out/stokes_in are empty, contain a
                        character outside "IQUV", or repeat one, or if times is
                        empty.
            NotImplementedError: If weights is not None.
        """
        if self.beam_model == "katbeam":
            raise ValueError(
                "partition_mueller is not available for beam_model='katbeam'. This is a scope "
                "decision rather than a limitation: katbeam has no MeerKAT+ model, so it can "
                "never serve the MM/MPM/MPMP baseline groups this entry point exists alongside, "
                "and one return type answering for two beam provenances is harder to reason "
                "about than one that does not. Keep a katbeam fallback on the caller's side."
            )
        if weights is not None:
            raise NotImplementedError(
                "weighted time averaging is not implemented. weights= is reserved for a "
                "per-timestamp weight applied in the parallactic-angle average, broadcasting "
                "against times after time_stepping has been applied. Pass weights=None for the "
                "uniform average."
            )
        if np.ndim(freq) != 0:
            raise ValueError(
                f"freq must be a scalar frequency in Hz, got shape {np.shape(freq)}. "
                "partition_mueller answers for one partition at one effective frequency; "
                "pass float(freq)."
            )
        for name, sel in (("stokes_out", stokes_out), ("stokes_in", stokes_in)):
            if not sel:
                raise ValueError(f"{name} must name at least one Stokes parameter, got {sel!r}")
            bad = [c for c in sel if c not in "IQUV"]
            if bad:
                raise ValueError(
                    f"{name}={sel!r} contains {bad!r}, which is not in 'IQUV'. Stokes parameters "
                    "are one upper case character each, matching the BDS stokes_i/stokes_j labels."
                )
            if len(set(sel)) != len(sel):
                raise ValueError(
                    f"{name}={sel!r} repeats a Stokes parameter. A duplicated row or column is a "
                    "caller bug rather than a request; drop the repeat."
                )
        if times.size == 0:
            raise ValueError("times is empty: there is nothing to average over. Pass the partition's timestamps.")
        if times.isscalar:
            # A single timestamp is a reasonable partition, but the averaging loop
            # indexes the angle array, and a scalar Time gives a 0-d one.
            times = times.reshape(1)
        var = "nstokes" if normalised else "stokes"
        block = None
        for a, i in enumerate(stokes_out):
            for b, j in enumerate(stokes_in):
                # The variance is discarded: the consumers predict apparent flux
                # from the mean, and nothing in the requesting issues wants the
                # spread. It stays one get_rotation_averaged_beam call away.
                mean, _ = self.get_rotation_averaged_beam(
                    l=l,
                    m=m,
                    times=times,
                    loc=location,
                    freq=np.array([float(freq)]),
                    time_stepping=time_stepping,
                    pixel_stepping=pixel_stepping,
                    var=var,
                    i=i,
                    j=j,
                    average="pa",
                    pointing_centre=pointing_centre,
                    phase_centre=phase_centre,
                    verbose=0,
                    nthreads=nthreads,
                    pa_tolerance=pa_tolerance,
                    order=order,
                )
                if block is None:
                    # get_rotation_averaged_beam accumulates in float64/complex128;
                    # the block mirrors the BDS storage dtype instead, which halves
                    # what a worker holds and is all the precision the data has.
                    dtype = np.complex64 if np.iscomplexobj(mean) else np.float32
                    block = np.empty((len(stokes_out), len(stokes_in)) + mean.shape, dtype=dtype)
                block[a, b] = mean
        return block

    def get_time_freq_beam(
        self,
        filename: str,
        var_name: str,
        dim_names: Tuple[str, str, str, str, str] = ("time", "frequency", "polarization", "l", "m"),
        ds: Optional[xarray.Dataset] = None,
        l: Optional[np.ndarray] = None,
        m: Optional[np.ndarray] = None,
        times: Optional[Time] = None,
        loc: Optional[EarthLocation] = None,
        freq: Optional[np.ndarray] = None,
        num_freq: Optional[int] = None,
        pixel_stepping: int = 4,
        time_stepping: int = 1,
        chunks_time: int = 1,
        chunks_freq: Optional[int] = None,
        chunks_x: int = 256,
        chunks_y: int = 256,
        var: str = "nstokes",
        ij_list: Optional[List[Tuple]] = None,
        compressor=None,
        filters=None,
        verbose: int = 1,
        pointing_centre: Optional[SkyCoord] = None,
        phase_centre: Optional[SkyCoord] = None,
    ):
        """
        Compute the beam per time and frequency and write to a zarr dataset.

        Similar to get_rotation_averaged_beam, but instead of averaging over time,
        writes the full (ij, time, freq, x, y) beam cube to a zarr dataset.

        Args:
            filename: Path for the output zarr store.
            var_name: Name of the beam variable in the dataset.
            dim_names: Tuple of five dimension names for the output axes
                       (time, freq, ij, x, y).
            ds: Optional existing xarray Dataset.
                If provided, its coordinates are used as defaults for l, m, times,
                freq; explicitly provided values are checked for consistency.
            l: 1D array of l coordinates in degrees, about the phase centre. If
               None, uses ds coords or image grid.
            m: 1D array of m coordinates in degrees, about the phase centre. If
               None, uses ds coords or image grid.
            times: Times to compute at. If None, uses ds coords or image/dataset times.
            loc: Observer location. If None, uses MeerKAT.
            freq: Explicit frequency array in Hz. If None, uses ds coords or beam
                  dataset frequencies.
            num_freq: Number of linearly spaced frequencies. Mutually exclusive with freq.
            pixel_stepping: Compute on every Nth pixel in l and m (default 4), then
                            interpolate back to the full grid.
            time_stepping: Use every Nth timeslot (default 1).
            chunks_time: Zarr chunk size along the time axis (default 1).
            chunks_freq: Zarr chunk size along the frequency axis (default: all freqs).
            chunks_x: Zarr chunk size along the x axis (default 256).
            chunks_y: Zarr chunk size along the y axis (default 256).
            var: Beam variable to interpolate ('nstokes', 'stokes', 'njones', 'jones').
            ij_list: List of (i, j) tuples specifying which matrix elements to compute.
                     Default is [("I", "I")].
            compressor: Zarr compressor (e.g. numcodecs.Blosc). If None, uses zarr default.
            filters: List of zarr filters. If None, no filters.
            pointing_centre: Where the dishes point; as for
                             get_rotation_averaged_beam. Not stored.
            phase_centre: Tangent point l/m are measured from; as for
                          get_rotation_averaged_beam. Not stored.

        """
        import zarr

        # dim_names is positionally interpreted: index 0 is the time-axis name,
        # 1 the frequency-axis name, 2 the polarization/ij-axis name, 3 the
        # x/l-axis name, 4 the y/m-axis name. The data is always laid out in
        # that canonical role order. Passing a permuted tuple would relabel
        # the dims without reordering the data -- silent corruption. Until we
        # implement real permutation, accept only the canonical xradio order.
        _CANONICAL_DIM_NAMES = ("time", "frequency", "polarization", "l", "m")
        if tuple(dim_names) != _CANONICAL_DIM_NAMES:
            raise ValueError(
                f"dim_names must equal the canonical xradio order "
                f"{_CANONICAL_DIM_NAMES!r}, got {tuple(dim_names)!r}. "
                f"Non-canonical orderings are not currently supported."
            )

        dim_time, dim_freq, dim_ij, dim_x, dim_y = dim_names

        if ij_list is None:
            ij_list = [("I", "I")]

        # Output dtype mirrors the source variable: complex64 for complex beams
        # (jones/njones/mueller/nmueller), float32 for real ones (stokes/nstokes).
        # Hardcoding float32 here silently drops the imaginary part of complex beams.
        out_dtype = np.complex64 if np.iscomplexobj(self.bds[var]) else np.float32

        # Resolve parameters from ds or defaults
        if ds is not None:

            def _check_or_default(value, coord_name, label):
                coord = ds.coords[coord_name].values
                if value is not None:
                    if not np.allclose(value, coord):
                        raise ValueError(f"{label} inconsistent with dataset coordinate {coord_name}")
                    return value
                return coord

            l = _check_or_default(l, dim_x, "l")
            m = _check_or_default(m, dim_y, "m")
            freq = _check_or_default(freq, dim_freq, "freq")
            if times is not None:
                ds_times = Time(ds.coords[dim_time].values, format="mjd")
                if not np.allclose(times.mjd, ds_times.mjd):
                    raise ValueError("times inconsistent with dataset coordinate")
            else:
                times = Time(ds.coords[dim_time].values, format="mjd")
        else:
            times = self._resolve_times(times)
            if l is None:
                l = self.l_grid
            if m is None:
                m = self.m_grid
            freq, _ = self._resolve_freqs(freq, num_freq, spi=None)

        if time_stepping > 1:
            times = times[::time_stepping]

        # Create meshgrid if l and m are 1D
        if l.ndim == 1 and m.ndim == 1:
            ll, mm = np.meshgrid(l, m, indexing="ij")
        elif l.ndim == 2 and m.ndim == 2:
            if l.shape != m.shape:
                raise ValueError(f"Inconsistent shapes for l and m: l.shape={l.shape}, m.shape={m.shape}.")
            ll, mm = l, m
        else:
            raise ValueError(f"Inconsistent dimensions for l and m: l.ndim={l.ndim}, m.ndim={m.ndim}.")

        full_shape = ll.shape
        nx, ny = full_shape
        ll_flat, mm_flat, compute_shape, upsample_coords = _coarsen_grid(ll, mm, pixel_stepping)
        rotation = self._phase_rotation(pointing_centre, phase_centre)
        ll_flat, mm_flat = self._to_pointing_frame(ll_flat, mm_flat, rotation)
        # recorded in the store so enrich_bds_xradio labels l/m with the centre they are about
        grid_centre = self._effective_phase_centre(pointing_centre, phase_centre).icrs

        pa = self._parallactic_angles(times, loc, pointing_centre)

        n_times = len(times)
        n_freq = len(freq)
        n_ij = len(ij_list)

        if chunks_freq is None:
            chunks_freq = n_freq

        if verbose > 0:
            self.log.info(
                f"computing time-freq beam: {n_ij} ij elements, {n_times} times, "
                f"PA range {np.degrees(pa.min()):.1f} to {np.degrees(pa.max()):.1f} deg, "
                f"{n_freq} freqs, {nx}x{ny} pixels"
                f"{f', pixel_stepping={pixel_stepping}' if pixel_stepping > 1 else ''}"
            )

        # Precompute spline filters for all ij pairs
        for ii, jj in ij_list:
            self._get_prefilter(var, ii, jj)

        # Shape, chunks and coordinates in the canonical (time, frequency,
        # polarization, l, m) order that dim_names was checked against above
        shape = (n_times, n_freq, n_ij, nx, ny)
        chunks = tuple(min(int(c), n) for c, n in zip((chunks_time, chunks_freq, 1, chunks_x, chunks_y), shape))
        coords = {
            dim_time: times.mjd,
            dim_freq: freq,
            dim_ij: [f"{ii}{jj}" for ii, jj in ij_list],
            dim_x: l if l.ndim == 1 else np.arange(nx),
            dim_y: m if m.ndim == 1 else np.arange(ny),
        }

        # Create zarr store directly (no dask dependency)
        if ds is None:
            store = zarr_open_group(filename, mode="w")
            zarr_create_array(
                store,
                var_name,
                shape=shape,
                chunks=chunks,
                dtype=out_dtype,
                fill_value=None,
                compressor=compressor,
                filters=filters,
            )
            store[var_name].attrs["_ARRAY_DIMENSIONS"] = list(dim_names)
            # Write coordinate arrays
            for dim in dim_names:
                coord_data = np.asarray(coords[dim])
                zarr_create_array(store, dim, data=coord_data, overwrite=True, fill_value=None)
                store[dim].attrs["_ARRAY_DIMENSIONS"] = [dim]
            zarr.consolidate_metadata(filename)

        def compute_plane(pa_t, ii, jj):
            """Compute beam for the full spatial plane at one time/ij, with upsampling."""
            xpyp = np.array(self.lm_to_pixel(ll_flat, mm_flat, pa_t))
            beam_vals = self.interpolate_beam(xpyp, freq, var=var, i=ii, j=jj)
            beam_2d = beam_vals.reshape((n_freq,) + compute_shape)
            if upsample_coords is not None:
                beam_2d = _upsample_planes(beam_2d, upsample_coords, full_shape)
            return beam_2d.astype(out_dtype, copy=False)

        # Sequential computation across (time, ij); write to zarr after each plane
        done_count = 0
        total = n_times * n_ij
        zarr_arr = zarr.open(filename, mode="r+")[var_name]
        for t_idx in range(n_times):
            pa_t = pa[t_idx]
            for ij_idx, (ii, jj) in enumerate(ij_list):
                # plane is (n_freq, nx, ny): one time, one ij element
                zarr_arr[t_idx, :, ij_idx] = compute_plane(pa_t, ii, jj)
                done_count += 1
                if (done_count % max(1, total // 10) == 0 or done_count == total) and verbose > 0:
                    self.log.info(f"  written {done_count}/{total} planes")

        root = zarr_open_group(filename, mode="r+")
        root.attrs["phase_centre"] = {
            "frame": "icrs",
            "ra_rad": float(grid_centre.ra.rad),
            "dec_rad": float(grid_centre.dec.rad),
        }
        zarr.consolidate_metadata(filename)


def _hci_xradio_header(ds: xarray.Dataset) -> fits.Header:
    """Reconstruct the celestial part of the header replaced by pfb-imaging's xradio_scaffold."""
    info = ds.attrs["coordinate_system_info"]
    reference = xarray.DataArray.from_dict(info["reference_direction"])
    if (
        info["projection"] != "SIN"
        or np.any(info.get("projection_parameters", [0.0, 0.0]))
        or not np.array_equal(info["pixel_coordinate_transformation_matrix"], np.eye(2))
        or reference.attrs["frame"] != "fk5"
        or reference.attrs["equinox"] != "j2000.0"
        or reference.attrs["units"] != "rad"
    ):
        raise ValueError("Expected the HCI XRadio FK5 J2000 SIN grid with reference direction in radians")
    if any(ds.time.attrs.get(k) != v for k, v in (("format", "mjd"), ("units", "s"), ("scale", "utc"))):
        raise ValueError("Expected HCI XRadio time in UTC MJD seconds")
    hdr = fits.Header({"NAXIS": 2, "RADESYS": "FK5", "EQUINOX": 2000.0})
    for i, (axis, label, ctype) in enumerate((("l", "ra", "RA---SIN"), ("m", "dec", "DEC--SIN")), 1):
        offsets = np.rad2deg(ds.coords[axis].values)
        centre = offsets.size // 2
        if offsets.size < 2 or offsets.ndim != 1:
            raise ValueError(f"Expected a one-dimensional HCI {axis} axis with at least two pixels")
        step = -offsets[centre - 1]
        expected = (np.arange(offsets.size) - centre) * step
        if not np.isfinite(step) or step == 0 or not np.allclose(offsets, expected, rtol=1e-12, atol=0):
            raise ValueError(f"Expected a regular HCI {axis} grid centred on pixel {centre}")
        hdr[f"NAXIS{i}"] = offsets.size
        hdr[f"CTYPE{i}"] = ctype
        hdr[f"CRPIX{i}"] = centre + 1
        hdr[f"CRVAL{i}"] = np.rad2deg(reference.sel(sky_dir_label=label).item())
        hdr[f"CDELT{i}"] = step
    return hdr


def _hci_pointing(ds: xarray.Dataset, time_dim: str, phase: SkyCoord) -> Optional[SkyCoord]:
    """HCI stores the field direction before rephasing in radians, once per time bin."""
    names = ("orig_phase_dir_ra", "orig_phase_dir_dec")
    if not any(name in ds for name in names):
        return None
    if not all(name in ds and ds[name].dims == (time_dim,) for name in names):
        raise ValueError(f"Expected both orig_phase_dir_ra and orig_phase_dir_dec along {time_dim}")
    if any(ds[name].dtype.kind not in "fiu" for name in names):
        raise ValueError("Expected real numeric HCI orig_phase_dir_ra/dec")
    ra, dec = (ds[name].values for name in names)
    # Accept signed longitudes as well as HCI's wrapped RA. SkyCoord
    # otherwise silently wraps values far outside a full turn.
    if not (np.all((-2 * np.pi <= ra) & (ra <= 2 * np.pi)) and np.all((-np.pi / 2 <= dec) & (dec <= np.pi / 2))):
        raise ValueError("Invalid HCI orig_phase_dir_ra/dec in radians")
    if not ((ra == ra[0]).all() and (dec == dec[0]).all()):
        raise ValueError("HCI orig_phase_dir_ra/dec vary with time and BeamWizard needs a single pointing")
    pointing = SkyCoord(ra[0], dec[0], unit="rad", frame=phase.frame)
    # FITS serialisation and the radians/degrees round trip can change the last
    # digits. Keep the exact identity rotation for an unrephased field.
    return phase if pointing.separation(phase).rad < 1e-12 else pointing


# ---------------------------------------------------------------------------
# xradio zarr enrichment helper
# ---------------------------------------------------------------------------


def enrich_bds_xradio(
    zarr_path: str,
    bw: BeamWizard,
    output_var: str,
    polarizations: List[str],
    phase_centre: Optional[SkyCoord] = None,
):
    """Post-process zarr store for xradio compatibility.

    - Converts l/m from degrees to radians
    - Fixes polarization labels
    - Reorders dimensions to (time, frequency, polarization, l, m)
    - Adds direction attributes matching xradio schema

    The direction reference is the phase centre the l/m axes are about:
    ``phase_centre`` if given, else the one ``get_time_freq_beam`` recorded in
    the store (the per-call ``phase_centre=`` it rendered with), else
    ``bw.phase_centre``. The recorded attribute is consumed, so the output
    carries only the xradio ``direction`` block.
    """
    import zarr

    store = zarr.open(zarr_path, mode="r+")

    # Convert l/m from degrees to radians (xradio convention)
    l_deg = store["l"][:]
    m_deg = store["m"][:]
    store["l"][:] = np.deg2rad(l_deg)
    store["m"][:] = np.deg2rad(m_deg)

    # Fix polarization labels: get_time_freq_beam writes "II", "QQ", etc.
    # xradio expects single-letter Stokes labels "I", "Q", "U", "V"
    pol_arr = zarr_create_array(store, "polarization", data=np.array(polarizations), overwrite=True)
    pol_arr.attrs["_ARRAY_DIMENSIONS"] = ["polarization"]

    # Dimensions are already in xradio order (time, frequency, polarization, l, m)
    # from get_time_freq_beam, just ensure attrs are set correctly
    store[output_var].attrs["_ARRAY_DIMENSIONS"] = ["time", "frequency", "polarization", "l", "m"]

    # Dataset-level attributes: direction block matching reference schema
    existing_attrs = dict(store.attrs)
    recorded = existing_attrs.pop("phase_centre", None)
    if phase_centre is not None:
        centre = phase_centre.icrs
        ra0, dec0 = float(centre.ra.rad), float(centre.dec.rad)
    elif recorded is not None:
        ra0, dec0 = float(recorded["ra_rad"]), float(recorded["dec_rad"])
    else:
        ra0, dec0 = float(bw.phase_centre.ra.rad), float(bw.phase_centre.dec.rad)

    existing_attrs["direction"] = {
        "reference": {
            "attrs": {"frame": "icrs", "type": "sky_coord", "units": "rad"},
            "data": [ra0, dec0],
            "dims": ["l", "m"],
        },
        "latpole": {
            "attrs": {"type": "quantity", "units": "rad"},
            "data": dec0,
            "dims": ["l", "m"],
        },
        "lonpole": {
            "attrs": {"type": "quantity", "units": "rad"},
            "data": float(np.pi),
            "dims": ["l", "m"],
        },
        "projection": "SIN",
        "projection_parameters": {
            "_dtype": "float64",
            "_type": "numpy.ndarray",
            "_value": [0.0, 0.0],
        },
        "pc": {
            "_dtype": "float64",
            "_type": "numpy.ndarray",
            "_value": [[1.0, 0.0], [0.0, 1.0]],
        },
    }
    store.attrs.put(existing_attrs)

    # Variable-level attributes
    store[output_var].attrs.update(
        {
            "image_type": "primary_beam",
            "units": "dimensionless",
        }
    )

    # Re-consolidate metadata so open_zarr works without consolidated=False
    zarr.consolidate_metadata(zarr_path)
