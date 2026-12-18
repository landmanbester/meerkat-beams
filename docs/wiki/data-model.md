---
type: reference
title: Data model — MdV npz, BDS zarr, xradio zarr, eidos FITS
description: The beam formats and their conversions — MdV .npz structure, the BDS zarr schema (jones/njones/stokes/nstokes/mueller/nmueller, fits_header, scalar attrs), the MM/MPM/MPMP baseline-group datasets, the xradio primary-beam schema, and the eidos-compatible FITS output.
tags: [mdv, bds, xradio, fits, eidos, zarr, schema, data-model, katbeam, meerkat+, mke, baseline-groups, mueller]
timestamp: 2026-12-17T13:26:18Z
last_verified_commit: cc3d970
---

# Data model — MdV npz, BDS zarr, xradio zarr, eidos FITS

Four formats, three conversions: MdV `.npz` (raw archive data) →
`mdv-beams-to-bds` → BDS zarr (the package's working format) →
`bds-to-xradio` → xradio zarr (schema-compatible primary-beam image), or →
`bds-to-fits` → eidos-compatible FITS beam cubes.
This page pins the field/variable names, dtypes, dims,
one input-handling asymmetry that is easy to get backwards, and the FITS
header contract `bds-to-fits` writes.

## MdV `.npz`

Raw voltage beams from the SARAO archive
(<https://doi.org/10.48479/wdb0-h061>). Fields:

- `beam` — complex64, `(pol, ant, freq, y, x)`.
- `freq_MHz` — frequency axis in MHz (converted to Hz on load: `* 1e6`).
- `margin_deg` — spatial axis in degrees (same grid for x and y).
- `pols` — `HH`/`HV`/`VH`/`VV`, ordered so `beam.reshape([2, 2, ...])` gives
  the Jones matrix `[[HH, HV], [VH, VV]]`. In `E_pq` the first letter is the
  receptor (dipole) and the second the incident field ("HV (horizontal
  dipole response to vertical polarized wavefront)", MdV's orientation
  diagram; de Villiers & Cotton 2022 §2.4), so row = receptor, column =
  field, and **receptor 0 is H**. See `literature.md`.
- `antnames` — antenna index `-1` is `array_average`.

### Two input branches in `mdv_beams_to_bds`, different antenna handling

`mdv_beams_to_bds` (`src/meerkat_beams/core/mdv_beams_to_bds.py:37-54`)
accepts either an `.npz` file or a per-antenna mean-beam zarr, and the two
branches disagree on whether antenna selection is needed:

```python
if mdv_beams.endswith(".npz"):
    mdv = np.load(mdv_beams)
    bm = mdv["beam"]
    ...
    bm = bm[:, -1]  # select average beam (last antenna index)
elif is_zarr_group(mdv_beams):  # .zgroup (v2) or zarr.json (v3)
    xds = xarray.open_zarr(mdv_beams, chunks=None)
    bm = xds.BEAM.values  # already mean beam: [4, NFREQ, NY, NX]
    ...
```

The `.npz` branch's `beam` array still carries a per-antenna axis, so
`bm[:, -1]` selects the array-average antenna out of the 5D
`(pol, ant, freq, y, x)` array. The zarr branch's `BEAM` variable is
**already** the 4D mean beam `[4, NFREQ, NY, NX]` — there is no antenna
axis left to index. Applying the same `bm[:, -1]` slice to the zarr branch
was a real bug: with no antenna axis, `[:, -1]` silently selected the last
*frequency* channel instead, corrupting the conversion without raising.
Fixed in commit `a4c8df7` ("fix: skip antenna selection for zarr input in
mdv_beams_to_bds"), which is why the zarr branch above has no `[:, -1]`
and the `.npz` branch still does.

## BDS zarr

Produced by `mdv-beams-to-bds`. Holds **six** data variables
(`src/meerkat_beams/core/mdv_beams_to_bds.py:116-125`):

| variable | dtype | dims | normalisation |
|---|---|---|---|
| `jones` | `complex64` | `receptor_i, receptor_j, FREQ, Y, X` | raw |
| `njones` | `complex64` | `receptor_i, receptor_j, FREQ, Y, X` | normalised |
| `stokes` | `float32` | `stokes_i, stokes_j, FREQ, Y, X` | raw |
| `nstokes` | `float32` | `stokes_i, stokes_j, FREQ, Y, X` | normalised |
| `mueller` | `complex64` | `stokes_i, stokes_j, FREQ, Y, X` | raw |
| `nmueller` | `complex64` | `stokes_i, stokes_j, FREQ, Y, X` | normalised |

`receptor_{i,j}` coordinates are `[0, 1]`; `stokes_{i,j}` coordinates are
`["I", "Q", "U", "V"]`.

**Polarisation frame.** Receptor 0 is H and receptor 1 is V, so `XX` in
the coherency order `(XX, XY, YX, YY)` is `H⊗H`. This is MeerKAT's native
labelling (the archive exports `HH` as `XX`, EVLA Memo 219 §4.2), **not**
the IAU one, in which `X` is the vertical receptor. The `stokes`/`nstokes`
`I` column reproduces de Villiers (2023) Eqs 4–7, with `Q = (XX − YY)/2`
positive for H. In the feed frame at zero parallactic angle, the BDS's `Q`
and `V` are therefore minus their IAU values and `U` is unchanged. Data in
the IAU frame need the beam swapped first: `X J X`, or `D M D` with
`D = diag(1, −1, 1, −1)` in Stokes. The same holds for the FITS output
below: its `XX=-5` correlation codes and Stokes codes label this native
frame. Why it matters for orientation work: `beam-orientation.md`. Beam-cube dim order (dropping the matrix indices)
is `(FREQ, Y, X)`, i.e. the full variable is `(i, j, FREQ, Y, X)`.

`mueller`/`nmueller` are the coherency Mueller matrix
`Jones ⊗ conj(Jones)` (`jones_to_mueller`, `utils.py` — moved there from
`mdv_beams_to_bds` so the katbeam synthesizer shares one conversion path),
kept in complex coherency form (not converted through `Sinv @ M @ S` to
real Stokes like `stokes`/`nstokes` are) — hence `complex64` rather than
`float32` despite sharing the `stokes_i`/`stokes_j` dims. Added in commit
`2d6d0dc` ("feat(bds): add mueller term to bds").

Additional dataset-level attrs (`mdv_beams_to_bds.py:126-128`):

- `.attrs["fits_header"]` — a synthesized FITS header dict (`SIMPLE`,
  `NAXIS{1,2,3}`, `CRPIX{1,2,3}`, `CRVAL{1,2,3}`, `CDELT{1,2,3}`,
  `CTYPE{1,2,3}`, `CUNIT{1,2,3}`).
- `x0`, `y0` — centre pixel index (both equal `len(degs) // 2`).
- `dx`, `dy` — degrees/pixel (both equal `degs[1] - degs[0]`). The grid is in
  **feed-plane coordinates**: direction cosines in the feed plane expressed
  in degrees (`rad2deg` of the cosine, not an angular offset), per MdV
  (ska-sa/katbeam#5). The phase→pointing geometry in `beamwizard.md` relies
  on this.
- `freqs` — the frequency axis in Hz.
- provenance attrs copied from a zarr input — see "Provenance attrs on a
  single-telescope BDS" below.

**Normalised vs raw:** the `n…` variants (`njones`, `nstokes`, `nmueller`)
are pre-multiplied by the inverse of the central-pixel Jones matrix so the
on-axis beam is the identity — use these unless raw voltage beams are
specifically needed.

When `compress=True`, all six variables get the module-level
`ZARR_COMPRESSOR` from `utils.py`, Blosc zstd/clevel=5 with bit-shuffle and
no filter (`mdv_beams_to_bds.py:131-134`), so compression is lossless. Up to
0.2.0 a `Delta(float32)` filter was applied too. It was lossy on floats
(~3e-6 against values near 1, from its cumulative-sum decode), and in a
partly-filled edge chunk it carried the NaN fill value into every later
value of the chunk: the MdV-2026 products (63 channels in chunks of 32) came
out of the cache with NaN in every Q/V Stokes term for 31 channels. Caches
built by those releases should be deleted and rebuilt.

### On-disk zarr format

Every store the package writes — BDS and both xradio paths — is **zarr
format 2**, whichever zarr-python is installed: `to_zarr(...,
zarr_format=ZARR_FORMAT)` for the xarray writers, and
`zarr_open_group`/`zarr_create_array` (`utils.py:71-160`) for
`get_time_freq_beam`/`enrich_bds_xradio`'s raw writes. zarr is unpinned
(design-decisions D18), so output stays readable by consumers still on
zarr-python 2, which cannot read v3. Inputs are the other way round: a
mean-beam or image zarr may be v2 or v3 (`is_zarr_group`), since zarr 3
writes v3 by default; under zarr-python 2 a v3 input raises a clear
"needs zarr-python>=3" error (`require_readable_zarr`) rather than zarr 2's
own. zarr-python 2 also needs `xarray<2026.9`; with a newer xarray every
xarray zarr read or write raises an `IncompatibleZarrStackError` (an
`ImportError`) saying so
(`require_zarr_xarray_compat`, design-decisions D18). Pinned by
`tests/test_zarr_format.py`.

## Synthesized katbeam BDS

`BeamWizard(band=..., beam_model="katbeam")` does not read a BDS at all. It
calls `katbeam_bds.synthesize_katbeam_bds(band, ...)`, which samples katbeam's
analytic `JimBeam` onto a grid and assembles a Dataset carrying the BDS schema
in memory. Nothing is downloaded and nothing is written to disk.

It holds **three** data variables, not six:

| variable | dtype | dims | present |
|---|---|---|---|
| `njones` | `complex64` | `receptor_i, receptor_j, FREQ, Y, X` | yes — `diag(HH, VV)` |
| `nstokes` | `float32` | `stokes_i, stokes_j, FREQ, Y, X` | yes |
| `nmueller` | `complex64` | `stokes_i, stokes_j, FREQ, Y, X` | yes |
| `jones`, `stokes`, `mueller` | — | — | **no** |

**Normalisation matches the MdV BDS exactly.** `njones` is pre-multiplied by the
inverse of the centre-pixel Jones, so on axis it is the identity and
`nstokes[I, I]` is 1 — the same meaning the `n` prefix has for MdV. This is not
free: katbeam's raw `HH`/`VV` are only *approximately* unity at (0, 0), because
each beam's peak is offset by its squint (0.9950 at 1712 MHz, where the L table's
Hx squint reaches 0.052°). Without the normalisation a caller correcting data
with `njones` would carry an on-axis error of up to 0.5% that the variable's name
denies. Since the Jones matrix is diagonal, `inv(J(centre)) @ J` reduces to
dividing each receptor by its own centre sample.

The unnormalised variables are deliberately absent: there is no second,
independent normalisation for katbeam to expose (the raw voltage patterns differ
from the normalised ones only by that per-frequency scalar), and aliasing them to
the normalised ones would misrepresent them. Requesting one raises from
`BeamWizard._get_prefilter` with an actionable message rather than a bare
`KeyError` — see [`beamwizard.md`](beamwizard.md).

One consequence worth knowing when comparing against katbeam directly: the
normalised `nstokes[I, I]` does **not** relate to `JimBeam.I()` by a single
scalar, since `0.25·((HH/HH₀)² + (VV/VV₀)²)·(HH₀² + VV₀²)` equals
`0.5·(HH² + VV²)` only when `HH₀ == VV₀`, which the squint makes false. The
cross-check test therefore compares normalised against normalised, and a separate
test feeds *raw* katbeam Jones through our helpers to reproduce `I()` exactly.

Structural consequences of katbeam supplying only two real co-polarisation
patterns:

- `njones` off-diagonals are **exactly** zero, and the diagonal is purely real
  (katbeam carries no phase information).
- `nstokes` has no I↔U or I↔V leakage. `U` and `V` are *not* zero: they carry
  gain `HH·VV` on the diagonal. The I↔Q leakage is `(HH²−VV²)/2`, off-diagonal.
- Everything past `njones` is derived through the shared `jones_to_mueller` /
  `mueller_to_stokes` helpers in `utils.py` — the same code path
  `mdv_beams_to_bds` uses. This is what makes katbeam's own `JimBeam.I()` a
  genuine cross-check of our Jones→Stokes conversion
  (`tests/test_katbeam_bds.py::test_derived_stokes_i_matches_katbeam_own_i`).

Attrs are a superset of the MdV BDS's. The shared ones (`x0`, `y0`, `dx`, `dy`,
`freqs`, `fits_header`) carry the same meaning, plus:

- `npix` — pixels per spatial axis. Must be **even**: the grid is
  `X = -fov_deg + arange(npix)*dx` with `x0 = npix//2`, so the centre pixel
  lands on exactly 0° only for even `npix`. Odd values are rejected.
- `fov_deg` — grid **half**-width in degrees; the grid spans `-fov_deg` to
  `+fov_deg - dx`.
- `beam_model` — `"katbeam"`.
- `katbeam_model` — the `JimBeam` model name actually used.
- `band` — the MdV band code requested.

Defaults mirror the real MdV BDSs so the two models are pixel-identical and
directly comparable (`katbeam_bds.BAND_GEOMETRY`): L is `npix=128, fov_deg=4.0`
(`dx=0.0625`), U is `npix=128, fov_deg=6.0` (`dx=0.09375`). S-band MdV geometry
has not been measured, so `S0`–`S4` have no default and require explicit
`npix`/`fov_deg` rather than a guess. All five S sub-bands map to katbeam's
single `MKAT-AA-S-JIM-2020`.

Frequencies default to the katbeam model's own table (`freqMHzlist`) — 19
entries for L — rather than an invented axis. An explicit `freq` array must be
non-empty, finite and strictly increasing, since `BeamWizard` builds its
index↔frequency `interp1d` mappings from this axis. Frequencies outside the
model's table are **refused**: katbeam interpolates its squint/FWHM table with
`np.interp`, which clamps silently, so asking the L model for 500 MHz would
otherwise hand back the 856 MHz beam with no warning.

Because the default axis is the model table and that table is not uniformly
spaced (… 1600, 1650, 1670, 1712 MHz), `CDELT3` is **omitted** from the
synthesized `fits_header` unless the axis really is uniform. A single increment
would make a WCS reader assign the wrong frequency to every later plane; the
exact axis is always available in `attrs["freqs"]` and the `FREQ` coordinate.

**Which katbeam you have changes the default L axis.** `uv.lock` resolves both
the `[full]` extra and the dev/test groups to the git pin, so a `uv sync` gets
git main (856–1712 MHz for L, and the S model), and so does the container
image, which installs from the lock since #61 (design-decisions D8). A non-lock
install — `pip install meerkat-beams[full]` — gets PyPI 0.1 instead, whose L table spans only 900–1650 MHz and which has no S model at
all. So on that path the default frequency axis differs and the
"pixel-identical with MdV" property does not extend to the frequency axis.

Variables are dask-backed and chunked in `FREQ` only — the analytic evaluation
is vectorised over the whole spatial plane, so spatial chunking would only
multiply the number of `JimBeam` calls.

**Memory, measured rather than assumed.** The cost is not the stored arrays (at
default L geometry all three total only ~70 MB) but the *transient* inside
`_eval_block`: it holds `jones` (2×2), `mueller` (4×4) and `stokes` (4×4) for a
whole chunk before the `astype` downcasts, so the peak scales as
`nfreq · npix²` with a 16-entry 4×4 matrix per pixel. Two things bound it:

- **An element budget** (`FREQ_CHUNK_ELEMENTS = 300_000`, via
  `_freq_chunk_size(npix)`) rather than a fixed frequency count, so the chunk
  shrinks as the grid grows: L-band `npix=128` gets 18 frequencies per block,
  `npix=32` gets 292.
- **complex64 throughout**, including `mueller_to_stokes`, which casts its
  complex128 basis matrices down to the input dtype rather than promoting. The
  outputs are `complex64`/`float32` regardless, so complex128 intermediates cost
  2× memory for precision that is then discarded (measured difference in the
  Stokes result: ~2e-8).

Together these took the peak for pulling one `nstokes[I,I]` slab at `npix=128`
from 3.3 GiB to 144 MiB at default L, 846 MiB at `num_freq=128` and 1.7 GiB at
`num_freq=256`. Pinned by
`tests/test_katbeam_bds.py::test_eval_block_transient_stays_bounded` (per-block,
scheduler-independent) and `test_stokes_conversion_preserves_complex64`.

**The remaining scaling is dask's, not ours.** The threaded scheduler holds every
live block, so process peak is roughly `n_workers × per-block transient` —
reducing the chunk size alone does *not* help, since more smaller chunks simply
means more in flight. A caller rendering a few hundred frequencies at full
spatial resolution should either accept ~1-2 GB or restrict the scheduler
(`dask.config.set(num_workers=...)`), which drops it back to the per-block
figure.

**The cosine-taper singularity.** katbeam's pattern is
`cos(π·rr)/(1 − 4·rr²)` with `rr = r·1.1889647809329453`, whose denominator
vanishes at `rr = 0.5` — normalised radius `r = 0.4205339031217265`. A grid point
landing there returns a **non-finite value — `inf` in practice, not `NaN`**,
since `cos(π·rr)` is ~6.1e-17 rather than exactly 0 there, so it is a
divide-by-zero rather than a true `0/0` in floating point. `_sanitize` tests with
`~np.isfinite`, so it catches either. Synthesis replaces such samples with the
L'Hôpital limit `π/4 = 0.7853981633974483` and logs the count. This is not
optional: a non-finite value reaching `spline_filter` smears across the entire
slab.

## Baseline-group beam datasets

A MeerKAT+ array mixes two dish types, so a baseline's beam depends on
*which pair* of antennas forms it. `BeamWizard(band="L", group=...)`
assembles that per-pair beam on the fly from two single-telescope BDSs; no
group product is ever written to disk.

### The three groups

| group | p (first antenna) | q (second antenna) | `nstokes` dtype | `jones`/`njones` |
|---|---|---|---|---|
| `MM` | MeerKAT | MeerKAT | `float32` | present |
| `MPM` | MeerKAT | MeerKAT Extension | `complex64` | **absent** |
| `MPMP` | MeerKAT Extension | MeerKAT Extension | `float32` | present |

`mueller`/`nmueller` are `complex64` for all three, as in a
single-telescope BDS.

For a baseline between antennas p and q the visibility is
`V_pq = J_p X J_q^H`, so the coherency-basis block is
`kron(J_p, conj(J_q))` (`utils.jones_to_mueller_cross`). When p and q are
the same telescope this is real up to numerical noise and the Stokes
variables take `.real`, exactly as `mdv_beams_to_bds` does. For `MPM` it
is genuinely complex and is kept that way: discarding the imaginary part
would discard a real part of the mixed-baseline response.

**The `p = MeerKAT` convention is fixed**, matching MS antenna indexing
where MKE antennas follow the MeerKAT ones. A caller needing the opposite
ordering conjugates: baseline reversal Hermitian-conjugates the coherency
matrix, which in the Stokes basis is plain complex conjugation with *no*
transpose, because `P @ S == conj(S)` for the standard linear-feed basis
(`tests/test_group_bds.py::test_swapping_p_and_q_conjugates_the_stokes_block`).
At the coherency level the relation is instead a permutation of the
coherency index `2*receptor_1 + receptor_2` by `[0, 2, 1, 3]`
(`tests/test_jones_mueller.py`) — `kron(A, B)` and `kron(B, A)` differ by
that permutation, not by a transpose.

### Normalisation

Both sides are normalised by their *own* on-axis Jones inverse first (the
stored `njones`), then crossed. The product of two on-axis-normalised
Jones matrices is the identity on axis, so `MPM`'s `nstokes` behaves
exactly like `MM`'s and `MPMP`'s. **A caller predicting apparent flux uses
`nstokes`/`nmueller`**; `stokes`/`mueller` are the raw voltage products.

### Extra attrs

A group dataset carries the usual `fits_header`, `x0`, `y0`, `dx`, `dy`,
`freqs`, plus `group`, `telescope_p` and `telescope_q`. For `MPM` the
single-telescope provenance attrs (`telescope`, `antenna`, `source_file`,
`source_doc`) are dropped, since side p's values would misdescribe a cross
block.

### Provenance attrs on a single-telescope BDS

`mdv_beams_to_bds` copies `PROVENANCE_ATTRS` — `telescope`, `antenna`,
`band`, `source_file`, `source_doc` — from a zarr input's attrs onto the
BDS. Only keys present on the input are copied. The original legacy
mean-beam zarrs carry `band`, and the repaired S0–S4 stores carry all five
keys. `_build_group_bds` reads `telescope` to verify it paired the
right two stores; a BDS missing it **warns and proceeds** rather than
failing, so hand-built and pre-2026 stores stay usable.

### Two MdV generations

| generation | grid | channels | extent | products |
|---|---|---|---|---|
| legacy | 128 x 128 | 1024 | +-4 deg (L), +-2 deg (S) | `MeerKAT_{U,L,S0,S1,S2,S3,S4}` |
| MdV-2026 | 64 x 64 | 63 | +-2 deg (L) | `MeerKAT_L_mdv2026`, `MKE_L` |

`group=None` (the default) resolves the legacy generation, unchanged.
Asking for **any** group switches to MdV-2026, so all three groups are
mutually consistent; the two generations are never mixed within one
wizard.

### Derived S1–S3 mean beams

The RATT mirror at `https://ratt-public-data.s3.af-south-1.amazonaws.com/MeerKATbeams/`
hosts the repaired `MeerKAT_S{0,1,2,3,4}_band_primary_beam.npz` files listed in
[ratt-ru/suricat-beams#30](https://github.com/ratt-ru/suricat-beams/issues/30#issuecomment-7649480769).
For each Drive archive, take `beam[:, -1]` (`array_average`) in HH, HV, VH, VV
order, use `freq_MHz * 1e6` for `chan` and `margin_deg` for both spatial
axes. Store the complex64 values unchanged as
`BEAM(corr, chan, l_beam, m_beam)` with `corr = [XX, XY, YX, YY]`.
The input's `source_file` records the mirror URL.

On the combined S0 and S4 grid, S1, S2 and S3 start at zero-based
indices 256, 512 and 768. Each spans 1024 channels spaced by 875/1024 MHz.
The 2625 MHz join lands at channel 768, 512 or 256 respectively.
The Suricat team repaired S0 channels 1004–1023 and S4 channels 0–20 before
splicing. S0 and S4 contain the same repaired planes as the overlapping
windows. S0 channel 0 also uses the beam from channel 1, retaining its own
1750 MHz frequency. These are the only changes to the original beam samples.

### L band only

Only L band has a matched pair. In L band `beam_eavg_L` (MKE) and
`beam_mavg_L` (MeerKAT) are both 64 x 64, `CDELT1 = 0.0625` deg, 63
channels from 869.375 MHz — identical grids, no resampling. MKE's
`beam_eavg_S3` (2420-3268 MHz, 0.03125 deg, +-1 deg) has no counterpart:
`beam_mavg_S04` aligns exactly in frequency (MKE S3 is its channels
48-110) but sits on a half-size +-0.5 deg grid, while `beam_mavg_S0` +
`beam_mavg_S4` match spatially but leave a 27 MHz hole at 2611-2639 MHz,
straddling the middle of MKE S3. S-band group requests therefore raise.
Single-telescope MKE S3 is unaffected.

`_build_group_bds` requires exactly matching `X`/`Y` axes and `x0`, `y0`,
`dx`, `dy` and performs **no spatial resampling**. Channel centres are
matched within `FREQ_MATCH_ATOL_HZ = 1 kHz` rather than for equality (a
1e9 Hz centre round-tripped through float32 moves by ~64 Hz, against a
13.375 MHz narrowest channel), and both sides are sliced to the
intersection when one covers more channels than the other.

The match must be **injective**: if two of p's channels fall within the
tolerance of one of q's, the assembly raises rather than using q's plane
twice. Nothing downstream could detect that aliasing, since both sides
would still come out the same length. It is unreachable with MdV spacing
and is treated as a corrupt input, not something to resolve by picking a
nearest match. The retained channels must also be **evenly spaced**: the
BDS `fits_header` describes FREQ as a linear axis (`CRVAL3 + k*CDELT3`),
which cannot represent a gapped set — one `CDELT3` misplaces every plane
after the gap — so a gapped intersection raises rather than producing a
dataset whose documented header contradicts its data. When a contiguous
slice does happen, `NAXIS3`, `CRVAL3` and `CDELT3` are refreshed to
describe the sliced cube, since the header must not keep describing p's
unsliced one.

## HCI image inputs

Both pfb-imaging `hci` layouts store the original field direction in
`orig_phase_dir_ra` and `orig_phase_dir_dec` (float64 radians per time bin).
HCI uses this direction as the pointing centre before rephasing. The
variables carry no separate frame, so `BeamWizard` uses the image's celestial
frame. The image reference remains the phase centre (#59).

| HCI layout | Image phase centre and grid | UTC MJD seconds |
|---|---|---|
| Legacy | `fits_header` WCS | `TIME` |
| XRadio 0.0.2 | `coordinate_system_info.reference_direction` (labelled FK5 J2000 RA/Dec in radians), regular centred SIN `l` and `m` axes in radians | `time` |

The native reader reconstructs the two celestial WCS axes from the signed
pixel spacings and the central pixel at `size // 2` on each axis. The
[pointing precedence](beamwizard.md#phase-centre-and-pointing-centre) also
covers cubes with missing or varying directions.

Verified against ratt-ru/pfb-imaging at `25f8278` in
[`stokes2im.py`](https://github.com/ratt-ru/pfb-imaging/blob/25f8278/src/pfb_imaging/utils/stokes2im.py#L698-L699),
[`hci_common.py`](https://github.com/ratt-ru/pfb-imaging/blob/25f8278/src/pfb_imaging/utils/hci_common.py#L324-L331)
and [`hci_xradio.py`](https://github.com/ratt-ru/pfb-imaging/blob/25f8278/src/pfb_imaging/utils/hci_xradio.py#L71-L150).

## xradio zarr

Produced by `bds-to-xradio` from a BDS. Schema:
`(time, frequency, polarization, l, m)`, with `l`/`m` in **radians** (BDS
values are in degrees; `enrich_bds_xradio` converts) and a `direction`
attribute block (`icrs` frame, `SIN` projection, reference = the input
image's phase centre, the tangent point of `l`/`m`). `--pointing-centre`
(a `SkyCoord` string, `"05h21m09.9s +16d38m22s"` or decimal degrees
`"80.29 16.64"`; a component without its own unit is refused — unitless
sexagesimal, colon- or space-separated, and mixed forms such as
`"05:21:09.9 +16d38m22s"` — because astropy would read a unitless RA as
degrees) sets where the dishes point when that is not the image's phase
centre. The default follows the HCI rules above. Rendering internals (interpolation, dim-name canonicalisation,
`enrich_bds_xradio`) live in `beamwizard.md`.

`bds_to_xradio`'s `beam_type` parameter selects the source BDS variable,
resolved through `resolve_elements` (`src/meerkat_beams/utils.py` — it moved
there from `core/bds_to_xradio.py` when `bds-to-fits` became its second
caller, per the shared-code rule). It accepts **all six**
BDS variable names:

```python
if beam_type in ("nstokes", "stokes", "mueller", "nmueller"):
    ...
    label_by_element = beam_type in ("mueller", "nmueller")
elif beam_type in ("njones", "jones"):
    ...
else:
    raise ValueError(
        f"Unknown beam_type '{beam_type}', expected 'nstokes', 'stokes', "
        f"'mueller', 'nmueller', 'njones', or 'jones'"
    )
```

(`utils.py::resolve_elements`). `stokes`/`nstokes` and `mueller`/`nmueller`
share the same IQUV element-pair validation (`elements` like `"II"`,
`"QQ"`), but differ in output polarization labelling: `stokes`/`nstokes`
label by the output Stokes only (`e[1]`, for backward compatibility),
while `mueller`/`nmueller` label by the full 2-character element (e.g.
`"IQ"`) so a 16-term Mueller cube gets unique polarization labels
(`utils.py::resolve_elements`). The `bds_to_xradio` docstring used to list
only four of the six `beam_type`s — it now matches `resolve_elements` — but
the code path remains the source of truth for which names are accepted.

## FITS output (eidos-compatible)

Produced by `bds-to-fits` (`src/meerkat_beams/core/bds_to_fits.py`) from a BDS
alone — no image, no time axis, no parallactic-angle rotation: it is the
*intrinsic* beam, written in the two layouts `eidos` writes
(`eidos/util.py::write_fits` / `write_fits_cube` in the sibling `../eidos`
checkout), so a consumer that reads an eidos beam cube — DDFacet / killMS with
`Beam.Model: FITS` — reads ours the same way.

### Layouts and file names

| mode | files | numpy shape | FITS axes |
|---|---|---|---|
| hypercube (default) | `<prefix>_re.fits`, `<prefix>_im.fits` | `(FREQ, p0, p1, Y, X)` | 5 |
| `--output-eight` (eidos `-o8`) | `<prefix>_{xx,xy,yx,yy}_{re,im}.fits` | `(FREQ, Y, X)` | 3 |

- **Which elements.** A Jones hypercube takes the full 2x2 — `--elements`
  defaults to `XX,XY,YX,YY` and anything less raises (pointing at
  `--output-eight`), because eidos's hypercube is always the full matrix. A
  Stokes/Mueller hypercube takes exactly one element (default `II`, as
  eidos's `-S` selects one Stokes element; `--elements UV` selects the `UV`
  leakage plane). `--output-eight` accepts any Jones subset and refuses
  non-Jones `--beam-type`, exactly as eidos refuses `-o8` with `--Stokes`.
- **`_im` follows `--beam-type`, not the stored dtype**: it is written for
  `jones`/`njones`/`mueller`/`nmueller` and omitted for the real
  `stokes`/`nstokes`, so the file set does not depend on what a particular
  store happens to hold (a real-valued Jones store still yields an all-zero
  `_im`). eidos writes both parts for Jones and only the real part for its
  Stokes/Mueller output.
- Files are overwritten silently, as eidos does. The `prefix` may be a
  remote URI; the handle goes through `UPath`. The parent directory is
  created when missing — for plain local paths and for `file://` URIs alike
  (`UPath.open` does **not** mkdir, so `_write_fits` does it explicitly;
  `memory://`/`s3://` get a harmless no-op or their backend's own semantics).
- **Cab outputs (PR #46).** The cab declares `prefix` as `dtype: str` — a
  prefix is not a file, and declaring it `File` made Stimela's
  `skip_if_outputs` unsatisfiable — plus two *implicit* File outputs,
  `re-fits` = `{prefix}_re.fits` and `im-fits` = `{prefix}_im.fits`, which is
  how downstream steps reference the real files. Implicit outputs are
  excluded from the generated function signature (the core call is
  unchanged), and the file set is too dynamic to declare statically:
  `-o8` writes neither `_re`/`_im`, and `stokes`/`nstokes` writes no `_im`.
  Default `must_exist` semantics apply: a missing declared output blocks a
  `skip_if_outputs` skip, so a `stokes`/`-o8` run re-runs rather than
  falsely skipping. Container dispatch still mounts the output directory
  read-write — with `prefix` no longer path-typed, `_resolve_mounts` picks
  it up from the rendered implicit templates (pinned by
  `tests/test_cab_outputs.py`).

### Header contract

Hypercube (5 axes; numpy order reversed), from `bds_to_fits.cube_header`:

| axis | CTYPE | CRPIX | CRVAL | CDELT | CUNIT |
|---|---|---|---|---|---|
| 1 = X | `px` | `centre0_x + 1` | `0` | `cdelt_x` | `deg` |
| 2 = Y | `py` | `centre0_y + 1` | `0` | `cdelt_y` | `deg` |
| 3 = p1 | `V` (Jones) / `STOKES` | `1` | `0` / Stokes code of the **column** element (`stokes`), or its correlation code (`mueller`) | `1` | (absent) |
| 4 = p0 | `H` (Jones) / `STOKES` | `1` | `0` / Stokes code of the **row** element (`stokes`), or its correlation code (`mueller`) | `1` | (absent) |
| 5 = FREQ | `FREQ` | `1` | `freqs[0]` (Hz) | `df` | `Hz` |

The axis 3/4 `CRVAL` depends on the variable's basis, not just on its labels:

- `stokes`/`nstokes` are genuine Stokes, so they carry the IAU Stokes codes
  `I=1, Q=2, U=3, V=4`.
- `mueller`/`nmueller` are coherency-basis (`kron(J, conj(J))`), and the BDS
  labels their axes IQUV **only positionally**: position 0..3 is the
  coherency pair `(XX, XY, YX, YY)`. They carry the FITS *correlation
  product* codes instead (`XX=-5, YY=-6, XY=-7, YX=-8`, the negative values
  the same `STOKES` axis takes for correlator products): element `II` of
  `nmueller` is the `XX` term (`|Jxx|^2`), **not** a Stokes I→I map.

`--output-eight` files carry the same axes 1-2 plus `FREQ` on axis 3
(`CRPIX3 = 1`, `CRVAL3 = freqs[0]`, `CDELT3 = df`, `CUNIT3 = Hz`).
`CUNIT1/2` are `deg` on both layouts. Extra non-WCS cards on every file:
`TELESCOP` (the BDS `telescope` attr, so `MeerKAT Extension` on the 2026 MKE
store and `MeerKAT` when the attr is absent), `DATE` (ISO-8601 UTC),
`ORIGIN = meerkat-beams`, `BEAMTYPE` (the `--beam-type`), `ELEMNT` (comma
list, or the one element for an `-o8` file) and `PART` (`RE`/`IM`).

`df` follows eidos: `freqs[1] - freqs[0]`, i.e. the axis spacing for a uniform
selection. A **gapped** `--freqs` selection has no single linear
`CDELT` (one value misplaces every plane after the gap), so the mean spacing
`(freqs[-1] - freqs[0]) / (N - 1)` is written **and a warning logged**; a
single channel gets eidos's 1 MHz fallback. **Duplicate** frequencies are
rejected up front with a `ValueError` instead: a repeat makes `CDELT5 = 0`
and `astropy.wcs.WCS` then refuses the header as singular.

### Centre rule and geometry

One `centre0` value drives both the sampled grid and `CRPIX`, so header and
data cannot disagree:

- **native** (no `--pixels`, no `--diameter`): the target axis is
  `(p - x0) * dx`, which reproduces the BDS `X` coordinate exactly, and
  `CRPIX = x0 + 1` — the same value the BDS's own `fits_header` carries.
- **`--pixels` and/or `--diameter`**: `n = --pixels` (or the native size),
  `cdelt = diameter / n` (or the native `dx`), and `centre0 = n / 2` — the
  rule `eidos.util._crpix` uses **in the `../eidos` fork checkout**
  (the `_crpix` fix is `tmolteno/eidos#2`, on top of issue
  `tmolteno/eidos#1`; note `ratt-ru/eidos#1` is an unrelated 2018 packaging
  PR). It puts an odd pixel count's centre *between* two pixels and `CRPIX`
  on `x.5`.

  **Which eidos, and why we may differ from it.** The layout was checked
  against the fork at `../eidos`, which still *reports* version 1.1.2.
  Released ratt-ru eidos 1.1.2 has no `_crpix` at all: its `write_fits`
  (hypercube) writes `CRPIX = n/2` for even `n` / `int(n/2)` for odd, and
  `write_fits_cube` (the `-o8` writer) writes `n/2 + 0.5` / `n/2 + 1` — so
  released eidos sits up to 1.5 px from *its own* reconstruction-grid centre
  (the bug `tmolteno/eidos#1` reports). Our files match the fork's `_crpix`
  (`centre0 + 1`), i.e. they sit **0–1.5 px from released eidos on purpose**:
  our data are sampled on the centre the header names, so peak and `CRPIX`
  agree exactly (`test_beam_peak_sits_at_crpix` pins this).

`--diameter` is in degrees (eidos's `-d`), `--freqs` in **Hz** (eidos's `-f`
is MHz — this package's convention everywhere else).

### Sampling

One interpolation path, `BeamWizard.interpolate_beam` (spline order 3,
off-cube `mode="constant", cval=0`), in frequency blocks sized by
`_BLOCK_ELEMENTS` so the interpolation coordinates stay within the budget —
a grid so large that one channel's own coordinates exceed the budget runs one
channel at a time. The exception is the
common case: **native grid with frequencies that are exact BDS channels**
copies the stored planes instead of resampling them, which is bit-identical
and much faster (`_exact_channel_indices`). Frequencies come from
`BeamWizard._resolve_freqs` (`--freqs` and `--num-freq` are mutually
exclusive) and are validated by `check_freqs`, so `--freq-extrapolation scale`
extends the range by one BDS channel (D19). Target pixels outside the beam
model are filled with 0 and reported once, with the model's `l`/`m` extent and
a count summed over the requested planes. The count is against **scipy's**
zero-fill domain, not a half-pixel footprint: `map_coordinates` with
`mode="constant"` returns `cval` for coordinates outside `[0, n-1]` of an
axis (a pixel at `-0.001` is zeroed, one at `0.0` is not), so the mask uses
`< 0` / `> n-1` and the counted zeros match the data exactly
(`test_off_fov_count_matches_scipy_zero_fill`). The mask is evaluated per
distinct
`nu/nu_e` scale, not just on the nominal grid: on the native grid the nominal
footprint is always inside the cube, but an out-of-band `scale` plane is
evaluated on the edge plane with its offsets scaled (narrower above the band,
wider below), so it can leave the cube even though the nominal grid does not.
The warning names the scaled extent when any such plane is present.

### Deliberate deviations from eidos

Checked against the **`../eidos` fork checkout** (still reporting 1.1.2) at
64 px / 2 deg / 1300 MHz, both layouts: every keyword above is byte-identical
except these, all of which leave the world coordinates unchanged:

1. **`CDELT1`/`CDELT2` and `CRPIX` pairing.** eidos builds
   `CTYPE = (py, px)` and `CDELT = (diam/shape[-2], diam/shape[-1])` on the
   5-axis hypercube — the X/Y labels are swapped relative to its own `CRPIX`,
   which is `crpixx` on axis 1. We write `px`/`py` with `CDELT1 = cdelt_x`.
   On the square grids these files use both values are equal, so pixel→world
   is identical; only the labels change. (The `-o8` writer has the same
   `CDELT` swap, corrected the same way.) Against *released* ratt-ru eidos
   1.1.2 our `CRPIX` also differs by 0–1.5 px — deliberately, see
   *Centre rule* above.
2. **Polarization `CTYPE`s.** eidos writes `H`/`V` only when the channel
   count happens to be 2 (and `Mx`/`My` when it is 4), leaving them blank
   otherwise, with `CUNIT = ''`. We always label Jones axes `H`/`V`
   (row→axis 4, column→axis 3, eidos's assignment), Stokes axes `STOKES`
   with the IAU Stokes code of the element they carry, and Mueller axes
   `STOKES` with its **correlation product code** (`XX=-5` etc., because the
   BDS's IQUV labels there are positional names for the coherency pairs —
   see the header contract above); `CUNIT` is omitted rather than blank.
3. **`DATE`** is ISO-8601 UTC rather than `time.ctime()` (local time) —
   FITS wants ISO-8601 and astropy can parse it back.
4. **`BITPIX`** is `-32`: data are written at BDS precision (float32 /
   complex64 split into re/im), where eidos writes float64 (`-64`).
5. **The complex `mueller`/`nmueller` hypercube gets an `_im` file**, which
   eidos never writes for `-S` (its auto-correlation Mueller is real). Ours
   is a coherency-basis Mueller and genuinely complex — dropping the
   imaginary part would drop a real part of the response.

### Orientation versus eidos — unverified

The `-o8` files' `px`/`py` labels match eidos's own `-o8` CTYPEs, so an
existing `FITSLAxis=±px` parset reads them unchanged. What is **not**
verified is whether the BDS `X` axis points the same physical way as eidos's
last numpy axis: the BDS orientation convention itself is still provisional
(see [`beam-orientation.md`](beam-orientation.md), open M1 validation), and
the hypercube's `CTYPE1`/`CTYPE2` "correction" merely assumes the `-o8`
labelling is the right one (eidos's own hypercube labels its last axis
`py`). Note also that DDFacet/Cattery `LMVoltageBeam` reads only the
eight-file layout, so `-o8` is the layout that actually ships to that
consumer.

### Tests

`tests/test_bds_to_fits.py` (unit, synthetic BDS) pins the header table —
including the Mueller correlation codes and the Stokes IAU codes — the
centre rule via a sub-pixel peak-vs-`CRPIX` check (the assertion eidos's own
`tests/test_fits_centre.py` makes), both layouts, the validation errors
(duplicate frequencies included), the native copy path, the per-scale
off-FOV warning (including a scaled native-grid plane and the half-pixel
edge band scipy zeroes), the near-edge `scale` path with no `interp1d`
slack, `file://` prefixes with a missing parent, a point-beam X/Y-orientation
check, the empty-`elements` default and the `TELESCOP` provenance attr.
`tests/test_cab_outputs.py` (unit) pins the cab output contract: `prefix`
as `str`, the two implicit `{prefix}_re.fits`/`_im.fits` outputs, and the
container-dispatch rw mount they now carry.
`tests/test_bds_to_fits_integration.py` (`integration`, needs
`MBEAMS_BDS_PATH`) renders the real L BDS onto a grid whose pixels land on
stored samples (64 px over 8 deg = twice the native spacing) and compares the
planes back against the store.

## BDS regression testing — coverage nuance

`tests/test_mdv_beams_to_bds.py` (marker `integration`, parametrised over
`cache.SUPPORTED_BANDS`) converts input
data fresh and compares against a reference BDS. It needs
`MBEAMS_REFERENCE_BDS_<BAND>` env vars and the matching input zarr already
in the cache at `cache.input_zarr_path(band)` (not `tests/data/`): the
`tests/conftest.py` warm-up fetches L, and `cache.ensure_band_bds("U")`
fetches U. Only U and L have reference BDSs, so the reference comparisons
skip for all five S bands. Separately, `test_spliced_s_band_inputs` checks
the three cached S1–S3 frequency grids and the shared repaired planes
without a reference BDS. It checks raw on-axis HH at 2625 MHz against
the Suricat `array_average` sample so three identical unrepaired splices
cannot pass. `test_repaired_s_band_edge` compares the 20 S0 and 21 S4
edge planes with S2 by frequency and checks that S0 channels 0 and 1
have identical beams. Verified on 2026-10-25: U and L pass (34 tests,
~80 s, ~27 GB peak RAM, ~5.4 GB of `tempfile` scratch per band, so `TMPDIR`
must point at a disk with room).

This regression test's variable-parametrised checks
(`tests/test_mdv_beams_to_bds.py:207`, `:214`) cover only
`["jones", "njones", "stokes", "nstokes"]` — `mueller`/`nmueller` (added
later, commit `2d6d0dc`) are **not** in this cross-reference suite.
Mueller coverage instead comes from unit tests: `test_bds_to_xradio.py`
(`resolve_elements`/`beam_type` behaviour for `mueller`/`nmueller`),
`test_beam_wizard.py` (prefilter dtype, interpolation, rotation-averaging,
and rendering of the complex `nmueller` variable),
`test_bds_to_fits.py` (rendering one `nmueller` element to FITS), and
`test_beam_orientation_mueller.py` (unit tests for
`scripts/beam_orientation/mueller.py`, the standalone Mueller-solve
script — not the BDS `mueller` variable itself).

## Sources

- `src/meerkat_beams/core/mdv_beams_to_bds.py:26-134` (`mdv_beams_to_bds`;
  antenna-branch asymmetry at `:34-51`, six-variable write at `:113-122`)
- `src/meerkat_beams/core/bds_to_xradio.py` (`bds_to_xradio`; its element
  grammar lives in `src/meerkat_beams/utils.py::resolve_elements`, shared with
  `bds-to-fits`)
- `src/meerkat_beams/core/bds_to_fits.py` (both FITS layouts, header builders,
  `centre0`/`CRPIX` rule, `_freq_cdelta`, the native copy path and the
  off-FOV warning) with `src/meerkat_beams/cabs/bds_to_fits.yml`
  (output contract: `prefix` as `str` plus the implicit `_re`/`_im` outputs)
- `../eidos/eidos/util.py` (`write_fits`, `write_fits_cube`, `_crpix`) — the
  layout we match; note `../eidos` is the **`tmolteno/eidos` fork** checkout
  (upstream `ratt-ru/eidos` has no `_crpix`) — and
  `../eidos/tests/test_fits_centre.py` (the peak-vs-CRPIX
  assertion our unit test mirrors)
- commit `2d6d0dc` ("feat(bds): add mueller term to bds")
- commit `a4c8df7` ("fix: skip antenna selection for zarr input in
  mdv_beams_to_bds")
- `tests/test_mdv_beams_to_bds.py` (`cache.SUPPORTED_BANDS`, `MBEAMS_REFERENCE_BDS_*`,
  `test_spliced_s_band_inputs`, `test_repaired_s_band_edge`, jones/stokes-only
  parametrisation at `:229`, `:236`)
- `tests/test_bds_to_xradio.py`, `tests/test_beam_wizard.py`,
  `tests/test_bds_to_fits.py`, `tests/test_bds_to_fits_integration.py`,
  `tests/test_cab_outputs.py` (cab `prefix`/implicit-output contract),
  `tests/test_beam_orientation_mueller.py` (mueller/nmueller coverage, FITS
  output)
- `tests/conftest.py` (L-band cache warm-up, `MBEAMS_OFFLINE`)
- `src/meerkat_beams/utils.py` (`jones_to_mueller_cross`, `resolve_elements`,
  `GROUP_TELESCOPES`, `FREQ_MATCH_ATOL_HZ`, `_build_group_bds`)
- `tests/test_group_bds.py`, `tests/test_jones_mueller.py`,
  `tests/test_mdv_beams_to_bds_attrs.py`, `tests/test_group_integration.py`
- issue #30 (MeerKAT+ Mueller blocks per baseline group)
