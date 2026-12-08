---
type: Subsystem Notes
title: Beam orientation and (Y, X) map-order conventions
description: The settled (Y, X) rotation-averaged map order, parallactic-angle rotation averaging, the still-provisional beam-orientation convention with its open M1 validation, what the MdV papers and EVLA Memo 219 settle about it (the dVC22 axis signs, receptor 0 = H and the non-IAU frame, the cross-pol-sign symmetry argument behind cgchoza's issue #9 result, the data-frame checklist), and the katbeam comparison probe that corroborates the BDS transpose but not the sign flips.
tags: [beam, orientation, conventions, rotation, parallactic, yx-order, katbeam, iau, receptors, cross-pol]
timestamp: 2026-12-08T16:39:21Z
last_verified_commit: 668a43e
---

# Beam orientation and (Y, X) map-order conventions

Three questions live under "beam orientation" in this repo, and they must not
be conflated. The first two are independent of each other:

1. **Index order of the rotation-averaged map arrays** — SETTLED. `(Y, X)`,
   pinned by tests, landed at commit `616906b`.
2. **Physical orientation convention of the sky→beam-pixel transform**
   (`get_source_coordinates`'s "0 is up, +90 is right") — PROVISIONAL. Not
   yet physically verified; the validation experiment currently does not
   recover a flat/unpolarised calibrator spectrum through the off-axis
   beam. Do not treat this as settled just because (1) is.

A third, narrower question sits underneath both: **whether the BDS's on-disk
trailing axes really are `(Y, X)`** as `mdv_beams_to_bds` labels them. That is
the converter-level question, and it now has independent evidence — see
"Independent probe: the katbeam comparison" below. Its transpose half is
corroborated; its sign-flip half is not addressed. Keep it distinct from (2),
which is about the sky→pixel transform, not the array layout.

## Settled: `(Y, X)` map order

`get_rotation_averaged_beam` (`src/meerkat_beams/utils.py:1374`) returns
`(mean, variance)` maps in `(Y, X)` index order — FITS convention, axis 0 =
m/north, axis 1 = l/east:

```python
if l.ndim == 1 and m.ndim == 1:
    ll, mm = np.meshgrid(l, m)          # utils.py:1520, default indexing="xy"
elif l.ndim == 2 and m.ndim == 2:
    ...
    ll, mm = l, m                        # 2D inputs passed through as-is
```

For 1D `l`/`m` inputs the default `np.meshgrid(l, m)` (`"xy"` indexing, not
`"ij"`) gives shape `(len(m), len(l)) = (NY, NX)` directly — no transpose
needed. With `spi` given (or a single frequency) the returned shape is
`(NY, NX)`; otherwise `(NFREQ, NY, NX)`. 2D `l`/`m` inputs must already be
`(Y, X)`-shaped grids and are passed through in that orientation
(`utils.py:1469` docstring).

The pfb-imaging `hci` command consumes these maps as `(Y, X)` with **no
on-receipt transpose** (confirmed by pfb-imaging's own
`docs/wiki/image-and-beam-orientation.md`). See `docs/wiki/beamwizard.md`
for the surrounding `BeamWizard` API.

breifast is a separate case: it has **not adopted this package yet**.
breifast's own beam-fetch path still produces the old `(X, Y)` order, so
its existing on-receipt transpose (`killick-polishes-silver` @ `0a898bb`)
is **currently correct** and must not be touched. Removing it now would
introduce a bug, not fix one.

**Post-mortem (why this took a while to notice):** the array order used to
be `(X, Y)` (`np.meshgrid(l, m, indexing="ij")`) in this package. killick
found the bug via a covariance-map reference pixel — `rho[x, y] = 1.000` vs
`rho[y, x] = -0.15` — and patched breifast to transpose on receipt
(`killick-polishes-silver` @ `0a898bb`) as a stopgap. The bug was invisible
almost everywhere else because the MeerKAT rotation-averaged beam is nearly
circularly symmetric, so a transpose of the map barely changes it. Fixed in
this package at commit `616906b`. Per issue #14, breifast's on-receipt
transpose will become stale — and should be removed — **once breifast
switches to consuming this package's `(Y, X)` maps directly**; until then
the transpose remains correct and issue #14 explicitly says not to action
it yet.

Pinned by (`tests/test_beam_wizard.py`):
`test_rotation_averaged_beam_1d_lm_returns_y_x_order`,
`test_rotation_averaged_beam_map_indexes_as_y_x`,
`test_rotation_averaged_beam_2d_lm`,
`test_rotation_averaged_beam_mismatched_2d_raises`.

## Rotation averaging

Two `BeamWizard` methods rotate through parallactic angle:

- `get_time_variable_beamgain` — beam gain along one source's track through
  the beam as parallactic angle rotates over the supplied `times`. With
  `spi` given, returns a frequency-averaged gain weighted by
  `(f/f0)**spi`.
- `get_rotation_averaged_beam` (`utils.py:1374`, described above) — mean +
  variance over the same parallactic-angle rotations, but for a full l/m
  grid (degrees) instead of a single source track. `time_stepping`
  subsamples the time axis; `pixel_stepping > 1` computes on a coarser
  spatial grid and linearly upsamples back (`map_coordinates`) to the full
  grid; `chunk_size` bounds memory for large grids. `average="azimuth"`
  instead averages over a uniform full turn of `num_angles` angles (no time
  axis needed, circularly symmetric result), `pointing_centre=` overrides
  the pointing centre per call, and `phase_centre=` maps an l/m grid about
  another tangent point onto the pointing's SIN plane first — all documented
  in `beamwizard.md`. None changes the `(Y, X)` output order, and the phase
  mapping happens before, and independently of, the provisional
  sky-to-beam transform below.

Pinned by `test_time_variable_beamgain_at_centre`,
`test_rotation_averaged_beam_on_axis`,
`test_rotation_averaged_beam_spi_collapses_freq`
(`tests/test_beam_wizard.py`).

## PROVISIONAL: the orientation convention

`get_source_coordinates` (`utils.py:1153`) converts a source's separation
and position angle from the pointing centre into beam-pixel offsets:

```python
# convert to pixel position
# confused about angles, but experiments show that 0 is up and +90 is right
x = signs[0] * seps.deg * np.sin(angles.rad)
y = signs[1] * seps.deg * np.cos(angles.rad)
if swap:
    x, y = y, x
if self.flip_y:
    y = -y
```

(`utils.py:1186-1194`; the `flip_y` lines are off by default, see below). That inline comment is original and accurate: this
convention has **never been rigorously verified**, only assumed. It is not
equivalent in status to the `(Y, X)` map order above — do not present it as
settled.

**The M1 validation experiment.** The intended check is to recover PKS
1934-638's known-flat, unpolarised spectrum through the beam's off-axis
Mueller matrix as parallactic angle rotates (see the design context folded
into `docs/wiki/design-decisions.md`). As of this branch, the recovered
Stokes dynamic spectra for the offset pointings are **not flat/unpolarised**
as expected — the convention has not passed validation. PR #8's merge note
called this the top-priority blocking item; PR #8 merged without resolving
it, and it is now tracked by issues #9–#12 (below).

**Falsification method.** `scripts/test_beam_orientation.py` runs the full
pipeline (download calibrator MS → phase-rotate → noise-weighted baseline
average → assemble Mueller → solve for the source spectrum → plot) once per
perturbation in a fixed dict (`scripts/test_beam_orientation.py:48-53`):

```python
PERTURBATIONS: dict[str, tuple[tuple[int, int], bool]] = {
    "none": ((1, 1), False),
    "flip_x": ((-1, 1), False),
    "flip_y": ((1, -1), False),
    "swap_xy": ((1, 1), True),
}
```

Each `(signs, swap)` pair is fed straight through to
`get_source_coordinates`'s `signs`/`swap` keyword arguments via
`scripts/beam_orientation/mueller.py::assemble_mueller`, which calls
`bw.get_source_coordinates(srcpos, times=times, loc=loc, signs=signs,
swap=swap)` before looping over the 16 `(i, j)` Mueller index pairs
(`mueller.py:91-121`). The success criterion for validating the convention
is that `flip_x`/`flip_y`/`swap_xy` must look **visibly worse** than `none`
(less flat, more spuriously polarised) for every offset field — that has
not yet been confirmed for all fields. Pinned (propagation of `signs`/`swap`
through `assemble_mueller`, not the physical-correctness question):
`tests/test_beam_orientation_mueller.py::test_assemble_mueller_signs_swap_propagate`.

**`flip_y`: interim default, reverted (November–December 2026).** Since
`668a43e`, `BeamWizard.flip_y` defaults to `False` and the MdV patterns are
used as supplied. The rest of this paragraph records why it was turned on in
0.4.0rc1/rc2 (`0496366`). With it on, it negates the beam-frame `m` inside `lm_to_pixel`'s `angle` path, after
the parallactic rotation: the supplied patterns are flipped vertically, as
`docs/beam_orientation_diagram.pdf` says they must be ("Upward side of beam
(i.e. flip patterns vertically)"). The evidence is pfb-imaging's ESO137-006
MeerKAT+ residual diagnostic: with a fixed deconvolved model, re-evaluating
the per-scan beams with this flip lowered the residual around the brightest
sources (by 14-19% around the worst of them) where `flip_x` was neutral. That
model was deconvolved under the unflipped beam, so the comparison favoured the
old orientation and the flip still won near sources. It was meant as a
stop-gap, not a validation of the convention. It was reverted after issue #9
found the npz stores `m` ascending (item 4 below), so the flip turned the
pattern upside down.

The renders (`get_rotation_averaged_beam`, `get_time_freq_beam`, and through
them every pfb-imaging consumer) and `get_source_coordinates` (and so
`get_time_variable_beamgain`) all take the flip; `bds_to_fits` (the BDS's own
frame) does not. Set `wizard.flip_y = True` to reproduce the rc1/rc2
behaviour.

Until `193dddb` only the renders took it, so a point gain sampled the
unflipped pattern while the maps were flipped: on the L cube 0.4 deg off the
pointing over a 1 h track, the time-mean point gain was 0.7717 against a
rotation-averaged 0.7472 at 1300 MHz (0.6773 against 0.6573 at 1700 MHz),
and pfb-imaging's `hci` injected transients up to 3.6% off its own
`beam_weight` (ratt-ru/pfb-imaging#417). `get_source_coordinates` now
negates its beam-frame `m` after `signs`/`swap`, so it lands on the pixel
`lm_to_pixel(l, m, angle=q)` gives the renders, and the point gain matches
the rotation average to 1e-4. Pinned by
`test_source_coordinates_sample_the_rendered_pixel` (`tests/test_beam_wizard.py`),
to 5e-3 pixel with `flip_y` on and off; the two were up to 24 pixels apart
before.

**The M1 perturbations are relative to the default.** `assemble_mueller`
passes `signs`/`swap` into `get_source_coordinates`, which applies `flip_y`
after them. With the default off, `none` is the unflipped pattern and the
`flip_y` entry `(1, -1)` is the vertical flip. So M1 runs before `193dddb`
and from `668a43e` on are in the same frame. Runs from `193dddb` up to
`668a43e` had `none` flipped and the `flip_y` entry cancelling it; reproduce
one with `bw.flip_y = True` on the wizard `scripts/test_beam_orientation.py`
builds.

**Convention knobs still under investigation** (per PR #8's M1 checklist):
phase-rotation exponent sign, w-term sign — `scripts/beam_orientation/phase_rotate.py`'s
docstring records the sign convention currently being validated (a `+2πi`
exponent, `w·(Δn − 1)` w-term) and flags both signs as candidate flips if
the parallactic-angle controls above don't isolate the issue — `T` vs
`T*`, and a possible BDS Y-axis flip (settled since: no flip, item 4
below). The literature review below adds three
more, none of them in `PERTURBATIONS` yet: the **cross-pol sign** (negating
`jones[0, 1]` and `jones[1, 0]`, which equals cgchoza's handedness flip), the
**receptor swap** `H ⇄ V` (the IAU relabelling), and the **frame of the
data** (labelling, parallactic correction, cross-hand-phase branch).

## What the literature settles, and what it does not (December 2026)

Evidence: [literature.md](literature.md) (de Villiers 2023 "dV23",
de Villiers & Cotton 2022 "dVC22", EVLA Memo 219 "M219"). Prompted by
cgchoza's report on issue #9 (2026-12-03), summarised first because the
analysis below explains it.

**cgchoza's result.** cgchoza corrected four overlapping Galactic Centre
L-band pointings in full Stokes. They were calibrated with polkat, so
parallactic angle was corrected and the polarisation angle set. cgchoza
rotated `nstokes` into the sky frame per time and inverted it per pixel.
The only change that improved every test was flipping the polarisation
frame's handedness: conjugating the Stokes Mueller by
`F = diag(1, 1, −1, −1)` before the sky rotation, with the pattern
**unflipped**, as 0.1.0 placed it. That cut the 1.44 GHz overlap bias from
1.46%/1.93% (Q/U, I-only beam) to 0.26%/0.40%. Pattern mirrors without `F`
did worse:

- `flip_y` matched `F` from 0.91 to 1.34 GHz but failed at 1.44 and
  1.55 GHz, doing worse there than an I-only correction.
- `flip_x` matched at 0.91 GHz and failed at 1.44 GHz.
- `swap_xy` matched everywhere, but it is ruled out: Stokes I is elongated
  2–8% along the stored `Y` axis (within 5°), as the papers say it is
  vertically.

A polarised pulsar (B1742−30) followed in time showed the time-variable
leakage is real but could not discriminate between the models.

### Settled

1. **The unflipped sky→beam mapping is dVC22's.** `get_source_coordinates`
   takes the position angle in the `AltAz` frame. astropy measures that
   from the frame's pole (the zenith) toward increasing longitude
   (azimuth), so `sin → x` points to higher azimuth and `cos → y` points
   up. "0 is up and +90 is right" is exactly dVC22 Eqs 1–2: `+l` = target
   at higher azimuth, `+m` = target above. With `flip_y = False` the code
   samples the BDS as if its arrays hold `l` and `m` ascending, which is
   what the BDS `X`/`Y` coordinates say. `flip_y = True` is right only if
   MdV stored `m` descending, which item 4 rules out. `flip_y = False` is
   the default again since `668a43e`.
2. **Receptor 0 is H, and Q is positive for H.** dVC22 and the diagram
   ("HV (horizontal dipole response to vertical polarized wavefront)") give
   `E_pq` with `p` = receptor and `q` = field, which is the BDS's
   `[[HH, HV], [VH, VV]]`. dV23 Eqs 4–7 are reproduced exactly by the BDS
   conversion, checked numerically. So the BDS is in MeerKAT's native frame
   (`X = H`), **not the IAU frame** (`X = V`, M219 §3). In the feed frame at
   zero parallactic angle, BDS `Q` and `V` are minus their IAU values and
   `U` is unchanged.
3. **The axes are not transposed.** Both papers put the elongation along
   the vertical. The katbeam probe and cgchoza's ellipticity check both
   find it on stored `Y`.

4. **The npz stores `m` ascending** (cgchoza's question 2; settled on
   issue #9, December 2026). The diagram's inset shows "Downward side of
   beam" at the *top* and says "flip patterns vertically". That is exactly
   how an `m`-ascending array looks when drawn with matplotlib's default
   `imshow(origin="upper")`, with row 0 (most negative `m`) on top. On its
   own the diagram fits either reading, and the papers give no array layout.
   Two checks decided it. cgchoza's inset was redrawn from the 1500 MHz
   array with row 0 on top and matched it, lopsided lobes included. The
   diagram labels that top edge the beam's downward side, so increasing `m`
   is up. bennahugo then confirmed that flipping y is not needed. So "flip
   patterns vertically" describes the figure, not the array, and the
   `flip_y` default was reverted (`668a43e`). MdV has not confirmed this
   directly.

### Not settled by any source

5. **Which way the H and V unit vectors point** (cgchoza's question 1). No
   source states their direction or their handedness with the propagation
   direction. MdV's L-band release is named
   `..._aa_xyphase_corrected_...`, so a cross-hand (xy) phase correction was
   applied to the holography, but its sign convention is not recorded. M219
   shows why that sign is fragile:
   - an xy-phase solved without a polarised source of known `U` cannot tell
     φ from φ + π;
   - every S-band H dipole is effectively reverse-wired.

   Only MdV can answer 5 directly.

### Why cgchoza's fix and the mirrors look alike: a symmetry argument

Two identities, both checked numerically against `jones_to_mueller` and
`mueller_to_stokes`:

- Negating both cross-pol beams, `J → P J P` with `P = diag(1, −1)`, is
  exactly `M → F M F` in the Stokes basis. So cgchoza's handedness flip is a
  **cross-pol sign flip**. That is also what a 180° error in the
  holography's xy-phase correction would do: it multiplies `E_HV` by
  `e^{iδ}` and `E_VH` by `e^{−iδ}`.
- Swapping the receptors, `J → X J X` with `X = [[0, 1], [1, 0]]`, is
  `M → D M D` with `D = diag(1, −1, 1, −1)`. `D·F = diag(1, −1, −1, 1)` is a
  feed rotation of 90° (Q and U both negated), applied to the polarisation
  frame alone. So a swap and a handedness flip are **not** the same
  operation. They differ by exactly that 90°: with `R(ψ)` the Stokes
  rotation for a feed at parallactic angle ψ (Q/U turned by 2ψ),
  `R(ψ) D M D R(ψ)ᵀ = R(ψ + 90°) F M F R(ψ + 90°)ᵀ`, while
  `R(ψ) F M F R(ψ)ᵀ` is different. Both identities were checked
  numerically. A sweep that pairs `F` with 0° and 90° offsets of the
  polarisation rotation therefore contains the swap. Which offset won tells
  you whether a result is a genuine sign flip or just the `H ⇄ V`
  relabelling.

A dish symmetric about its vertical plane satisfies
`J(−l, m) = P J(l, m) P`: the mirror reverses the H component and leaves V
alone. MeerKAT's optics are symmetric about that plane (dV23 §2). So
**wherever the symmetry holds, `flip_x` is indistinguishable from `F`**. The
feed and dipoles are nominally symmetric about the horizontal plane too, so
`flip_y ≈ F` for the feed-dominated cross-pol. The offset-Gregorian optics
are not symmetric top to bottom, though (dV23 §3.2's vertical profile). Both
symmetries break in the upper band, where the OMT's asymmetric TE21 mode
switches on: dVC22 sees cross-pol asymmetry "above 1284 MHz" and puts the
cutoff at 1387 MHz. This predicts cgchoza's pattern: the mirrors stand in
for `F` low in the band and fail at 1.44 and 1.55 GHz. **Above about
1.4 GHz is where the knobs separate. Run discriminating tests there.**

**Tension with the `flip_y` evidence.** `F` leaves the `I→I` Mueller element
unchanged. If pfb-imaging's ESO137-006 diagnostic, the basis for the
interim `flip_y` default, was Stokes I only, the receptor handedness cannot
explain its preference. It would then be evidence about the sign of `m` in
the I pattern's vertically asymmetric part, or about a flip elsewhere in
pfb-imaging's chain. That points the other way from item 1 and cgchoza's
result. Items 1 and 4 won: the default is unflipped since `668a43e`. Why the
ESO137-006 residuals preferred the flip is still unexplained. Issues #9–#12
stay open for the receptor frame and the M1 validation.

### The data's frame (M219): check it in every orientation test

A beam test compares the beam's frame with the data's. Before trusting a
result, establish all of the following:

- **Which correction the beam needs (issue #9, December 2026).** The BDS
  is in MeerKAT's native receptor frame (receptor 0 = H), not IAU. Use the
  pattern with `flip_y = False` in both cases below; only the receptor
  labels differ.
  - **IAU-relabelled data** (`X = V`: feed flip plus `RECEPTOR_ANGLE` set
    to 0, by PrepKAT or polkat) need the beam's receptors swapped to match:
    `R(ψ) D M D R(ψ)ᵀ` once derotated to the sky frame. This is cgchoza's
    winning Galactic Centre correction on polkat data,
    `R(ψ + 90°) F M F R(ψ + 90°)ᵀ`, by the identity above.
  - **Native data** (`X = H`, a default export) share the BDS labels, so
    no swap (next bullet). If such data were derotated, the beam's rotation
    must use the receptor angle the derotation used (mvftoms writes −90°).
    That case has not been tested against data.

  meerkat-beams cannot tell which case applies. The MS records it only
  sometimes: PrepKAT leaves the `PREPKAT_FEED_FLIP` keyword and polkat a
  flag version (both below). The consumer must check; pfb-imaging is to
  detect it. Without such a record the orientation cannot be guaranteed.
- **Receptor labelling.** A default MeerKAT archive export, MS included,
  has `X = H` (M219 §4.2 and its footnote 13), the same as the BDS. The BDS
  then applies to the feed-frame data directly. If the MS or a pipeline has
  been relabelled to IAU (`X = V`), swap the beam to match (`X J X`, or
  `D M D` in Stokes). Look at the `FEED` table (`POLARIZATION_TYPE`,
  `RECEPTOR_ANGLE`) and the pipeline's documentation; do not assume.
  - **PrepKAT `feed_flip`** (`JSKenyon/PrepKAT`,
    `prepkat/feed_flip/__init__.py`) is one such relabelling. Per row it
    rewrites `(XX, XY, YX, YY)` as `(YY, YX, XY, XX)`, which is `A V Aᴴ`
    with `A = [[0, 1], [1, 0]]`, the same as `A J_p` and `A J_q` for both
    antennas. So it is the pure receptor swap: data Stokes go through `D`
    (Q and V negated, U unchanged), and the BDS needs `D M D` to match.
    It has no sign change, so at S band the reversed H dipole is still
    there for cross-hand calibration to absorb. It does not relabel
    `CORR_TYPE`, so the column labelled `XX` then holds `VV`.
  - It marks each flipped column with the keyword `PREPKAT_FEED_FLIP`.
    Check for it: `pt.table(ms).getcolkeywords("DATA")`. Only `DATA`,
    `WEIGHT_SPECTRUM` and `FLAG` are flipped by default.
    `CORRECTED_DATA`, `MODEL_DATA`, `WEIGHT` and `SIGMA*` keep the old
    order unless passed with `--column`. Check the keyword on the column
    the test actually reads (M1 reads `CORRECTED_DATA`).
  - It also sets every `FEED::RECEPTOR_ANGLE` to 0 and keeps no copy of
    the previous values. Any parallactic correction applied afterwards
    (which adds the receptor angle) therefore uses a zero receptor angle,
    whatever the export wrote.
  - **polkat** (`AKHughes1994/polkat` at `78ef232`) does the same by
    default (`CAL_1GC_RENAME_FEEDS = True` in `oxkat/config.py`). Its 1GC
    step `SWPHV` runs `tools/correct_parang.py -ad -npa`, which rewrites
    `DATA` in place as `A V A` with `A` the unit anti-diagonal: the same
    pure swap. Step `ZEROF` (`oxkat/1GC_02_zero_feed.py`) then sets every
    `FEED::RECEPTOR_ANGLE` to 0. Only `DATA` is swapped, not
    `WEIGHT_SPECTRUM` or `FLAG`. It writes no column keyword; the marker is
    the flag version `after_swap_and_zero`.
- **Parallactic correction.** If the data were derotated (CASA
  `parang=True`, polkat; cgchoza's case), rotate the beam's polarisation
  axes into the sky frame too, not only its sampling position. The M1 script
  (`scripts/test_beam_orientation.py`) reads `CORRECTED_DATA` and rotates
  only where the source samples the beam, so **it assumes feed-frame,
  non-derotated data**.
- **Cross-hand-phase branch.** A cross-hand phase solved without the known
  sign of a polarised calibrator's `U` leaves φ versus φ + π open. On the
  data side that is `F` again: a π shift negates both cross-hands. Expect H
  reverse-wired at S band.
- **The mean-beam floor.** dV23 Table 3 puts the median error in
  instrumental polarisation at about 0.9% at 1500 MHz for the array-average
  beam, before any convention error. Residuals at that level do not reject a
  convention.

**cgchoza's question 3, for M1 itself.** The calibration provenance of the
cached `pks1934_offset.ms` (parallactic correction, cross-hand branch,
relabelling) is **not recorded in this repo**. Read it from the MS's
`HISTORY` and `FEED` tables before the next M1 run; the MS was not on disk
when this section was written. If it was derotated, M1's model is wrong
independently of any beam flip.

### Next tests, in order

1. Add the cross-pol sign (`F`, with `flip_y = False`) and the receptor
   swap (`D`) to M1's `PERTURBATIONS`, and run them alongside `flip_y`
   above 1.39 GHz. Do the same in cgchoza's overlap test.
2. Settle the data frame of the M1 MS (above).
3. Ask MdV three things: confirm the npz stores `m` ascending per Eq 2
   (now the default); which way do the H and V unit vectors point; and what
   sign convention did the xy-phase correction use?

**Deferred to:**
- issue #9 — diagnose why the recovered offset-field spectra aren't flat
- issue #10 — run the `flip_x`/`flip_y`/`swap_xy` controls for all offset
  fields (Offset3/Offset4 still outstanding)
- issue #11 — document the verified convention (AGENTS.md + code comments,
  replacing the "confused about angles" note) once resolved
- issue #12 — add an `integration`/`slow` regression test pinning the
  verified convention so it can't silently regress

## Independent probe: the katbeam comparison

`scripts/compare_katbeam.py` compares this repo's MdV-derived BDS beams
against `katbeam`'s analytic JimBeam model, and its orientation sweep is a
second probe of the axis question above. It is independent of the M1
experiment *in method* — an image-plane model comparison rather than a
visibility-based calibrator solve — but the two beam models are **not**
independent in data provenance; see "How well the two models actually agree"
below before leaning on it. Re-run with:

```bash
uv sync --group dev --extra full          # dev pins katbeam git main (S band)
uv run python scripts/compare_katbeam.py --band L --freqs 900 1070 1284 1500 1650
```

It perturbs **our** maps (`none`/`flip_x`/`flip_y`/`swap_xy`) while holding
katbeam fixed, so the winning label reads directly as a statement about the
BDS convention. Scored by mainlobe RMS residual, averaged over frequency.

**Verdict is split. Read both halves.**

**1. The transpose is decisively rejected — `(Y, X)` corroborated.** Measured
on a cache-built L-band BDS across 900–1650 MHz:

| product | `none` | `swap_xy` | penalty |
|---|---|---|---|
| HH | 2.535e-3 | 1.440e-2 | ×5.68 |
| VV | 2.822e-3 | 2.829e-2 | ×10.03 |
| I | 2.544e-3 | 1.767e-2 | ×6.95 |

All three products agree and the margin is large, so the BDS trailing axes
are labelled the right way round — the `mdv_beams_to_bds.py:86`/`:118-123`
`Y,X` assumption (whose inline comment flags itself as unverified) is
corroborated. `fwhm_vs_freq.png` shows the same thing directly and more
simply: **both** models put the m-axis FWHM above the l-axis, and `ours_l`
tracks `katbeam_l` rather than `katbeam_m`. A transposed BDS would swap that
pairing.

**2. The sign flips are NOT discriminated. This probe says nothing about
them.** `flip_x` on VV scores ×1.05 against `none` — indistinguishable.
The reason is physical: MeerKAT's squint is ~0.05–1 arcmin while the BDS
pixel is 0.0625 deg = 3.75 arcmin, so the beam is effectively even in both
axes at this sampling and a mirror is nearly a no-op. **The `flip_x`/`flip_y`
sign conventions remain entirely with the M1 experiment**; nothing here
closes them.

### The one-pixel mirror artifact (fixed; do not reintroduce)

The sweep initially reported `flip_x`/`flip_y` penalties of ×17–21, which
looked like strong evidence and was entirely spurious. An even-sized grid
centred on a pixel is **not** symmetric about zero: the L-band X axis runs
`-4.0 .. +3.9375` with 64 negative samples, one zero, and 63 positive, so
reversing it displaces the zero point by a whole pixel. The naive mirror was
therefore a mirror *plus a translation*, and the translation dominated —
at 1284 MHz naive `flip_x` scored 5.21e-2 while a pure one-pixel roll with no
mirror at all scored 5.14e-2. Corrected, `flip_x` scores 2.37e-3 against
2.75e-3 for `none`.

`registration_roll()` (`scripts/compare_katbeam.py`) now rolls by
`2*i0 - n + 1` after a reverse; `orientation_sweep` always passes the
coordinate arrays. `swap_xy` needs no correction, because it displaces no
coordinate (the X and Y grids are identical) — which is why it stayed the
only trustworthy control throughout. Pinned by
`test_registration_roll_is_one_pixel_for_the_bds_style_even_grid`,
`test_apply_orientation_with_coords_reregisters_a_mirror_symmetric_map`, and
`test_orientation_sweep_does_not_penalise_a_symmetric_beam_for_flips`
(`tests/test_compare_katbeam.py`).

**Any future orientation tooling on this grid inherits the same trap.**

### How well the two models actually agree

Mainlobe (r < HWHM) Stokes I residuals are 1.4–3.5e-3 of peak, with
`median_frac_diff` inside 0.2%, and FWHM agrees to 0.1–0.3% on both axes
across 900–1650 MHz (±0.5% channel-to-channel, degrading to ±2–4% only at
the extreme band edges). **This agreement is not fully independent**:
katbeam's squint/FWHM tables were themselves measured by MeerKAT holography
at 60 deg elevation, so both models trace back to the same measurement
programme. Treat it as a consistency check, not as two independent models
converging.

Where they genuinely part company:

- **Cross-polarisation.** katbeam models `|Jhv|²+|Jvh|²` as exactly zero. Ours
  shows the expected four-lobe clover-leaf — nulling on axis, peaking off axis
  diagonally at ~±0.7 deg — reaching 6.8e-4 of peak at 900 MHz and rising to
  3.8e-3 at 1650 MHz.
- **Sidelobes.** katbeam's cosine taper keeps ringing with a 1/r² envelope and
  its own docstring disclaims sidelobe accuracy, so residuals are reported per
  radial region (`mainlobe` / `near` / `far`) and never aggregated field-wide.
  The BDS field spans ~8 HWHM, so a single number would be dominated by a
  region katbeam makes no claim about.
- **Azimuthal structure.** `radial_*.png` shades our ±1σ azimuthal scatter;
  katbeam's is essentially zero-width by construction.

katbeam caveats worth knowing: `cos(pi*rr)/(1-4*rr**2)` is 0/0 at `rr = 0.5`
(`r ≈ 0.42053` in FWHM units) so a grid point landing exactly there yields
NaN — non-finite samples are counted and reported (zero occurrences on this
grid). And PyPI's only release (0.1) predates the S-band model and carries a
narrower L table (900–1650 MHz vs 856–1712), which is why the dev/test groups
pin katbeam from git main.

## Validation tooling (implemented as designed)

The pieces below are implemented and tested; only the *physical-correctness
conclusion* they're meant to produce is still open.

- **MS selection + pointing-centre resolution**
  (`scripts/beam_orientation/ms_io.py`, read with `arcae` — it used dask-ms
  until issue #28; the port is bit-identical on the bundled test MS).
  `read_ms(path, field_id)` selects the main-table rows of a single
  `FIELD_ID` with a NumPy mask and asserts they span exactly one
  `DATA_DESC_ID` (`ms_io.py:118-134`). Do not reintroduce TaQL here:
  arcae's `Table.from_taql` aborts the interpreter (an uncaught C++
  exception, no Python traceback) on a missing path or a path containing a
  quote, whereas `arcae.table` raises a catchable `ArrowInvalid`. The phase
  centre is `FIELD.PHASE_DIR[field_id]`, i.e. `FIELD_ID` used as a row number. arcae returns boolean columns
  (`FLAG`, `FLAG_ROW`) as `uint8`, so they are cast to `bool` before use.
  `_resolve_pointing_centre` (`ms_io.py:89-101`) is a two-tier resolver:
  first tries `_read_pointing_table`, which averages the MS `POINTING`
  table's `DIRECTION` over rows whose `TIME` falls in the selected field's
  scan window (`ms_io.py:64-86`); on any failure (missing table, empty
  table, missing columns, no matching rows) it falls back to a hardcoded
  `ORIGINAL_POINTING` dict keyed by `FIELD_ID` (`ms_io.py:31-37`).
  **Note:** that fallback dict's comment block records that the field names
  for `Offset1` and `J1939-6342` were originally swapped and have since
  been corrected in `ms_io.py:18-30` — cite `ms_io.py`, not the design
  spec, for the correct per-field `(ra, dec)` values.
- **Plots** (`scripts/beam_orientation/plots.py`): per-Stokes
  dynamic-spectrum (`dyn_spectrum`), time-profile (`time_profile`), and
  frequency-profile (`freq_profile`) plots of the apparent source, the
  recovered source, and the beam (Stokes-Mueller diagonal).
- **Calibrator MS caching** (`scripts/beam_orientation/download.py`): the
  PKS 1934-638 calibrator MS is cached at
  `cache.cache_root()/test_ms/<MS_BASENAME>/`
  (`MS_BASENAME = "pks1934_offset.ms"`, `download.py:25-40`) — same
  unlocked, single-process download posture as the per-band BDS cache (see
  `docs/wiki/beamwizard.md` / `AGENTS.md` cache section).
- **Single source of truth for calibrator facts** (`tests/conftest.py`):
  `test_ms_gdrive_id` (line 20), the calibrator `ra`/`dec` strings (lines
  23-24), and the `CALIBRATOR_SPECTRUM` polynomial coefficients for PKS
  1934-638's known flux model (lines 28-36). Both
  `scripts/test_beam_orientation.py` and the test suite import these
  directly rather than duplicating them.

Pinned by `tests/test_beam_orientation_ms_io.py`,
`tests/test_beam_orientation_plots.py`.

## Cross-refs

- pfb-imaging `docs/wiki/image-and-beam-orientation.md` documents the
  downstream `hci` consumer: it fills `(ny, nx)` buffers directly from
  `get_rotation_averaged_beam`'s `(Y, X)`-ordered output (that page's §3
  cites this repo's `616906b`). It also independently pins that the
  MdV-derived beam grid (`bds.X`/`bds.Y`) is degrees, centred on 0,
  ascending — useful context if you're chasing the "BDS Y-axis flip" knob
  above. That page does **not** cover the physical beam-orientation
  convention question above; that is owned here (PR #8's M1).
- issue #13 (this repo, closed 2026-10-13) — pfb-imaging `hci` conformance
  with the `(ny, nx)` order. Done: ratt-ru/pfb-imaging#237 merged, `hci`
  fills `(Y, X)` buffers with no implicit transpose, validated against an
  asymmetric analytic beam (pfb-imaging wiki §5–6), and pfb-imaging pins
  `meerkat-beams>=0.1.0` from PyPI.
- issue #14 — breifast has not adopted this package yet; its current
  on-receipt transpose remains correct (do not touch it). The transpose
  will become stale, and should be dropped, once breifast adopts this
  package — see post-mortem above and issue #14's explicit "do not action
  until breifast actually switches" note.
  breifast should adopt `meerkat-beams` from PyPI, not suricat-beams (the
  upstream port is dropped, issue #21).
- issue #15 — port killick's per-pixel time-covariance accumulation and
  chase an outstanding ~24x amplitude discrepancy between per-channel and
  frequency-averaged beam tracks.

Sources: `src/meerkat_beams/katbeam_bds.py` (`KATBEAM_MODEL_FOR_BAND`,
`require_model`), `scripts/compare_katbeam.py` (`registration_roll`,
`apply_orientation`, `orientation_sweep`, `residual_stats`),
`tests/test_compare_katbeam.py` (hermetic unit tests, including the
one-pixel-mirror regression guards),
`outputs/compare_katbeam/L/metrics.json` (generated, untracked -- regenerate
with the command above), `pyproject.toml` (katbeam git-main pin in the `dev`
and `test` groups), `src/meerkat_beams/core/mdv_beams_to_bds.py:86,118-123` (the
`Y,X` assumption this probe tests),
`src/meerkat_beams/utils.py:1153-1195` (`get_source_coordinates`),
`src/meerkat_beams/utils.py:1374-1661` (`get_rotation_averaged_beam`),
`tests/test_beam_wizard.py` (tests listed above),
`scripts/test_beam_orientation.py:1-53`,
`scripts/beam_orientation/mueller.py:91-131` (`assemble_mueller`),
`scripts/beam_orientation/ms_io.py:18-191`,
`scripts/beam_orientation/plots.py`, `scripts/beam_orientation/download.py`,
`scripts/beam_orientation/phase_rotate.py:1-13`, `tests/conftest.py:14-32`,
`tests/test_beam_orientation_mueller.py::test_assemble_mueller_signs_swap_propagate`,
`tests/test_beam_orientation_ms_io.py`, `tests/test_beam_orientation_plots.py`,
commits `616906b`, `0496366` (`flip_y`), `193dddb` (`flip_y` in `get_source_coordinates`), `668a43e` (`flip_y` default reverted), PR #8 (merge note, M1 checklist), ratt-ru/pfb-imaging#417, `docs/wiki/literature.md` (dV23, dVC22, EVLA Memo 219), cgchoza's comments on issue #9 (2026-12-03, 2026-12-07) and landmanbester's (2026-12-08), issues #9, #10, #11,
#12, #13, #14 (`gh issue view 14`: breifast not yet adopted, transpose
currently correct, "do not action until breifast actually switches"), #15,
`~/software/pfb-imaging/docs/wiki/image-and-beam-orientation.md`.
