---
type: reference
title: External sources — the MdV holography papers and EVLA Memo 219
description: What de Villiers (2023), de Villiers & Cotton (2022) and EVLA Memo 219 say that bears on this package — the beam-plane axis signs, the Jones index order and Stokes definitions the BDS reproduces, measured beam properties per band (elongation, squint, TE21/TM11 modes, instrumental polarisation, dipole and indexer errors), the reference conditions of the published beams, and the MeerKAT archive's non-IAU receptor labelling, cross-hand-phase ambiguity and S-band reversed H dipole.
tags: [literature, mdv, holography, polarisation, iau, receptors, stokes, squint, te21, evla-memo-219, conventions]
timestamp: 2026-12-15T09:06:11Z
last_verified_commit: 2e07658
---

# External sources — the MdV holography papers and EVLA Memo 219

Three external documents underpin the MdV beams and the polarisation frame
they live in. This page records what each says that matters here, with
equation numbers, so nobody has to re-read the PDFs to find them. What the
facts *imply* for the open orientation question (issue #9) is in
[beam-orientation.md](beam-orientation.md), "What the literature settles";
this page is the evidence behind it.

| short name | reference | scope |
|---|---|---|
| **dV23** | M. S. de Villiers, *MeerKAT Holography Measurements in the UHF, L, and S bands*, AJ (2023), arXiv:2301.06752 | all three bands; describes the data release <https://doi.org/10.48479/wdb0-h061> that this package converts |
| **dVC22** | M. S. de Villiers & W. D. Cotton, *MeerKAT Primary-beam Measurements in the L Band*, AJ 163, 135 (2022), doi:10.3847/1538-3881/ac460a | L band; the method paper — coordinates, error-beam metrics, cross-pol physics |
| **M219** | R. Perley, E. Greisen & B. Hugo, *Enabling MeerKAT Polarimetric Imaging in AIPS*, EVLA Memo 219 (2022) | calibration of MeerKAT linear-feed data; the archive's receptor labelling |

The MdV orientation diagram (`beam_orientation_diagram.pdf`, same DOI;
linked from `core/mdv_beams_to_bds.py`) is the fourth source and is discussed
in beam-orientation.md.

## Conventions (the facts that bear on code)

### Beam-plane coordinates and their signs — dVC22 §2.2

The scanning antenna's measured azimuth/elevation `(φ_scan, θ_scan)` maps to
the beam plane by

```
l = cos θ_target · sin(φ_target − φ_scan)                                   (1)
m = −cos θ_target · sin θ_scan · cos(φ_target − φ_scan) + sin θ_target · cos θ_scan   (2)
n = sqrt(1 − l² − m²)                                                        (3)
```

"where l, m, and n are the direction cosines of the scanning antenna's feed
orientation with respect to the target". The paper notes these "differ from
the standard orthographic projection in that the role of the reference
coordinate is exchanged with that of the object coordinate".

Reading the signs: `l > 0` when the target sits at **higher azimuth** than
the pointing, and with equal azimuths `m = sin(θ_target − θ_scan) > 0` when
the target sits **above** it. So a beam value at `(+l, +m)` is the response
to a source to the right of and above the pointing, as seen looking out
along boresight. Both are direction cosines, which is why the BDS grid is
"feed-plane coordinates" (`data-model.md`).

dV23 §2 fixes the axes but not their signs: "the y axis is aligned parallel
to the vertical or elevation plane of symmetry, while the x axis is parallel
to the horizontal or cross-elevation plane."

Neither paper states how the published arrays store `l`/`m` (ascending or
not, which array axis is which). That gap is what the orientation diagram
tries to fill, and it is where the ambiguity lives.

### Jones index order — dVC22 §2.4, the orientation diagram

dVC22: "p refers to the horizontal (H) or vertical (V) feed response to a
horizontal or vertical polarized wave front". The diagram's caption spells
the order out: "HV (horizontal dipole response to vertical polarized
wavefront)". So in `E_pq` the **first index is the receptor (dipole)** and
the **second is the incident field component**. This is the order
`mdv_beams_to_bds` assumes when it reshapes `pols = HH, HV, VH, VV` to
`[[HH, HV], [VH, VV]]`: row = receptor, column = field, **receptor 0 = H**.

### Stokes beams — dV23 Eqs 3–7 (= dVC22 Eqs 8–11)

For an unpolarised source:

```
I = ½ (|E_HH|² + |E_HV|² + |E_VH|² + |E_VV|²)
Q = ½ (|E_HH|² + |E_HV|² − |E_VH|² − |E_VV|²)
U = Re(E_HH·conj(E_VH) + E_HV·conj(E_VV))
V = Im(E_HH·conj(E_VH) + E_HV·conj(E_VV))
P = sqrt(Q² + U² + V²) / I        (instrumental polarisation)
```

(The conjugates are overbars in the typeset PDF; `pdftotext` drops them.)
These are the `I`-column entries of this package's Stokes Mueller exactly:
with `J = [[HH, HV], [VH, VV]]`, `J·Jᴴ` has `(0,1)` element
`E_HH·conj(E_VH) + E_HV·conj(E_VV)`, and `COHERENCY_TO_STOKES` (`utils.py`)
takes `Q = (XX − YY)/2`, `U = Re XY`, `V = Im XY` with `X` = receptor 0.

The consequence: **MdV's `Q` is positive for H-polarised power**, and so is
the BDS's. Under the IAU convention (below) `Q` is positive along the
vertical receptor's direction at zero parallactic angle. The BDS Stokes beams
are therefore in a feed frame with `X = H`, MeerKAT's native labelling, not
the IAU one.

## Measured beam properties (dV23 unless marked)

**Bands.** UHF 544–1087 MHz, L 856–1711 MHz, S 1750–3499 MHz. S is split
into five overlapping subbands for the correlator; only **S0** (1750–2624)
and **S4** (2625–3499) are measured, which together cover S. The original
MdV products are `U`, `L`, `S0`, `S4`. The package also provides
[derived S1–S3 mean beams](data-model.md#derived-s1s3-mean-beams) from those
two S-band measurements. The receivers meet specification over
about 85% of each band: UHF 580–1015 MHz, L 900–1670 MHz, S unspecified.
Outside that, filter roll-off and EM effects degrade the data.

**Reference conditions.** Unless stated otherwise the published patterns
are referred to **60° elevation and 15 °C**. They are averaged over
Jan 2020–Jan 2022 for UHF and L, and Feb 2021–Feb 2022 for S. A product
measured under other conditions says so in its file name or provenance;
check before assuming 60°.

**Elongation.** "Except at limited frequencies, all MeerKAT primary beams are
elongated in the vertical direction because the antenna main reflector
design is wider in the horizontal direction". Stokes I ellipticity reaches
about 5% at UHF and L, and about 3% at S. dVC22 puts L at about 4%, with the
H copolar beam elongated *horizontally* only around 1550–1670 MHz. This is
the signal the katbeam probe and cgchoza's ellipticity check use to show
the BDS `Y` axis is the vertical one. It fixes which axis is which, not the
signs.

**Higher-order waveguide modes.** The OMT excites **TE21** (asymmetric;
theoretical cutoff 1387 MHz for the L-band waveguide, dVC22 §3.6) and
**TM11** in the upper part of each band. TE21 causes frequency-dependent
pointing (squint). TM11 makes the beam width expand and contract with
frequency, most dramatically in S above 3 GHz. dVC22: despite the
"meticulous symmetry of the feed horn and dipoles", the cross-polar patterns
lose the symmetry the optics presuppose "above 1284 MHz". The effects are
**receiver-specific** and move with the receiver when it changes antenna.
S band also shows "ghost modes" (sub-cutoff TE21 resonances) that kick the
pointing at isolated frequencies (dV23 Fig. 4 inset, about 2350–2370 MHz).

**Squint.** The best-fit beam centre wanders with frequency by at least 2%
of the HPBW over each band, and by at least 6% at a few S-band frequencies.
The V copolar beam moves least horizontally and the H copolar least
vertically. The offset-Gregorian optics also add a systematic vertical
profile, strongest at low frequency. Pointing is therefore pinned to the
horizontal offset of the V copolar beam and the vertical offset of the H
copolar beam, zeroed at 900, 1420 and 2625 MHz for UHF, L and S. Residual
pointing error is σ ≈ 0.6′ (dVC22: 0.64′, "seldom worse than 4′").

**Orientation errors** (per-antenna values in dV23 Table 4, whose sign
convention is not stated):

- Dipole orientation: σ ≈ 0.8° UHF, 0.7° L, 1° S. Receiver l.4002 (on m006
  since Aug 2019) is about 3° off.
- Feed-indexer errors shear the beam. The m054 L-band Stokes I ellipse
  rotated 25° in June 2021 from a 4.2° indexer error, fixed July 2021.
  dVC22 quotes 19° from 3.2° of slippage. m033 was still uncorrected when
  dV23 was written.
- Stokes I ellipse orientation is within σ = 1.8° of the axes (dVC22).

Dipole orientation and indexer shear act independently, and together they
set an antenna's instrumental polarisation. A mean beam carries neither.

**Instrumental polarisation.** Within the 90% Stokes I contour, under 1% in
the lower half of each band, approaching 2% in the upper third of UHF and L.
Within the half-power contour, up to 3% in the lower half and beyond 10% in
the upper half. The receiver installed matters more than even severe
collimation errors: m057's L-band outlier is the l.4046 OMT.

**How good is a mean beam?** dV23 Table 3 gives median errors over antennas
against each antenna's own 60°/15 °C reference beam:

| comparand | errorbeam L 1000 / 1500 MHz | instr.-pol error L 1000 / 1500 MHz |
|---|---|---|
| array average (what `BeamWizard` uses) | 0.22% / 0.65% | 0.22% / 0.89% |
| array-average shape, per-antenna squint | 0.14% / 0.19% | 0.20% / 0.87% |
| same antenna at 30° elevation | 0.09% / 0.10% | 0.18% / 0.21% |
| same antenna at 0 °C | 0.06% / 0.06% | 0.08% / 0.12% |

Per-antenna squint fixes most of the Stokes I error but almost none of the
polarisation error. So a full-Stokes correction with the mean beam has an
irreducible floor of about 0.9% in the upper L band, before any convention
error. Keep that floor in mind when judging residual Q/U/V in orientation
tests.

**Collimation** (dV23 §4; context only). Gravity moves the feed up to 10 mm
vertically out of focus at low elevation, and the indexer leans at high
elevation depending on which feed is indexed. A 10 °C overnight cooling is
typical. None of this is modelled here.

## EVLA Memo 219 — the data-side frame

**The IAU convention as AIPS assumes it** (§2.1, §3): correlations labelled
`XX, YY, XY, YX` are physically `VV, HH, VH, HV`. **`X` is the vertical
receptor**, at position angle equal to the parallactic angle ψ_p, and `Y`
is horizontal, at ψ_p + 90°. For incoming RCP the H signal lags the V
signal by 90°. Then, in the antenna frame (Eqs 4–7):

```
2R_vv = I + Q cos 2ψ_p + U sin 2ψ_p      2R_vh = −Q sin 2ψ_p + U cos 2ψ_p + iV
2R_hh = I − Q cos 2ψ_p − U sin 2ψ_p      2R_hv = −Q sin 2ψ_p + U cos 2ψ_p − iV
```

**MeerKAT is labelled the other way round** (§4.2): "the MeerKAT visibility
format has the data stored as (HH, VV, VH, HV), which upon conversion to
uvfits has been identified with (XX, YY, XY, YX)". Footnote 13: "This applies
also to Measurement Set converted data." So **a default archive export has
`X = H`**, which is not IAU-compliant. The authors found it on all three
bands from 3C286's parallel hands against parallactic angle, and AIPS's
`FITLD`/`UVLOD` now swap MeerKAT data automatically. Other packages and
pipelines may or may not swap. Find out which frame a given MS is in; do not
assume it.

**What a mislabelled or rewired receptor does** (§3; the algebra is easy to
check from `I = vv + hh`, `Q = vv − hh`, `U = vh + hv`, `iV = vh − hv`):

| operation | I | Q | U | V |
|---|---|---|---|---|
| H and V swapped (MeerKAT default export vs IAU) | I | −Q | U | −V |
| one receptor negated ("wired backwards", 180° cross-hand phase) | I | Q | −U | −V |
| both | I | −Q | −U | V |

M219 Fig. 1 shows this on the Moon at 867 MHz: with both errors, a radial
E-vector pattern turns azimuthal.

**Cross-hand phase** (§4.7). Each antenna's V−H phase is arbitrary. At UHF
it is spread almost uniformly over 0–360°. Parallel-hand calibration
reduces them all to the reference antenna's, which must then be solved from
a polarised source. The solution from `U′` and `V′` alone, `tan φ = −V′/U′`,
cannot tell **φ from φ + π**. Negating both `U′` and `V′` leaves the ratio
unchanged (Eqs 48–49). The memo's text says "φ, or π − φ", but that does
not solve the same equation, since `tan(π − φ) = −tan φ`. Only the known
sign of the calibrator's `U` resolves it (AIPS `VHDIF`'s `DOINVERS`,
"|φ| < 90" against "|φ| > 90"). So a cross-hand phase solved without that
sign leaves exactly the "one receptor negated" row above undetermined: a π
shift negates both cross-hands.

**Band specifics** (§5):

- **S band: the H dipole is reverse-wired** relative to V. The reference
  cross-hand phase sits near 180° "for all S-band antennas, so the origin is
  due to receiver construction".
- L band: V−H phase drifts slowly over hours, differently per antenna, of
  unknown origin. M219 calls it not severe.
- Residual cross-hand delays are about 80 ps at L and 25 ps at S.
- S-band H leakage real parts curve with frequency: electronic coupling, not
  feed rotation.

**D-terms** (§2.2, §4.6): `D = θ − iχ`. The real part is feed misorientation
and the imaginary part is ellipticity. A positive real part of a V leakage is
a counter-clockwise feed rotation. M219's `D_h` is negated relative to TMS.
Measured MeerKAT ellipticities are below 0.01, and misorientations are
typically under 1° (up to 3°) relative to the reference antenna. That
matches dV23's dipole σ.

## Sources

Local copies are not part of the repo. Cite by the references above. Code
this page checks itself against: `src/meerkat_beams/core/mdv_beams_to_bds.py`
(the `[[HH, HV], [VH, VV]]` reshape), `src/meerkat_beams/utils.py`
(`STOKES_TO_COHERENCY`/`COHERENCY_TO_STOKES`, `jones_to_mueller`,
`mueller_to_stokes`, `get_source_coordinates`). The claim that the BDS
Stokes conversion reproduces dV23 Eqs 4–7 was checked numerically on random
Jones matrices on 2026-12-04, together with the two identities quoted in
beam-orientation.md.
