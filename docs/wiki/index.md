---
type: index
title: meerkat-beams LLM wiki
description: Progressive-disclosure listing of the in-repo knowledge bundle.
timestamp: 2026-12-17T13:26:18Z
last_verified_commit: cc3d970
---

# meerkat-beams LLM wiki

In-repo knowledge bundle in the [Open Knowledge Format](https://github.com/GoogleCloudPlatform/knowledge-catalog/blob/main/okf/SPEC.md)
style: plain markdown + YAML frontmatter, readable by humans without tools and
by agents without SDKs. The primary reader is an LLM agent working in this
repo; humans are a secondary audience. Start here, read only the page(s) the
table below points you at, and treat the rest of the codebase as ground truth
when a page and the code disagree.

**Verification contract:** every page's frontmatter carries
`last_verified_commit` — the last commit that changed the code the page covers
(`log.md` covers no code and carries none; `AGENTS.md` has the stamping
procedure). To assess staleness: `git diff <stamp>..HEAD -- <files the page covers>`; a
non-empty diff means re-verify the page before trusting it. Maintenance rule:
if your change invalidates or extends a page, update the page and refresh its
`timestamp`/`last_verified_commit` **in the same session**. Specs and plans
under `docs/superpowers/` are ephemeral point-in-time process artifacts — they
are not retained as sources and MUST NOT be cited from wiki pages or from
agent output; cite code, tests, commits, or issues instead.

## Pages

| Page | Covers | Read when |
|------|--------|-----------|
| [beamwizard.md](beamwizard.md) | The `beam_model` (`mdv`/`katbeam`), `group` (`MM`/`MPM`/`MPMP`) and `average` (`pa`/`azimuth`) selectors, `partition_mueller` and the `pointing_centre=` override, phase centre vs pointing centre (`phase_centre=`, the 0.4.0 rename), the `beam_on_grid` resampler for stored maps and how dense they must be, `interpolate_beam` prefilter/off-cube/spline-order/freq-guard semantics and the `freq_extrapolation` policy, `get_source_coordinates` transforms, the `lm_to_pixel` rotation kernel, optional-image paths, `get_time_freq_beam` canonical `dim_names`, `enrich_bds_xradio`, and the `nthreads`/`pa_tolerance`/`order` speed options of `get_rotation_averaged_beam`. | Before touching `BeamWizard` in `utils.py`, or when interpolation/rendering output looks wrong. |
| [beam-orientation.md](beam-orientation.md) | The settled `(Y, X)` rotation-averaged map order, parallactic-angle rotation averaging, the still-provisional beam-orientation convention with its open M1 validation, what the literature settles about it (dVC22 axis signs, receptor 0 = H in a non-IAU frame, the cross-pol-sign symmetry argument behind cgchoza's issue #9 result, the data-frame checklist for every orientation test), and the `scripts/compare_katbeam.py` probe (corroborates the BDS transpose; does **not** settle the sign flips) plus the one-pixel even-grid mirror trap. | Before touching orientation-sensitive code (`get_rotation_averaged_beam`, pointing-angle transforms), before writing any tooling that mirrors a beam axis, or when a beam map looks transposed/flipped. |
| [literature.md](literature.md) | External sources digested: de Villiers (2023) UHF/L/S holography, de Villiers & Cotton (2022) L band, EVLA Memo 219 — beam-plane axis signs (Eqs 1–2), Jones index order and Stokes definitions (which the BDS reproduces), measured beam properties per band (elongation, squint, TE21/TM11, instrumental polarisation, dipole/indexer errors, mean-beam error floor, 60°/15 °C reference), the archive's `X = H` non-IAU labelling, the cross-hand-phase π ambiguity and the S-band reversed H dipole. | Before reasoning about receptor/Stokes conventions or the data's polarisation frame, when you need a measured beam property or band edge, or before citing the MdV papers. |
| [data-model.md](data-model.md) | The beam formats and their conversions — MdV `.npz` structure, the BDS zarr schema (`jones`/`njones`/`stokes`/`nstokes`/`mueller`/`nmueller`, `fits_header`, scalar attrs), the synthesized katbeam BDS variant, the MeerKAT+ baseline-group datasets (`MM`/`MPM`/`MPMP`, the two MdV generations), the legacy and XRadio HCI inputs and their pointing metadata, the xradio primary-beam schema, and the eidos-compatible FITS output of `bds-to-fits` (layouts, header contract, centre rule, deviations from eidos). | Before touching `core/mdv_beams_to_bds.py`, `core/bds_to_xradio.py`, `core/bds_to_fits.py`, `core/mdv_to_xradio.py`, or when a schema field's meaning is unclear, or before touching baseline-group assembly. |
| [design-decisions.md](design-decisions.md) | Context/Decision/Rationale/Consequences ledger for meerkat-beams' load-bearing choices, plus the interpolation gotchas and the settled/reversed conventions. | Asking "why is it built this way", before "fixing" something that looks wrong, or before re-litigating a past decision (e.g. the release policy or the hip-cargo dependency pin). |
| [log.md](log.md) | Chronological record of wiki updates. | Checking what changed in the wiki and when. |

## Not covered here

- **How to work in this codebase** (harness/edit rules, `cli/*.py` generation
  and round-trip discipline, commit message format, hip-cargo mechanics,
  Python support policy, test markers): `AGENTS.md` at the repo root.
- **Install and usage** (package install, `mbeams` CLI walkthrough): `README.md`
  at the repo root.
