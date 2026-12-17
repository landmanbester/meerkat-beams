---
type: log
title: Wiki changelog
description: Chronological record of wiki updates.
timestamp: 2026-12-17T13:26:18Z
---

# Wiki changelog

## 2026-10-01 — katbeam as a BeamWizard beam model (verified at `ad10c54`)

Issue #22. `BeamWizard` can now build its beams from katbeam's analytic model as
well as the MdV holographic BDS, and `get_rotation_averaged_beam` gained full
azimuthal averaging.

- New `src/meerkat_beams/katbeam_bds.py`: `synthesize_katbeam_bds` samples
  `JimBeam` onto a grid and assembles a lazy, dask-backed `xarray.Dataset`
  carrying the BDS schema, so `BeamWizard` consumes it unchanged. The band to
  model map and `require_model` moved here out of `scripts/compare_katbeam.py`.
- Jones to Stokes conversion extracted from `core/mdv_beams_to_bds.py` into
  `utils.py` (`jones_to_mueller`, `mueller_to_stokes`). Both models share it,
  which makes katbeam's own `JimBeam.I()` a genuine cross-check of our
  conversion rather than a tautology.
- `data-model.md` gains "Synthesized katbeam BDS": three variables not six, the
  structural zeros, the even-`npix` requirement, the per-band geometry defaults,
  the refusal of out-of-table frequencies, and the `pi/4` singularity fix. Also
  corrects the now-stale `mueller_func, mdv_beams_to_bds.py:81-84` reference.
- `beamwizard.md` gains "`beam_model`" and "`average=\"pa\"` or `\"azimuth\"`",
  including that the hard `cval=0.0` off-cube policy still applies to a
  synthesized grid even though `JimBeam` would evaluate beyond it.
- `design-decisions.md` gains **D11**, recording that the synthesized-BDS
  approach was chosen over a beam-source abstraction and that the scipy
  interpolators are deliberately **retained** — so issue #22's "without the need
  to use the scipy interpolators" is explicitly not delivered, with the costs
  listed.
- `CLAUDE.md`: resolves the open "whether katbeam becomes a runtime dep is an
  issue #22 decision" note. It is now in the `[full]` extra from PyPI, with the
  dev/test git pin kept, so **S-band katbeam works only in a dev checkout**.

## 2026-07-28 — katbeam comparison probe (verified at `a62c7e1`)

- New `scripts/compare_katbeam.py` + `tests/test_compare_katbeam.py` (84
  hermetic unit tests): compares the MdV-derived BDS beams against katbeam's
  analytic JimBeam across four products (Stokes I, HH power, VV power,
  cross-pol power), with radially-partitioned residuals and an orientation
  sweep.
- `beam-orientation.md` gains "Independent probe: the katbeam comparison".
  **Split verdict, deliberately stated as such:** the transpose is decisively
  rejected (`swap_xy` x5.7-10.0 worse than `none`, all three products
  agreeing), corroborating the `(Y, X)` labelling in
  `mdv_beams_to_bds.py:26,130`; the **sign flips are not discriminated**
  (`flip_x` on VV scores x1.05), because MeerKAT's ~0.05-1 arcmin squint is
  under one 3.75 arcmin BDS pixel. Nothing here closes the M1 question.
- Caught and fixed a one-pixel mirror artifact in the sweep. An even-sized
  grid centred on a pixel is not symmetric about zero (L-band X runs
  `-4.0..+3.9375`: 64 negatives, one zero, 63 positives), so a naive axis
  reverse is a mirror *plus* a one-pixel translation. It reported spurious
  x17-21 flip penalties; a pure one-pixel roll with no mirror reproduced
  5.14e-2 against the naive flip's 5.21e-2. `registration_roll()` now
  corrects it, with three regression guards. Any future orientation tooling on
  this grid inherits the same trap.
- Agreement where the models overlap: mainlobe Stokes I residual 1.4-3.5e-3 of
  peak, FWHM to 0.1-0.3% on both axes over 900-1650 MHz. Recorded with the
  caveat that this is **not independent** — katbeam's tables were themselves
  fit to MeerKAT holography, so it is a consistency check, not two independent
  models converging.
- Real divergences quantified: cross-pol (katbeam models it as exactly zero;
  ours reaches 3.8e-3 of peak at 1650 MHz, with the expected four-lobe
  clover-leaf nulling on axis), sidelobes, and azimuthal structure.
- `katbeam` added to the `dev` **and** `test` dependency groups, pinned to git
  main: PyPI's only release (0.1) has no S-band model and a narrower L table
  (900-1650 vs 856-1712 MHz). Duplicated into `test` because CI's test job
  syncs `--group test --extra full` without `--group dev`, which would have
  made every katbeam test skip silently. This reintroduces the git-pin pattern
  D8 retired for hip-cargo — a deliberate, dev/test-only choice.

## 2026-07-27 — PEP 440 tbump + git-cliff changelog (verified at `0b4e799`)

- `design-decisions.md`: added **D10**. `tbump` was refusing every bump — a
  `[[file]]` entry searched `_container_image.py` for a versioned tag while the
  file holds `:latest`. Entry deleted (the `before_commit` regex hook already
  owns that tag); version regex moved to PEP 440; `message_template` is now
  `chore(release): ...`.
- New `cliff.toml` + generated `CHANGELOG.md`; `conventional-pre-commit` now
  gates messages at the `commit-msg` stage.
- `publish-container.yml` moved `type=semver` → `type=pep440` so pre-release
  tags still produce container images.
- Two `commit_preprocessors` in `cliff.toml` deviate from hip-cargo's config
  (strip commit bodies, drop GitHub's `(#N)` squash suffix) — see D10.
- No release cut — version is still `0.0.0`, issue #17 stays open.

## 2026-07-27 — bundle created (verified at `967be4d`)

- Initial six-page bundle: `beamwizard.md`, `beam-orientation.md`,
  `data-model.md`, `design-decisions.md`, `index.md`, `log.md`.
- Folded the durable content of, and retired, `docs/superpowers/specs/*` and
  `docs/superpowers/plans/*` (point-in-time process artifacts; recoverable
  from git history — last tracked at commit `c79f590`).
- Context captured in `design-decisions.md` (D8/D9): the original "no PyPI
  release" plan from PR #8's merge note has been reversed — a release is now
  being cut, tracked by issue #17, which names the hip-cargo git dependency
  (D8) as its hard blocker. That blocker landed first: `hip-cargo>=0.3.0` now
  resolves from PyPI (commit `3bb9b3d`) instead of a `git+...@main` pin,
  unblocking issue #17, which itself remains open.

## 2026-10-02 — MeerKAT+ beams and MM/MPM/MPMP baseline groups (issue #30)

- `data-model.md`: new "Baseline-group beam datasets" section — the three
  groups and their dtypes, the `p = MeerKAT` convention and the conjugation
  rule for the reversed ordering, normalise-then-cross, the group attrs, the
  `PROVENANCE_ATTRS` carried by `mdv_beams_to_bds`, the two MdV generations,
  and why groups are L-band only.
- `beamwizard.md`: new "`group` — baseline-group beams" section — the
  constructor-contract table, the in-memory dataset and its ~25 MB footprint,
  and the `MPM` `jones`/`njones` absence.
- `design-decisions.md`: D12 (on-the-fly assembly, not stored), D13 (complex
  `MPM` with p = MeerKAT, and the two easily-confused reversal identities),
  D14 (normalise each Jones first, then cross), D15 (generation follows group;
  L band only, blocked on data not code).
- `index.md`: `data-model.md` and `beamwizard.md` entries extended.
- Code: `jones_to_mueller_cross`, `GROUP_TELESCOPES`, `_build_group_bds`,
  `BeamWizard(group=...)`, `cache` re-keyed on product names with
  `ensure_group_bds`, `scripts/stage_group_cache.py`.
- The MdV-2026 and MKE cache entries carry `PLACEHOLDER` gdrive IDs: the
  tarballs are not public yet, so `ensure_product_bds` refuses to download
  them and points at manual staging. Fill in `MDV2026_GDRIVE_IDS` when they
  are published.
- `partition_mueller` (issue #27) is deliberately **not** in this change; it
  is a thin wrapper to be built on this foundation.
- Post-review fixes (eac4bd0): the channel match is now required to be
  injective (ambiguous matches raise instead of aliasing a plane), a
  frequency slice refreshes `fits_header`, `stage_product --force` drops the
  stale BDS as well as the input, and the group fixtures were made asymmetric
  so the `p = MeerKAT` contract is actually pinned by a test.
- Greptile review fixes: a gapped (unevenly spaced) channel intersection now
  raises instead of emitting a header whose linear FREQ axis misplaces every
  plane after the gap; `stage_product` refuses to stage a product from its own
  cache entry and stages through a `.partial` + `os.replace` so a failed copy
  leaves the previous entry serving; D8 and CLAUDE.md updated for the
  `hip-cargo>=0.4.0` floor (commit `4b07822`, which predates this branch).

## 2026-10-06 — partition_mueller

- `BeamWizard.partition_mueller` documented in `beamwizard.md`: one per-partition
  Stokes Mueller block for `pfb-imaging` and `QuartiCal` (issue #27), with the
  four contract points — `(Y, X)` orientation, `nstokes` for apparent flux, no
  `1/n`, and dtype following the data — plus the prefilter memory table.
- `centre=` on `get_rotation_averaged_beam` documented in the same section: it is
  how a partition's pointing centre reaches the parallactic-angle computation
  without mutating a wizard shared across chunks.
- D16 records that the method assembles rather than fuses the 16 element calls,
  and that the amortisation worth having is the per-wizard prefilter cache.
- D17 records that katbeam is excluded by scope, and corrects the premise in
  issue #27: `katbeam_bds.py` does produce a full 4×4 Stokes beam.
- Post-review fixes: the `partition_mueller` fixtures were not discriminating.
  The single-telescope BDS used `scale=1.0`, which makes `stokes` and `nstokes`
  bit-identical (normalising by an identity on-axis Jones is a no-op), so every
  assertion about `normalised=False` passed for the wrong reason; it now uses
  `scale=0.7`. The two group BDSs differed only in `scale`, which normalisation
  divides out, leaving their `nstokes` 3e-5 apart — so the cross-group
  geometric-mean check accepted either auto group in the cross's place; the MKE
  fixture now has a narrower beam (`sigma=3.5`, the physical case for 15 m
  dishes) and the tolerance is tight enough to reject both substitutions.
  `jones_beam_cube`/`build_mean_beam_zarr` grew a `sigma` argument for this.
  The normalisation row in this page's `partition_mueller` table had the
  relationship inverted ("divided by the Jones inverse" is multiplying by the
  matrix) and is corrected to match `data-model.md` and D14; the orientation row
  no longer implies the shape test covers transposed content.
- Frontmatter correction: `beamwizard.md`, `design-decisions.md` and `index.md`
  were stamped with the commit *preceding* the one that carried their edits, so
  each page failed its own staleness contract — `git diff <stamp>..HEAD` over the
  files it covers was non-empty for a page just verified. All three are now
  stamped at `523df91`, the last commit touching `src/meerkat_beams/utils.py`.
  A stamp cannot name the commit that contains it, so the convention is the last
  commit that changed the covered code, not the commit of the page edit. That
  rule now lives in `CLAUDE.md`'s maintenance rules rather than in each
  implementation plan, which is where the wrong instruction came from.

## 2026-10-13 — issue triage

- `beam-orientation.md`: the #13 cross-ref now records the issue as closed
  (ratt-ru/pfb-imaging#237 merged; `hci` is `(Y, X)`-conformant and validated
  against an asymmetric beam). Only that bullet was touched and the page was
  not re-verified against code, so `last_verified_commit` is unchanged.
- Issue #21 (upstream to suricat-beams) closed as not planned: meerkat-beams is
  the canonical package. No wiki page cited #21.
- `design-decisions.md` D8: no longer says issue #16 is open. It was closed on
  2026-07-27 (as fixed by PR #8) with its Dockerfile `git`-layer item still
  undone, so that leftover now has no tracking issue. Prose fix only;
  `last_verified_commit` is unchanged.

## 2026-10-13 — Dockerfile git layer dropped; design-decisions restamped

- `design-decisions.md` D8: the Dockerfile `git` layer is gone (commit
  `2a15cbb`), which supersedes the "untracked leftover" note above. D9 and D10
  no longer say issue #17 is open or that the version is `0.0.0`. Both PyPI
  releases are recorded, and D9 notes the suricat-beams port is dropped (#21).
  Sources cite the test group at `pyproject.toml:120-130` (was `93-98`).
- Restamped `design-decisions.md` at `2a15cbb`, the last commit touching code it
  covers. The page was re-checked against every covered file that changed since
  `523df91`: the 0.1.0 release commit, the `setup-uv` bumps, and the
  `:latest` cab reset (`2be9618`) that D10's tag cycle predicts.

## 2026-10-14 — PR #35 review: line citations, stamps, CLAUDE.md

- Every `file:line` citation in `beamwizard.md`, `beam-orientation.md`,
  `data-model.md` and `design-decisions.md` re-pointed at the current code.
  Most `utils.py` ones predated the katbeam, baseline-group and
  `partition_mueller` work and pointed at unrelated code. Pages stamped at
  `523df91` passed the staleness check anyway, because the drift happened
  before that stamp — a clean check does not prove the line numbers are right.
- `design-decisions.md`: D5's `pyproject.toml`/`ci.yml` citations match the
  Sources list; D9 no longer speaks of pfb-imaging#237 in the present tense;
  issues #16 and #17 are marked closed in Sources.
- `beam-orientation.md` fully re-verified and restamped `a62c7e1` -> `3800462`
  (the version bump in `pyproject.toml` is the last covered change). Updates:
  the rotation-averaging section mentions `average="azimuth"` and `centre=`;
  the M1 status says PR #8 merged with it unresolved and points at #9–#12;
  the #14 bullet says breifast should adopt meerkat-beams; the katbeam
  band->model map is cited in `katbeam_bds.py`, where it moved.
- `data-model.md` restamped `eac4bd0` -> `2a15cbb` (it cites the Dockerfile's
  `.[full]` install); its content already reflected `6fa7ded`. The attrs list
  now points at the provenance-attrs section.
- `beamwizard.md` keeps `523df91`: nothing it covers changed since.
- Frontmatter timestamps on the 2026-10-13 entries above were earlier than the
  events they record; all touched pages now carry the real edit time.
- `CLAUDE.md` (not a wiki page): dropped the stale "Current branch" section
  (`dev001`, PR #8 merged 2026-07-27), replaced the two references to the
  deleted `docs/progress.md` with design-decisions D7, and corrected Ruff's
  `target-version` to `py311`.

## 2026-10-15 — dask-ms dropped from `[full]` (issue #28, verified at `b999f68`)

- `design-decisions.md` D5: the `[full]` stack lists `dask` and
  `hip-cargo[s3]` instead of `dask-ms`. The package never imported dask-ms;
  `hip-cargo[s3]` keeps the s3fs that `dask-ms[s3]` used to supply for
  `s3://` CLI paths.
- `beam-orientation.md`: `scripts/beam_orientation/ms_io.py` now reads the MS
  with arcae (TaQL row selection, `uint8` boolean columns cast to `bool`);
  line citations re-pointed.
- `beam-orientation.md` re-verified at `a770184`: `read_ms` selects rows by
  NumPy mask, not TaQL (`from_taql` aborts the interpreter on a bad path),
  and indexes FIELD by row number; line citations re-pointed.

## 2026-10-15 — zarr unpinned, output stays zarr v2 (verified at `b1b7df5` / `7dbee90`)

- `design-decisions.md`: new D18. `zarr` has no upper bound, so downstream
  applications pick zarr-python 2 or 3, and every store we write is zarr
  format 2 under both. Raw writes go through `zarr_open_group` /
  `zarr_create_array`; tests read `.zarray`, not `Array.compressor`; a `zarr2`
  CI job covers zarr<3. Records that Blosc output is not byte-reproducible, so
  compare stores by decoded values. D5's stack list and line citations were
  re-pointed. Stamped at `7dbee90` (the CI commit).
- `data-model.md`: new "On-disk zarr format" subsection. The input branch
  now uses `is_zarr_group`, which accepts v2 or v3, and `compress=True` uses
  the shared `ZARR_COMPRESSOR`/`ZARR_FILTERS`. Citations re-pointed.
- `beamwizard.md`: `get_time_freq_beam` writes through the helpers, which keep
  zarr 2's meaning for `compressor=None` (uncompressed) versus an omitted
  compressor (default). `enrich_bds_xradio`'s polarization rewrite stays v2.
  Citations re-pointed.
- `beam-orientation.md` re-stamped at `b1b7df5`: no content change, but
  the helpers inserted near the top of `utils.py` shifted every later line, so
  its `utils.py`, `mdv_beams_to_bds.py` and `scripts/test_beam_orientation.py`
  citations were re-pointed. The same shift is applied on the three pages above.
- `CLAUDE.md` / `README.md` (not wiki pages): `zarr<3` replaced; the
  "Zarr compression" section gained the unpinned/v2 rule.

## 2026-10-15 — zarr unpin review fixes (verified at `aa82f0a`)

- `design-decisions.md` D18: the xarray floor is now `>=2025.6`, because a
  bisect showed xarray 2024.10–2025.4 cannot write under zarr 3.
  `zarr_open_group` forces v2 only when creating a store, and
  `require_readable_zarr` gives v3-under-zarr-2 inputs a clear error.
- `data-model.md`: the "On-disk zarr format" section notes the
  `require_readable_zarr` error, and the stale Sources sub-ranges
  (`:28-43`/`:105-114`) are fixed.
- All four code-covering pages were re-stamped at `aa82f0a` and their
  `utils.py`/`mdv_beams_to_bds.py`/`pyproject.toml` citations re-pointed for
  the lines the fix shifted.
- `CLAUDE.md` (not a wiki page): the "Zarr compression" rule mentions
  `require_readable_zarr` and the load-bearing `xarray>=2025.6` floor.

## 2026-10-17 — faster rotation averaging (verified at `b434976`)

Issue #39. `get_rotation_averaged_beam` gained `nthreads`, `pa_tolerance` and
`order`, forwarded by `partition_mueller`, and `_get_prefilter` caches the raw
cube for orders 0 and 1.

- `beamwizard.md`: new "Speed: `nthreads`, `pa_tolerance`, `order`" subsection
  with the measured timings and errors; "Spline order" records the order 0/1
  path. Re-stamped at `b434976`.
- `utils.py` citations in `beamwizard.md`, `beam-orientation.md`,
  `design-decisions.md` and `data-model.md` were re-pointed for the lines the
  change shifted, mapped from a line diff and spot-checked against their
  targets. Only `beamwizard.md` was re-verified and re-stamped; the other three
  keep their stamps.

## 2026-10-18 — rotation-averaging options hardened (verified at `6b8a46d`)

Review of PR #40. `pa_tolerance` is capped at 180° (a wider bin can straddle
the 0/2π wrap) and refused when the binning overflows; `order` is checked
before anything is cached; `chunk_size` bounds the pixels in flight across
all threads; a merged group's weighted sum is computed in float64.

- `beamwizard.md`: the Speed subsection records all four, the precise
  binning semantics and the new tests. The bare `:1462` citation that the
  previous remap missed now points at the coordinate write.
- `utils.py` citations in every page re-derived from `main`'s through a line
  diff to `6b8a46d`, which also fixes the compound ranges in
  `design-decisions.md` that the 2026-10-17 remap left stale.
- `beamwizard.md`, `beam-orientation.md`, `design-decisions.md` and
  `data-model.md` are all re-stamped at `6b8a46d`. The 2026-10-17 entry kept
  the last three's stamps although their citations changed, which the
  maintenance rule does not allow.

## 2026-10-18 — #40 pre-merge review (verified at `9f91975`)

- `tests/test_beam_wizard.py`: the `unit` marker sat on the
  `_count_evaluations` helper instead of
  `test_pa_tolerance_merges_to_the_mean_angle`, so `pytest -m unit` skipped
  that test. It is moved onto the test (`9f91975`).
- `index.md`: the `beamwizard.md` row now lists the speed options, matching
  that page's description.
- `beamwizard.md`, `beam-orientation.md`, `design-decisions.md`,
  `data-model.md` and `index.md` are re-stamped at `9f91975`.

## 2026-10-21 — #41 frequency extrapolation policy (verified at `c11614a`)

- `design-decisions.md`: new D19 (opt-in λ/D frequency extrapolation within
  one BDS channel), with the product range table, the scale-vs-clamp and
  flat/chord/λ/D measurements, and the ripple note. The intro's "D1–D9" now
  reads "D1–D19".
- `beamwizard.md`: "Frequency guard" becomes "Frequency guard and the
  extrapolation policy" (`check_freqs`, `freq_range`, `"raise"`/`"scale"`,
  warn-once, bit-identical in-range results).
- `index.md`: the `beamwizard.md` row mentions the `freq_extrapolation` policy.
- `utils.py` grew by ~70 lines above most cited code, so every
  `utils.py:NNN` citation in `beamwizard.md`, `design-decisions.md` and
  `beam-orientation.md` was remapped line by line from the diff against
  `608c054`. Those three pages and `index.md` are re-stamped at `c11614a`.
  `data-model.md` cites nothing that moved and keeps its stamp.

## 2026-10-21 — #41 pre-PR review (verified at `b2795d1`)

- `check_freqs` now rejects non-finite frequencies (`b2795d1`).
  `beamwizard.md` and D19 say so.
- D19 table B gains the max values its caption promised. The text now notes
  that the chord is flattered on the 2026 grids (its endpoints are scored
  planes) and cites the legacy rows as the unbiased comparison. The chord
  comparison is now asserted by `test_chunk_slope_error_bound`.
- The 3-line insertion in `check_freqs` shifted later code, so the
  `utils.py:NNN` citations in `beamwizard.md`, `design-decisions.md` and
  `beam-orientation.md` were remapped from the diff again. Those three pages
  and `index.md` are re-stamped at `b2795d1`.

## 2026-10-24 — #41 cross-repo contract review (verified at `b2795d1`)

- D19 Consequences no longer attributes the linear term to pfb-model-spec#39's
  `dmueller`, which was dropped. It now points at pfb-imaging's
  `degrid --spectral linear` (ratt-ru/pfb-imaging#385), which applies the chord
  to beam × model together. No code changed; the stamp stays at `b2795d1`.

## 2026-10-25 — offline IERS guard and manual-test survey (verified at `590327f`)

- `tests/conftest.py` sets astropy's `iers.conf.auto_download = False` under
  `MBEAMS_OFFLINE=1`. With the IERS servers returning errors, every
  parallactic-angle test retried the download (30–75 s each) and CI took
  2 h 48 min instead of about a minute. Online runs keep live tables.
- Every data-gated test was run against real data. The legacy U/L conversion
  regression passes but needs ~27 GB RAM; the image tests need a zarr image
  with a `TIME` coordinate. `data-model.md`'s regression section no longer
  says the inputs live in `tests/data/`. It and `beam-orientation.md`
  (whose `conftest.py:18-36` citation is unchanged) are re-stamped at
  `590327f`. The README's Development section now lists the manual tests.

## 2026-10-25 — lossless compression, native CLI paths, npz deprecation (verified at `5cf1be5`)

- `ZARR_FILTERS` (`Delta(float32)`) is gone (`6c07702`). It was lossy on
  floats and, in a partly-filled edge chunk, carried the NaN fill value into
  the rest of the chunk; the cache-built MdV-2026 BDSs had NaN in every Q/V
  Stokes term for 31 of 63 channels. `data-model.md` and D18 say so, and that
  old caches should be rebuilt.
- Core functions and `attach_image` coerce paths to `str`, so every command
  works natively from the CLI (`5cf1be5`, #38). `download-mdv-beams` and
  `mdv-to-xradio` warn that they are deprecated: the raw `.npz` is ~35 GB per
  band and nothing else uses it.
- `utils.py` and `core/mdv_beams_to_bds.py` shifted, so `utils.py:NNN` and
  `mdv_beams_to_bds.py:NNN` citations were remapped from the diff. All five
  stamped pages are re-stamped at `5cf1be5`.

## 2026-10-25 — xarray 2026.9 drops zarr-python 2 (verified at `7942c7b`)

Issue #44. xarray 2026.4 made zarr-python 2 unsupported and 2026.9 removed the
code, so `open_zarr`/`to_zarr` fail under zarr 2.
- `design-decisions.md` D18: why xarray stays uncapped,
  `require_zarr_xarray_compat` and where it runs, `zarr_compressor_encoding`
  (xarray 2026.9 also rejects the `compressor` encoding key), the new `latest`
  CI job and the re-scoped `zarr2` job, and that zarr 2 support now has an
  expiry date. CI line citations remapped.
- `data-model.md`: zarr 2 needs `xarray<2026.9`.
- `utils.py` and `core/mdv_beams_to_bds.py` shifted; `utils.py:NNN` and
  `mdv_beams_to_bds.py:NNN` citations remapped from the diff. Fixed a
  `beamwizard.md` citation (`:1549`) that was already stale and pointed at an
  unrelated line; it is the coord `fill_value=None` write at `:1656`. All five
  stamped pages re-stamped at `7942c7b`.

## 2026-10-25 — #44 review fixes (verified at `9d470a4`)

Adversarial review of PR #45.
- `design-decisions.md` D18: the guard is now `IncompatibleZarrStackError`
  (an `ImportError`, so `--backend auto` falls back to the container with no
  change to the generated CLIs), catches pre-releases, runs before the
  `BeamWizard` cache downloads, and no longer runs in raw zarr calls
  (`zarr_open_group`), which work under zarr-python 2 on any xarray. The CI
  jobs use `--upgrade-package` + `uv pip check`. New consequence: new xarray
  zarr paths must be guarded and added to the entry-point test.
- `data-model.md`: error type updated. Restored the
  `tests/test_mdv_beams_to_bds.py:184` citation: the previous remap shifted it
  by mistake (the pattern matched `test_mdv_beams_to_bds.py`).
- `design-decisions.md` D1 Source and the Sources list: the `interpolate_beam`
  citations were stale already on `main` and were carried forward under the
  previous stamp; they now cite `interpolate_beam` (`:803-850`) and its
  `map_coordinates` call (`:843-850`).
- `utils.py` shifted again; citations remapped from the diff hunks, matching
  `utils.py` exactly; `ci.yml` citations moved with the longer install steps.
  All five stamped pages re-stamped at `9d470a4`.

## 2026-10-26 — eidos-compatible FITS output (bds-to-fits) (verified at `551f623`)

- New command `mbeams bds-to-fits` (`core/bds_to_fits.py`,
  `cabs/bds_to_fits.yml`, generated `cli/bds_to_fits.py`) writes FITS beam cubes
  in the layout `../eidos` writes: the `<prefix>_re/_im` hypercube (full Jones
  by default, or one Stokes/Mueller element) and, with `--output-eight`, the
  eight `<prefix>_{ij}_{re,im}.fits` files. `--pixels`/`--diameter` resample the
  grid through the existing spline path, and on the native grid with exact BDS
  channels the stored planes are copied instead. `--freqs` (Hz) / `--num-freq`
  select channels; `--freq-extrapolation` carries the D19 policy through.
- `data-model.md` gained the **FITS output (eidos-compatible)** section: both
  layouts, the header contract table, the `centre0`/`CRPIX` invariant, the `df`
  rule (mean spacing plus a warning for a gapped `--freqs`), the sampling path,
  and the five deliberate deviations from eidos (swapped `CTYPE1/2`, blank
  polarization `CTYPE`s, `ctime` `DATE`, `BITPIX`, the complex `mueller` `_im`).
  `design-decisions.md` gained **D20** (why parity is geometry-only, and why
  eidos stays out of the test group); `index.md` routes to the new section.
- `_resolve_elements` moved to `utils.resolve_elements` for its second caller
  (`bds-to-fits`), so `utils.py` grew 60 lines above `class BeamWizard`: every
  `utils.py:NNN` citation in `beamwizard.md`, `beam-orientation.md` and
  `design-decisions.md` was renumbered by +60 (the two citations below the
  insertion, `utils.py:57-123` and `utils.py:70-123`, are unchanged) and all
  five stamped pages were re-verified against the new line numbers and
  re-stamped at `551f623`. The stale four-`beam_type` list in the
  `bds_to_xradio` docstring now matches `resolve_elements`.
- `README.md` (CLI examples, manual-test row) and `CLAUDE.md` (command row,
  test bullet) were updated inside the feature commit `551f623`.
- Parity was checked against eidos 1.1.2 at 64 px / 2 deg / 1300 MHz in both
  layouts: every geometry keyword identical except the corrections above, and
  identical pixel-to-world coordinates.

## 2026-10-26 — bds-to-fits review fixes (verified at `708fd52`)

- `_exact_channel_indices` now uses strict BDS bounds: `freq_to_index` is a
  plain `interp1d` and raised for any out-of-range value, so a frequency a few
  hundred Hz outside the band under `freq_extrapolation="scale"` on the native
  grid crashed instead of taking the lambda/D path. Pinned by
  `test_near_edge_freq_within_match_tolerance_scales`.
- The off-FOV mask is evaluated for each distinct `nu/nu_e` scale, not only on
  the nominal grid, and the warning counts across the requested planes and
  names the scaled extent. A scaled out-of-band plane on the native grid can
  therefore no longer be zero-filled silently. Pinned by
  `test_native_scaled_frequency_reports_off_model_pixels`; `data-model.md`'s
  sampling paragraph was corrected (the old "never on the native grid" claim
  only held for in-band planes).
- `TELESCOP` now follows the BDS `telescope` attr (falling back to `MeerKAT`),
  and an explicit empty `elements` list behaves like the omitted default
  instead of silently writing no files with `--output-eight`. Pinned by
  `test_telescope_card_follows_the_bds_attr` and
  `test_empty_elements_is_treated_as_the_default`.
- Added a point-beam X/Y-orientation test (`test_fits_plane_orientation_is_y_x`;
  the Gaussian fixture is symmetric and could not catch a transpose or flip).
- Docstring/doc cleanup: the module docstring no longer claims a full 4x4
  Mueller hypercube or says the Mueller `_im` "matches eidos"; the eidos
  polarization-CTYPE note now covers `Mx`/`My` for four channels; D20 enumerates
  the four header corrections plus the TELESCOP provenance rule and points at
  the two separate deviations (complex-Mueller `_im`, gapped-`--freqs`
  mean-`CDELT`); `README.md`/`CLAUDE.md` counts were corrected.
- Stale line citations fixed: `beamwizard.md` `:1549` → `:1682` (the coordinate
  dataset's `fill_value=None`), and `design-decisions.md`'s
  `utils.py:709-746,720-727` / `709-746,693-727` → `709-746,816-863` (the
  second range was pointing into `get_source_coordinates`, not
  `interpolate_beam`).
- The code fix landed in `708fd52`, so `data-model.md` and
  `design-decisions.md` are stamped at it. `beamwizard.md` keeps `551f623`:
  the fix did not change `utils.py`, the code that page covers.

## 2026-10-25 — merge main (#45) into bds-to-fits (verified at `b78c372`)

- Both branches shifted `utils.py` (#45 by +47 lines, `resolve_elements` by
  +60), so every `utils.py:NNN` citation in `beamwizard.md`,
  `beam-orientation.md`, `design-decisions.md` and `data-model.md` was
  remapped onto the merged file from the version its line came from, and each
  definition anchor was checked against the merged `utils.py`.
- Where both branches had fixed the same stale D1 `Source:` citation, main's
  is kept (`_get_prefilter` plus the `map_coordinates` call).
- No code change: `bds-to-fits` reads only through `BeamWizard(bds_path)`,
  already guarded by `require_zarr_xarray_compat` (the `bds_name` entry point
  in `test_every_xarray_zarr_entry_point_is_guarded`), and writes FITS, not
  zarr. All five stamped pages re-stamped at the merge commit `b78c372`.

## 2026-10-25 — container build only for fork PRs (verified at `147ea36`)

- `publish-container.yml` no longer pushes for fork PRs, whose `GITHUB_TOKEN`
  is read-only; recorded as a D10 consequence in `design-decisions.md`,
  re-stamped at `147ea36`.

## 2026-11-05 — bds-to-fits PR #46 review fixes (verified at `eed826f`)

Five inline review comments on `landmanbester/meerkat-beams#46`, plus two
non-inline notes. The writer/test fixes landed in `6a3ddc8` and the cab
output contract in `eed826f`; the documentation fixes are in the commit
carrying this entry.

- **Mueller correlation codes** (`6a3ddc8`): the hypercube `STOKES` axis for
  `mueller`/`nmueller` now carries the FITS correlation product codes
  (`XX=-5, YY=-6, XY=-7, YX=-8`) instead of IAU Stokes `1–4` — the BDS reuses
  IQUV labels only positionally for the coherency pairs, so `nmueller`'s `II`
  is `|Jxx|^2`, not Stokes I→I. `stokes`/`nstokes` keep `1–4`. New
  `_CORRELATION_CODE` map; header table and the polarization-`CTYPE`
  deviation item in `data-model.md` updated, D20's decision text too.
- **Off-FOV count** (`6a3ddc8`): the warning counted against a half-pixel
  footprint `[-0.5, n-0.5]` while scipy zeroes outside `[0, n-1]`, so the
  edge row/column (pixels `−0.4 … 0`) was zeroed but unreported — 39 of 400
  pixels silently zero at `pixels=20, diameter=2.04`. Bounds now `< 0` /
  `> n-1`, and the in-band branch hands scipy verbatim coordinates.
- **`file://` parent creation** (`6a3ddc8`): `_write_fits` mkdirs the parent
  for URI prefixes too (`UPath.open` does not; only the plain-path branch
  did), so `file://…/new/deeper/beam` no longer raises `FileNotFoundError`.
- **Duplicate `--freqs`** (`6a3ddc8`): a repeat makes `CDELT5 = 0` and
  `astropy.wcs.WCS` refuses the header as singular; rejected up front with a
  `ValueError` naming the offending values, before anything is written.
- **eidos citation** (docs): `ratt-ru/eidos#1` was wrong — that is an
  unrelated 2018 packaging PR. The `_crpix` rule lives in the
  **`tmolteno/eidos` fork** (`../eidos`, still reporting 1.1.2) via
  `tmolteno/eidos#2` for issue `#1`; released ratt-ru eidos 1.1.2 has no
  `_crpix` at all, so our `CRPIX` sits 0–1.5 px from released eidos
  **on purpose** (header and data agree). Fixed in the module docstring,
  `data-model.md` (centre rule, deviations, sources) and D20.
- **Orientation caveat** (docs): new "Orientation versus eidos — unverified"
  section in `data-model.md` — the `-o8` `px`/`py` labels match eidos's
  `-o8` CTYPEs (so `FITSLAxis=±px` parsets read them), but the BDS X-axis
  direction vs eidos's last numpy axis is unchecked and the BDS convention
  is still provisional (M1 open); `LMVoltageBeam` reads only the eight-file
  layout. Mirrored as a D20 consequence.
- **Cab output contract** (`eed826f`): `prefix` changed from `dtype: File`
  to `str`, plus two *implicit* File outputs (`{prefix}_re.fits`,
  `{prefix}_im.fits`) — a prefix is not a file, so `skip_if_outputs` could
  never succeed and downstream steps had nothing to reference. Explicit
  `List[File]` outputs were not viable: the file set is dynamic
  (`-o8`/`stokes` modes) and non-implicit outputs become core-function
  parameters. Implicit outputs stay out of the signature (core call
  unchanged) and now carry the container-dispatch rw mount that `prefix`
  used to provide — verified empirically against the old `File` behaviour
  (same ancestor mount; `s3://` protocol collection intact). New
  `tests/test_cab_outputs.py` pins the contract and the mount.

`data-model.md` and `design-decisions.md` re-stamped at `eed826f` (the last
commit changing the code they cover), `index.md` at `6a3ddc8` (its table
routes to `core/bds_to_fits.py`; the table itself needed no edit — its
descriptions are still accurate).
`beamwizard.md` and `beam-orientation.md` keep `b78c372`: neither
`utils.py` nor the katbeam probe changed.

## 2026-11-16 — containers published on merge, not per PR (verified at `30c6cc1`)

- `publish-container.yml` dropped its `pull_request` trigger: images are
  published on a merge to `main`, on a version tag, and on a manual
  `workflow_dispatch` run (branch-named tag when run on a feature branch).
  The D10 consequence about fork PRs is rewritten to say so in
  `design-decisions.md`, re-stamped at `30c6cc1`.
- CLAUDE.md gained the matching convention: agents leave the container image
  tag at `:latest`; publishing and retagging a feature-branch image is a
  manual maintainer step.

## 2026-11-16 — deprecated commands removed, dead-code sweep, agent files trimmed (verified at `59485c2`)

- `download-mdv-beams` and `mdv-to-xradio` are gone (`725edae`): cab, CLI,
  core function and tests for each, plus the `wget` dependency. Both had
  warned since 0.3.0. `data-model.md` no longer describes the `.npz` →
  xradio shortcut; D5 and D18 lost their references. The `.npz` input branch
  of `mdv-beams-to-bds` is still there.
- Dead-code sweep (`c607ad3`): `PowerBeam`, `BeamWizard`'s unused class
  annotations, `scripts/bkp.py`, `scripts/pks1934_flux_scale.py`, the
  always-skipping `test_bds_to_xradio_end_to_end_synthetic`, two
  `test_mdv_beams_to_bds.py` unit tests duplicated by `test_zarr_format.py`,
  and the unused `xarray-fits` dependency. The element-grammar tests now call
  `resolve_elements` directly, and the Jones/Mueller algebra tests live in
  `test_jones_mueller.py`. Every `utils.py:<line>` citation in
  `beamwizard.md`, `beam-orientation.md`, `data-model.md` and
  `design-decisions.md` was remapped to the new line numbers.
- Agent files (`59485c2`): CLAUDE.md points at the wiki instead of restating
  the `BeamWizard` contract and the test catalogue; domain terms moved to a
  root `GLOSSARY.md`; two scripts no longer cite `docs/superpowers/`.
  `index.md` now defines `last_verified_commit` the way CLAUDE.md does.
- All five stamped pages re-stamped at `59485c2`.

## 2026-11-16 — rotation kernel given one owner (verified at `ea2e231`)

- `beamwizard.md`: new section on `lm_to_pixel` (public) and the private
  `_parallactic_angles`, `_resolve_times`, `_coarsen_grid` and
  `_upsample_planes` (`117b664`). The renders' sky-to-beam transform and the
  degrees-to-pixel scaling were written out in four places and are now in
  one; outputs are bit-identical. `get_time_freq_beam` lost its `dim_names`
  dict indirection (D3 already made the order constant).
- An adversarial review found the first `lm_to_pixel` tests held for any
  orthogonal map; `ea2e231` replaces them with literal values of the
  transform and a check of the angle against the closed-form parallactic
  angle. The page now says that the `angle` path flips `l` (so `angle=0` is
  not `angle=None`), that `get_source_coordinates` keeps its own beam-frame
  mapping, and that one error message changed ("explicit times must be
  supplied, since …").
- `utils.py` line citations remapped in every page; all five stamped pages
  re-stamped at `ea2e231`.

## 2026-11-17 — upsample order pinned (verified at `df3d627`)

- `test_pixel_stepping_upsample_is_bilinear` pins `order=1` in
  `_upsample_planes`, the gap the rotation-kernel review left open;
  `beamwizard.md` says so. All five stamped pages re-stamped at `df3d627`.

## 2026-11-17 — xarray floor raised to 2025.8 (verified at `cd2af42`)

- #47: xarray 2025.6–2025.7 cannot encode pandas 3's default string dtype.
  The `[full]` floor is now `xarray>=2025.8` (3.10 keeps `>=2025.6`), and a
  `floors` CI job tests at it. D18 in `design-decisions.md` records both
  constraints behind the floor. All five stamped pages re-stamped at `cd2af42`
  (the other four cite `pyproject.toml` or the CI jobs but needed no edit).

## 2026-11-17 — arm64 test job and multi-arch container (verified at `246d9cc`)

- #43: `ci.yml` gained one arm64 test job (`ubuntu-24.04-arm`, Python 3.12)
  and `publish-container.yml` builds `linux/amd64` + `linux/arm64` under one
  tag via QEMU. Recorded as a D10 consequence in `design-decisions.md`,
  re-stamped at `246d9cc`.

## 2026-11-17 — stamps after merging the floor and arm changes (verified at `3d1949b`)

- The xarray-floor and arm64 changes landed on separate branches, each
  stamped at its own commit. `3d1949b` is the merge that contains both; all five
  stamped pages re-stamped there. No page content changed.

## 2026-11-16 — phase centre vs pointing centre, 0.4.0 rename (verified at `6a350b7`)

Issue #57, first PR (exact path; the stored-map resampler follows separately).

- `beamwizard.md`: new "Phase centre and pointing centre" section (the rename
  table, defaults, the image-attached `pointing_centre=` consequence, the geometry
  functions, why mapped coordinates beat reprojection for degridding, the tests);
  the old `centre=` section renamed to `pointing_centre=`; optional-image,
  `get_source_coordinates`, `_parallactic_angles` and `enrich_bds_xradio` text
  updated; Sources extended.
- `design-decisions.md`: D21 added (intro now D1–D21); D10 notes that breaking
  commits are marked from the subject's `!` in `cliff.toml`.
- `data-model.md`: BDS `dx`/`dy` are feed-plane direction cosines in degrees
  (ska-sa/katbeam#5); xradio `direction` reference is the image phase centre;
  `--pointing-centre`.
- `beam-orientation.md`: `pointing_centre=`/`phase_centre=` in the rotation
  averaging summary; "field centre" → "pointing centre".
- `index.md`: beamwizard row mentions the phase/pointing split.
- All `utils.py:N` line references in these pages remapped through the diff of
  `utils.py` (geometry inserted near line 208 shifted everything below it).
- `GLOSSARY.md`: new Geometry section (pointing centre, phase centre,
  feed-plane coordinates).

## 2026-11-16 — pointing-centre parser and per-chunk mapping (verified at `594a9dd`)

- `--pointing-centre` refuses unitless sexagesimal in both colon and space form
  (`data-model.md` updated); `get_rotation_averaged_beam` maps phase-centre l/m
  per chunk. `utils.py` line references re-mapped; all five stamped pages
  re-stamped. Bit-identity with 0.3 for coincident centres was measured: eight
  render outputs (image grid default/stepped/complex/azimuth, bare wizard with an
  explicit pointing, `partition_mueller`, xradio data and attrs) hash-equal to
  `afa59cf`.

## 2026-11-16 — beam_on_grid, the numba resampler for stored maps (verified at `f9d3120`)

Issue #57, second PR.

- `beamwizard.md`: new "beam_on_grid" section (interface, edge and coverage rules,
  lazy numba import, the measured error-vs-stored-step table at L band, tests);
  Sources extended. The D21 pointer now names `beam_on_grid`.
- `design-decisions.md`: D22 (numba vs numpy benchmark table, module-level,
  lazy import, bilinear only); intro now D1–D22.
- `index.md`: beamwizard row mentions `beam_on_grid`.
- `utils.py` line references in all four content pages re-mapped through the
  `594a9dd..f9d3120` diff (`beam_on_grid` inserted at line 282); `data-model.md`
  and `beam-orientation.md` re-stamped for that reason alone, content unchanged.
- `CLAUDE.md` architecture tree gains `_resample.py`; README lists `phase_centre=`
  and `beam_on_grid`.

## 2026-11-16 — beam_on_grid concurrency fix, accuracy rule (verified at `689f453`)

- `beamwizard.md` "beam_on_grid": serial `nogil` kernel for `nthreads=1`,
  parallel kernel under `PARALLEL_LOCK` otherwise (numba's `workqueue` layer,
  used in our slim container, aborts on concurrent parallel launches); hand-hoisted
  invariants; new timings; the error rule measured at 1700 MHz too and stated as
  `(h/(λ/D))²`, matching pfb-imaging's `beam_grid` sizing (the earlier "1024²
  over ±4°" and "1.8× at 1712 MHz" lines were inferred and are replaced).
- `design-decisions.md` D22: the two-kernel decision and its concurrency
  consequence; the error rule.
- `utils.py` line references re-mapped through `f9d3120..689f453`; all five
  stamped pages re-stamped (`data-model.md`, `beam-orientation.md`, `index.md`
  for the shift only).

## 2026-11-16 — Greptile review of #58 (verified at `43ca7a5`)

- `beamwizard.md` (`enrich_bds_xradio`): the direction reference is the
  argument, else the phase centre `get_time_freq_beam` recorded, else the
  wizard's; the record is consumed.
- `data-model.md`: `--pointing-centre` refuses mixed-unit forms too.
- `utils.py` line references re-mapped through `594a9dd..43ca7a5`; all five
  stamped pages re-stamped.

## 2026-11-16 — merge of the #58 Greptile fixes into the beam_on_grid branch (verified at `b0d64db`)

- No content change. `utils.py` line references re-mapped through the merge;
  all five stamped pages re-stamped at the merge commit.

## 2026-11-16 — Greptile review of #60 (verified at `0935424`)

- `beamwizard.md` "beam_on_grid": the edge rule now has a 1e-6 pixel rounding
  tolerance (a strict bound zeroed the last row and column when resampling onto
  the beam grid itself); `out=beam` is allowed and copied first; uniform-axis
  check uses the end-point step and the axis's own precision (float32 axes were
  rejected); the three regression tests named.
- `utils.py` line references re-mapped through `84a0110..0935424`; all five
  stamped pages re-stamped.

## 2026-11-18 — interim `flip_y` default (verified at `0496366`)

- `beam-orientation.md`: new "Interim default: `flip_y`" paragraph (what is
  flipped, the ESO137-006 evidence, what is not flipped, how to turn it off);
  the convention stays provisional and #9-#12 open.
- `beamwizard.md`: `lm_to_pixel` code block, its line range and the pinning
  tests updated for `flip_y`; `_parallactic_angles`/`_resolve_times` line
  references re-mapped.

## 2026-11-19 — hip-cargo 0.5.0 conformance, #61 (verified at `7490eb2`)

- `design-decisions.md`: D5 (test matrix bracketed to 3.11/3.13); D7 (0.5.0
  wrapper — `**params`, fallback only on an `ImportError` while importing
  core, re-raise for `meerkat_beams` errors; template `test_roundtrip.py`);
  D8 (transitional hip-cargo git pin with the must-fix-before-release floor,
  lock-based image with `git` back because of the hip-cargo and katbeam
  `git+` export lines); D10 (native per-arch container build + manifest
  merge, PR-only CI, `[skip checks]` gate gone, `publish.yml` tests the
  release commit); D18 (module-scope `require_zarr_xarray_compat()` is what
  triggers the container fallback now). `utils.py` line references re-mapped
  through the `flip_y` insertions (`0935424..0496366`), which had shifted
  every reference past line 763. Stamped `7490eb2`.
- `data-model.md`: the container image now gets git-main katbeam (S-band)
  from the lock. Stamped `f322dac`.

## 2026-11-19 — hip-cargo pin moved past #136 (verified at `18c32fa`)

- `design-decisions.md` D8/D10: the transitional hip-cargo pin is now
  `9e29a01` (main after hip-cargo#136, which drops the wrapper's local
  `import typer` unless shadowed); `cli/*.py` regenerated with it.
- `data-model.md`: re-verified (katbeam still resolves from git in the lock)
  and restamped, since `uv.lock` changed.

## 2026-11-29 — per-call pointing centre for source gains (verified at `4006a1d`)

- `beamwizard.md`: `get_source_coordinates` and `get_time_variable_beamgain`
  take `pointing_centre=` for one call, as `get_rotation_averaged_beam` does
  (ratt-ru/pfb-imaging#417). Stamped `4006a1d`.

## 2026-11-29 — `flip_y` reaches `get_source_coordinates` (verified at `193dddb`)

- `beam-orientation.md`: the interim `flip_y` now applies to point gains as
  well as renders; the before/after gains on the L cube; the M1
  perturbations are now relative to the flipped default (reproduce an older
  run with `flip_y = False`). `utils.py` and `scripts/test_beam_orientation.py`
  line references re-mapped. Stamped `193dddb`.
- `beamwizard.md`: `get_source_coordinates` and `lm_to_pixel` sections say
  where the flip is applied and name the test that pins it; every `utils.py`
  line reference re-mapped (several predated `4006a1d`). Stamped `193dddb`.

## 2026-11-30 — hip-cargo 0.5.0rc2 from PyPI, ahead of 0.4.0rc1 (verified at `036a8ba`)

- `design-decisions.md`: D8 — the floor is `hip-cargo>=0.5.0rc2` from PyPI
  and the `[tool.uv.sources]` git pin is gone (transitional exception
  closed); the image's `git` layer now serves katbeam alone. D5 — every
  `[full]` requirement is marked `python_version >= '3.11'`, so a 3.10
  `[full]` install is empty and the pre-flight sends every command to the
  container (`tests/test_extras.py`). D18 — the wrapper's pre-flight checks
  `[full]` from metadata but only warns on versions, so the module-scope
  zarr/xarray check is still what sends `auto` to the container; the 3.10
  xarray line is gone. D10 — `cliff.toml` matches hip-cargo's template (first
  line rendered in the template; `BREAKING CHANGE:` footers now count).
  `pyproject.toml` line references re-mapped. Stamped `036a8ba`.

## 2026-11-30 — uv and the hip-cargo rc floor (verified at `9a49d43`)

- `design-decisions.md`: D8 no longer claims the `>=0.5.0rc2` floor lets uv
  pick the rc. uv allows a named pre-release only for a direct requirement,
  so `uv pip install meerkat-beams==0.4.0rc1` fails without
  `--prerelease=allow`; pip installs it. Stamped `9a49d43`.

## 2026-11-30 — Python 3.14, no `requires-python` cap (verified at `83fbdc0`)

- `design-decisions.md`: D5 retitled "3.11+ full"; the CI bracket is 3.11 and
  3.14 (arm64 on 3.14); `requires-python` has no upper bound, with why (pip
  rejected every release on 3.14, blocking `pfb-imaging[full]`; #65). D10's
  arm64 job name and `publish.yml` Pythons, and D22's numba note, follow.
  `pyproject.toml` line references re-mapped (several were stale since the
  pip/uv comment). Stamped `83fbdc0`.

## 2026-12-03 — hip-cargo 0.5.0 final (verified at `19adc18`)

- `design-decisions.md`: D8 — the floor is `hip-cargo>=0.5.0`; the uv
  pre-release caveat is now history (it applied to 0.4.0rc1/rc2), with a
  rule not to ship a final on a pre-release floor. D10's changelog notes:
  `commit_preprocessors` is empty and the body template drops a trailing
  `(#N)` only for the commit's own PR (hip-cargo 0.5.0 template), which
  restored the issue references in two subjects. Template source moved to
  `v0.5.0`; `pyproject.toml` line references re-mapped. Stamped `19adc18`.

## 2026-12-04 — `build:` commits get a changelog group (verified at `92b55b9`)

- `design-decisions.md`: D10 — `cliff.toml` maps `build:` to `### Build`
  (it had no parser, so build commits landed under `### Other`), and every
  allowed commit type needs a parser. Stamped `92b55b9`.

## 2026-12-04 — MdV papers and EVLA Memo 219 folded in (verified at `193dddb`)

Docs only; no code changed.

- New `literature.md`: digest of de Villiers 2023 (arXiv:2301.06752), de
  Villiers & Cotton 2022 (AJ 163, 135) and EVLA Memo 219. Stamped `193dddb`,
  the last commit changing the code it checks against (`utils.py`).
- `beam-orientation.md`: new section "What the literature settles". It
  answers cgchoza's three questions on issue #9. The unflipped mapping is
  dVC22 Eqs 1–2. Receptor 0 is H, in a non-IAU frame. The npz `m` order and
  the H/V unit-vector signs are recorded nowhere. Cross-pol negation equals
  `diag(1,1,−1,−1)` Mueller conjugation, and the vertical-plane symmetry
  explains why the mirrors mimic it below the TE21 cutoff. There is a
  tension with the Stokes-I `flip_y` evidence, a data-frame checklist from
  M219, and next tests. Three new knobs are added to the M1 list. Keeps
  `193dddb`.
- `data-model.md`: the npz `E_pq` index order, and a polarisation-frame note
  on the BDS (`XX` = `H⊗H`, Q positive for H, the IAU conversion). Keeps
  `18c32fa`: the only covered-code change since is `utils.py` BeamWizard
  code, which this page does not describe.
- `index.md`: new `literature.md` row and a widened beam-orientation row.
  Re-stamped `193dddb`, the latest code commit its rows route to.

## 2026-12-04 — PrepKAT `feed_flip` in the data-frame checklist (verified at `193dddb`)

- `beam-orientation.md`: the receptor-labelling check now covers PrepKAT's
  `feed_flip`. It is `A V Aᴴ` with `A` the unit anti-diagonal, i.e. the
  pure `H ⇄ V` swap (`D` on Stokes). The entry covers its
  `PREPKAT_FEED_FLIP` column keyword, the columns it leaves unflipped by
  default, and the zeroed `RECEPTOR_ANGLE`. The swap-versus-handedness
  paragraph now states that `D` and `F` are distinct and equal only up to a
  90° offset of the polarisation rotation (identity checked numerically).
  Keeps `193dddb`.

## 2026-12-04 — cross-hand-phase ambiguity is φ vs φ + π (verified at `193dddb`)

- `literature.md`, `beam-orientation.md`: EVLA Memo 219's `tan φ = −V′/U′`
  cannot tell φ from **φ + π**, not "π − φ" as the memo's text says. Both
  `U′` and `V′` change sign together, and `tan(π − φ) = −tan φ`. The
  "unpolarised-only" wording is replaced: the ambiguity is about solving
  without the polarised calibrator's known `U` sign. Raised by Greptile on
  #71. Stamps unchanged.

## 2026-12-08 — `flip_y` default reverted to `False` (verified at `668a43e`)

- `beam-orientation.md`: the interim-default paragraph is now history.
  Literature item 4 (the npz stores `m` ascending) moves to "Settled", on
  cgchoza's inset check and bennahugo's confirmation on issue #9. The
  "tension" paragraph is resolved in favour of the unflipped pattern; why
  the ESO137-006 residuals preferred the flip is still open. The data-frame
  checklist gains the rule from issue #9: use the beams as-is on
  IAU-relabelled data (PrepKAT), else `R(ψ + 90°) D M D R(ψ + 90°)ᵀ`. The M1
  perturbation note now says which commit range ran flipped. Re-stamped
  `668a43e`.
- `beamwizard.md`: `flip_y` defaults to `False`; the renamed test
  `test_flip_y_on_negates_the_beam_frame_m` replaces
  `test_flip_y_off_restores_the_unflipped_transform`. Re-stamped `668a43e`.
- `beam-orientation.md`, `beamwizard.md`, `design-decisions.md`: every
  `utils.py` line citation from 774 on moves down one (the docstring gained
  a line). `design-decisions.md` has no other change; re-stamped `668a43e`,
  since no covered code changed between its old stamp `92b55b9` and this
  commit.

## 2026-12-08 — receptor-swap rule corrected (verified at `668a43e`)

- `beam-orientation.md`: the first data-frame checklist bullet had the
  receptor rule backwards. It said to use the beams as-is on IAU-relabelled
  data and to swap on native data, contradicting the "Receptor labelling"
  bullet and the PrepKAT entry. Now: IAU-relabelled data (`X = V`) need
  `R(ψ) D M D R(ψ)ᵀ`, which is cgchoza's polkat result; native data
  (`X = H`) share the BDS labels and need no swap, with the derotated
  native case marked untested. Raised by Greptile on #74. The labelling
  bullet gains a polkat entry: its default 1GC steps `SWPHV` and `ZEROF`
  do the same pure swap as PrepKAT and zero `RECEPTOR_ANGLE`, marked only
  by the flag version `after_swap_and_zero`. Keeps `668a43e`.

## 2026-12-15 — S1–S3 array means (#73, verified at `2e07658`)

- `design-decisions.md` D6 and D19 record separate downloads and frequency
  ranges. `data-model.md` documents the repaired channels from
  ratt-ru/suricat-beams#30 and the cached-input test. `literature.md`
  distinguishes the measured S0 and S4 beams from the derived products.
- D19 flags the rounded frequencies after review. The README gives the
  exact S1–S3 channel centres so the default frequency guard accepts them.
- `data-model.md` records the independent HH sample at the splice, verified
  at `a3919dd`.

## 2026-12-15 — band identification (verified at `9762522`)

- `design-decisions.md` gains D23: `bands.BAND_FREQ_RANGES_HZ` and
  `identify_band` move here from ratt-ru/pfb-imaging#449, since S1–S3 now have beams
  and the downstream copy refused them. D6 notes that the passbands follow
  the band registry. Re-stamped `9762522`.

## 2026-12-15 — single receiver labels (verified at `94a24c4`)

- D23 records that `identify_band` treats a string as one label. This keeps
  free text from selecting a receiver by a single letter in the U/L overlap.

## 2026-12-15 — repaired S0 and S4 downloads (#75, verified at `97a79f0`)

- D6 records the two revised cache keys. D19 distinguishes sampled channel
  centres from the nominal passbands in D23.
- `data-model.md` records the repaired edges, S0 channel 0 and the regression
  checks against the overlapping S2 beam.

## 2026-12-17 — dependency group markers (verified at `df7aae5`)

- D5 records the whitespace required after a direct URL and the regression
  test for the katbeam parsing failure in Dependabot.

## 2026-12-17 — HCI pointing metadata (#59, verified at `cc3d970`)

- `data-model.md`, `beamwizard.md` and D21 describe the original field
  direction in both HCI layouts, pointing overrides and the single-pointing
  limit. The index links to the input schema. Refreshed the affected
  `utils.py` line references, including those in `beam-orientation.md`.
