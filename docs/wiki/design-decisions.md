---
type: Design Ledger
title: Design decisions, conventions, and recurring gotchas
description: Context/Decision/Rationale/Consequences ledger for meerkat-beams' load-bearing choices, plus the interpolation gotchas and the settled/reversed conventions.
tags: [design, phase-centre, zarr, decisions, conventions, gotchas, cache, hip-cargo, release, versioning, changelog, katbeam, baseline-groups, meerkat+, fits, eidos]
timestamp: 2026-12-17T13:26:18Z
last_verified_commit: cc3d970
---

# Design decisions, conventions, and recurring gotchas

Context/Decision/Rationale/Consequences ledger for load-bearing choices in
`meerkat-beams`. Entries are numbered D1–D23 and are not chronological;
cite the entry ID plus its Source when referring to one of these decisions
elsewhere.

## D1 — `interpolate_beam` prefilter is applied exactly once, cached dtype-aware

**Context:** `scipy.ndimage.map_coordinates` can prefilter its input itself
(`prefilter=True`, the scipy default) or accept an already-filtered array.
`BeamWizard.interpolate_beam` needs the same prefiltered cube repeatedly
(once per source/time), so filtering on every call would be wasteful, and
double-filtering would silently corrupt the interpolated values.

**Decision:** `_get_prefilter` (`src/meerkat_beams/utils.py:1086-1123`) runs
`scipy.ndimage.spline_filter` once per `(var, i, j, order)` key and caches
the result; `interpolate_beam` (`utils.py:1261-1308`) then calls
`map_coordinates` against that cached array with `prefilter=False`
(`utils.py:1301-1308`). The cache's output dtype is **not** unconditionally
`float32` — it is chosen per variable kind: `np.complex64 if
np.iscomplexobj(da) else np.float32` (`utils.py:1112-1116`). Complex
variables (`jones`, `njones`, `mueller`, `nmueller`) cache as `complex64`;
real variables (`stokes`, `nstokes`) cache as `float32`. Passing a real
dtype for complex input would make scipy implicitly promote it (a
version-dependent `UserWarning`), so the dtype is picked explicitly
instead.

**Rationale:** `_get_prefilter` already applied `spline_filter`; flipping
`prefilter` back to `True` in the `map_coordinates` call would re-filter
already-filtered coefficients (double-filter trap). The dtype-aware cache
exists because an earlier, simpler `float32`-only cache silently dropped
the imaginary part of complex beams.

**Consequences:** Do not flip `prefilter` back to `True`. Do not hardcode
the `_get_prefilter` output dtype to `float32` when adding new variable
kinds — check `np.iscomplexobj` first, or complex variables will lose
their imaginary part without raising. See `beamwizard.md` for the full
prefilter contract, including how the dtype rule propagates through
`get_time_freq_beam`'s zarr writes.

**Source:** `utils.py:1086-1123,1301-1308`; `test_subpixel_matches_direct_scipy`,
`test_prefilter_complex_var_is_complex64_without_warning`
(`tests/test_beam_wizard.py`); commit `0f2a4f4` ("test: add tests for
complex Mueller term" — landed the dtype-aware cache).

## D2 — Explicit off-cube policy (`mode=constant, cval=0`)

**Context:** `map_coordinates` needs an explicit policy for coordinates
that fall outside the beam cube's X/Y extent; the scipy default
(`mode="constant", cval=0.0`) happens to match what's wanted here, but
leaving it implicit means a future scipy version or a copy-pasted call
site could silently change behavior (e.g. to nearest-edge extrapolation).

**Decision:** `interpolate_beam` passes `mode="constant", cval=0.0`
explicitly (`utils.py:1306-1307`) rather than relying on the scipy default.
Out-of-cube coordinates return `0`, not a nearest-edge value or `NaN`.

**Consequences:** Callers requesting positions well outside the beam
support get zero gain, not an error or an extrapolated guess — relevant
for sources near the edge of a wide field.

**Source:** `utils.py:1306-1307`; `test_out_of_range_xy_returns_zero`
(`tests/test_beam_wizard.py`).

## D3 — `get_time_freq_beam` accepts only canonical `dim_names`

**Context:** `get_time_freq_beam`'s `dim_names` parameter is positionally
interpreted (index 0 = time axis name, 1 = freq, 2 =
polarization/ij, 3 = x/l, 4 = y/m). Real permutation of the underlying
array to match an arbitrary `dim_names` ordering is not implemented.

**Decision:** Only the canonical xradio order
`("time", "frequency", "polarization", "l", "m")` is accepted; any other
tuple raises `ValueError` (`utils.py:1949-1955`).

**Rationale:** A non-canonical tuple would relabel the dims without
reordering the underlying array — silent data corruption, not a
formatting choice. Raising is strictly safer than partial support.

**Consequences:** Do not add "convenience" reordering via `dim_names`
without implementing real permutation of the array first; a caller
wanting a different axis order must transpose the opened dataset
themselves after the fact.

**Source:** `utils.py:1949-1955`; `test_time_freq_beam_rejects_non_canonical_dim_names`
(`tests/test_beam_wizard.py`).

## D4 — Rotation-averaged maps are `(Y, X)` (FITS) order

**Context:** `get_rotation_averaged_beam` used to build its 1D `l`/`m`
meshgrid with `indexing="ij"`, producing `(X, Y)`-indexed mean/variance
maps — transposed relative to FITS-convention `(Y, X)` consumers
(breifast, pfb-imaging `hci`). killick found the bug via a covariance-map
reference pixel (`rho[x, y] = 1.000` vs `rho[y, x] = -0.15`); it stayed
hidden elsewhere because the MeerKAT rotation-averaged beam is nearly
circularly symmetric, so a transpose barely changes it.

**Decision:** `np.meshgrid(l, m)` (default `"xy"` indexing, not `"ij"`,
`utils.py:1550`) now returns `(NY, NX)`-shaped maps natively, matching
FITS convention (axis 0 = m/north, axis 1 = l/east). Settled at commit
`616906b`.

**Consequences:** This is the settled convention — downstream consumers
must consume the maps as `(Y, X)` with **no** on-receipt transpose. Do not
flip this back to `(X, Y)`. breifast is a separate, still-open case: it
has not adopted this package yet, so its own stopgap on-receipt transpose
(`killick-polishes-silver` @ `0a898bb`) remains correct until it does —
see `beam-orientation.md` for the full post-mortem and the distinction
between this settled index-order question and the still-provisional
physical orientation convention (D9-adjacent, not in this ledger's
numbered list — see `beam-orientation.md`).

**Source:** `utils.py:1542-1550`; `test_rotation_averaged_beam_1d_lm_returns_y_x_order`,
`test_rotation_averaged_beam_map_indexes_as_y_x` (`tests/test_beam_wizard.py`);
`beam-orientation.md`.

## D5 — Python support policy: 3.11+ full, 3.10 lightweight-only

**Context:** The `[full]` extra pulls in the full scientific stack
(`xarray`, `zarr` (unpinned, D18), `astropy`, `scipy`, `numpy`, `matplotlib`, `dask`,
`gdown`, `hip-cargo[s3]`; `dask-ms` was dropped for issue #28);
some of that stack's transitive deps lag on 3.10 support or aren't worth
pinning for a base install.

**Decision:** 3.10 is supported only for the lightweight base install
(CLI + hip-cargo container dispatch, no `[full]`); it is deliberately
excluded from the CI test matrix (`.github/workflows/ci.yml`
`matrix.python-version = ["3.11", "3.14"]`, the oldest and newest full-install
Python, as in hip-cargo's template since 0.5.0; #61, #65) and instead pinned by
a dedicated `lightweight` CI job that installs only the base package and
checks `mbeams --help` on 3.10. Test-group deps in `pyproject.toml` carry
`python_version >= '3.11'` markers for the same reason
(`xarray-ms`, `msv4-utils`). Since hip-cargo 0.5.0 **every** `[full]`
requirement carries that marker too (hip-cargo's template rule;
`tests/test_extras.py` fails on an unmarked line). Packaging has no
per-extra `requires-python`, so the marker is the only way to make a 3.10
`pip install meerkat-beams[full]` install nothing. The generated CLI's
pre-flight (D18) then finds no `[full]` requirement that applies and sends
every command to the container, printing
`meerkat-beams[full] does not support this environment (Python 3.10...)`.
Before, `[full]` on 3.10 installed an untested stack (`xarray>=2025.6` plus
every unmarked package), and commands ran natively on it.

`requires-python` has **no upper bound** (`>=3.10`; the `<3.14` cap went in
#65). pip honours a dependency's `requires-python` ceiling, so the cap made
pip reject every meerkat-beams release on 3.14 and with it
`pip install pfb-imaging[full]` there; uv ignores such a ceiling, which is why
pfb-imaging's uv-based CI never showed it. A new Python is supported by
widening the CI bracket, not by lifting a cap.

**Consequences:** Do not add 3.10 to the main test matrix. Do not re-add an
upper bound to `requires-python`. A CLI-only
change intended to work on 3.10 should be smoke-tested against the base
install, not the full test suite. A new `[full]` requirement needs
`; python_version >= '3.11'`, joined with `and` to any marker it already has.

For a direct URL in a dependency group, leave a space before the marker
delimiter (`@main ; python_version >= '3.11'`). uv accepted the katbeam
requirement without that space, but Dependabot failed to parse it.
`tests/test_extras.py` checks every dependency group string with
`packaging.requirements.Requirement`.

**Source:** `pyproject.toml:6-9,31-67,117-148`; `tests/test_extras.py`;
`.github/workflows/ci.yml` (the `test` matrix and the `lightweight` job);
AGENTS.md ("Conventions" section).

## D6 — Band cache under `MBEAMS_CACHE_DIR`

**Context:** `BeamWizard(band=...)` needs a beam dataset (BDS) to attach
to; building one from scratch means downloading a per-band mean-beam
zarr from gdrive and converting it, which is too slow to repeat on every
construction.

**Decision:** `BeamWizard(band=...)` routes through `cache.ensure_band_bds`
(`src/meerkat_beams/cache.py`), which auto-downloads the mean-beam zarr
tarball from gdrive and converts it to a compressed BDS, caching both
under `cache_root()` (`$MBEAMS_CACHE_DIR`, else
`$XDG_CACHE_HOME/meerkat-beams`, else `~/.cache/meerkat-beams`) as
`inputs/<key>.zarr/` and `bds/<key>.bds.zarr/`. For these bands the key is
`MeerKAT_<BAND>` with the S0 and S4 exceptions below.
Downloads and conversions land in a sibling `.partial` directory first and
are atomically promoted (`os.replace`) on success; a stale `.partial` or
stale download tarball from a killed process is cleared on the next call
(`_clear_partials`). Supported bands are exactly the keys of
`BAND_GDRIVE_IDS` — `U`, `L`, `S0`, `S1`, `S2`, `S3`, `S4`.
Concurrent first-time downloads of the same band from multiple
processes are **not** guarded — warm the cache from a single process.

For #73 we published a separate mean-beam archive for each of S1–S3.
This keeps a cold cache to one download and one conversion per requested
band. All five S-band means use the repaired products from
[ratt-ru/suricat-beams#30](https://github.com/ratt-ru/suricat-beams/issues/30).
We replaced S0 and S4 in place on Drive, preserving their IDs and archive
layouts. A cached BDS bypasses the download, and a cached input can rebuild
the old BDS. So `_cache_key` gives **both** layers new names for just these
two products (`MeerKAT_S0_v2`, `MeerKAT_S4_v2`). Older copies remain on disk.
See [data-model.md](data-model.md) for channel selection and provenance.

**Consequences:** A second consumer of `cache.cache_root()` is the
beam-orientation validation tooling's calibrator-MS cache
(`test_ms/<MS_BASENAME>/`, `scripts/beam_orientation/download.py`) — same
unlocked, single-process download posture. Any new "supported bands" work
must update `BAND_GDRIVE_IDS`, not a separate hardcoded list — code that
special-cases band names elsewhere risks drifting from this registry.
The nominal passbands in `bands.BAND_FREQ_RANGES_HZ` follow the same
registry; a unit test fails if their keys differ (D23).

**Source:** `cache.py:29-39` (`BAND_GDRIVE_IDS`/`SUPPORTED_BANDS`),
`cache.py:1-21` (module docstring: cache layout, resolution order,
concurrency posture), `cache.py` (`_cache_key`, `ensure_band_bds`);
`test_beam_wizard_band_routes_through_cache` (`tests/test_beam_wizard.py`),
`test_registry_contains_expected_bands`,
`test_ensure_band_bds_rejects_unknown_band`,
`test_ensure_band_bds_clears_stale_partials`,
`test_repaired_band_bypasses_old_input_and_bds` (`tests/test_cache.py`).

## D7 — hip-cargo three-layer + cab round-trip discipline

**Context:** `mbeams` commands need a Typer CLI, a Stimela cab definition,
and a plain-Python implementation, kept in lockstep. Hand-maintaining all
three risked drift between the CLI's declared interface and what the cab
actually described.

**Decision:** One-to-one layout: `cabs/foo.yml` ↔ `cli/foo.py` ↔
`core/foo.py`. `cli/*.py` is generated by `hip-cargo generate-function`
from the cab YAML — it is **not** hand-written and must not be
hand-edited. The pre-commit `generate-cabs` hook runs
`hip-cargo generate-cabs` on every commit to regenerate cab YAML from
`cli/*.py`; the inverse direction (`cab → cli`) is manual via
`scripts/genfuncs.sh`. Since hip-cargo 0.5.0 (#61) the generated wrapper
calls `<cmd>_core(**params)`, so core parameter names must equal the CLI's,
and it falls back to the container only on an `ImportError` raised while
*importing* core (not during the call), re-raising one that names a
`meerkat_beams` module. D18 depends on that distinction.

**Rationale:** `cli → cab → cli` must compose to the identity, or the
generated CLI and the cab YAML silently diverge over time.

**Consequences:** If a CLI signature needs to change, edit the cab YAML
and run `scripts/genfuncs.sh` (or edit `cli/*.py`'s core-adjacent logic
only in `core/*.py`, which is plain Python and free to hand-edit).
`tests/test_roundtrip.py` (hip-cargo's template since #61; commands are
discovered) fails the build if `cli/*.py` drifts from what hip-cargo would
regenerate from `cabs/*.yml`, or a committed cab from what `generate-cabs`
emits; it also checks that `**params` binds to each core signature and that
every cab command is registered on the app — treat a round-trip failure as "cab
YAML needs a fix" or "hip-cargo regen is non-idempotent (upstream bug)",
never as license to hand-patch `cli/*.py`.

**Source:** AGENTS.md ("CLI ↔ cab generation" section);
`tests/test_roundtrip.py` (`test_the_committed_cli_is_what_generate_function_emits`,
`test_the_committed_cab_is_what_generate_cabs_emits`,
`test_the_core_function_accepts_what_the_wrapper_passes`,
`test_every_cab_command_is_registered_on_the_cli`); `src/meerkat_beams/cli/*.py`.

## D8 — hip-cargo git dependency retired

**Context:** For most of the `dev001` branch's life, `meerkat-beams`
depended on `hip-cargo @ git+https://github.com/landmanbester/hip-cargo.git@main`
because recent cli↔cab fixes (list-default round-tripping, `image:`
persistence) were not yet in a tagged release. A git dependency blocks a
clean PyPI publish and is why the Dockerfile installed `git` at all.

**Decision:** Resolved from PyPI rather than git (`pyproject.toml:26`,
commit `3bb9b3d`); `uv.lock` confirms the resolved source is
`{ registry = "https://pypi.org/simple" }`, not a git ref. The transitional
git-main pin is gone from `pyproject.toml`. The floor has since moved to
**`hip-cargo>=0.4.0`** (commit `4b07822`), which also changed a
`cabs/mdv_to_xradio.yml` default from `'-1'` to `-1` — the newer generator
emits the unquoted form, so the cab had to be regenerated to keep
`test_roundtrip.py` green. What D8 settles is the *source* (PyPI, not git);
the floor itself is expected to keep moving. It is now
**`hip-cargo>=0.5.0`** (#61): the generated `cli/*.py` imports
`Directory`/`File` from `hip_cargo` and calls `hip_cargo.utils.runner.preflight`,
neither of which 0.4.0 has. The 0.4.0rc1 and 0.4.0rc2 releases had the floor
at `>=0.5.0rc2`. pip accepted that rc because the specifier names a
pre-release, but uv applies the rule only to *direct* requirements, so
`uv pip install meerkat-beams==0.4.0rc1` failed (`pre-releases weren't
enabled`) without `--prerelease=allow`. A final-release floor has no such
problem; do not put a pre-release floor in a final release.

**Transitional exception (#61, closed).** While conforming to hip-cargo 0.5.0
ahead of any 0.5.0 on PyPI, `[tool.uv.sources]` pinned hip-cargo to a
git-main commit (last `9e29a01`). Git main still reported `0.4.0`, so the
floor could not name 0.5.0 meanwhile, and a release cut in that state would
have resolved PyPI 0.4.0 (a wheel ignores `[tool.uv.sources]`). The pin was
removed when 0.5.0rc2 reached PyPI, before the 0.4.0rc1 release.

**Consequences:** The `git` install layer in the Dockerfile, present
*solely* for the git dependency, has been removed (commit `2a15cbb`): the
`[full]` extra the image installs has no git dependencies, and the image
builds and runs `mbeams --help` without `git`. Issue #16 tracked the re-pin
and was closed on 2026-07-27. The only git dependency left in
`pyproject.toml` was the dev/test-only `katbeam` pin (D11).

Since #61 the image installs the locked `[full]` stack (`uv export --locked
--no-dev --extra full`, then the package with `--no-deps`), and `git` is
back. One `git+` requirement reaches that export, `katbeam` (the hip-cargo
pin above was the other until it was removed): uv keeps one source per
package, so the dev/test git pin also replaces the `[full]` extra's PyPI
requirement in the lock. The image therefore carries git-main katbeam (S-band
model included), unlike a `pip install meerkat-beams[full]`. Drop the `git`
layer once no export line is `git+` (`uv export --no-dev --extra full | grep
git+`), i.e. when katbeam publishes the S-band model and the D11 pin goes.

**Source:** `pyproject.toml:26`; commits `3bb9b3d` ("build: depend on
hip-cargo>=0.3.0") and `4b07822` ("build: upgrade hip-cargo >= 0.4.0");
`uv.lock` (`hip-cargo` package entry, `source =
{ registry = ... }`); issue #16 ("M2: Re-pin from hip-cargo git main to
the next tagged release", closed 2026-07-27); `Dockerfile`; commit
`2a15cbb`; issue #61 (the `[tool.uv.sources]` pin and its removal).

## D9 — "No PyPI release" decision reversed

**Context:** PR #8's original merge note treated `meerkat-beams` as a
demonstrator branch not intended for its own release — consumers would
either vendor it or wait for the upstream `suricat-beams` port.
`pfb-imaging#237` (merged 2026-07-27) needed an installable, versioned
`meerkat-beams` to depend on; pointing a merged pfb-imaging feature at a git fork is not
acceptable.

**Decision:** Reversed — the package is released on PyPI (`0.0.1` on
2026-07-27, `0.1.0` on 2026-10-06). Issue #17
("Cut the first PyPI release of meerkat-beams", closed 2026-07-28) named D8 (the
hip-cargo git dependency) as its hard blocker: a git dependency in
`pyproject.toml` cannot be published to PyPI as-is.

**Consequences:** Consumers pin a real version — pfb-imaging depends on
`meerkat-beams>=0.1.0`. The upstream `suricat-beams` port that the original
plan relied on is no longer planned (issue #21, closed 2026-10-13):
meerkat-beams is the canonical package.

**Source:** PR #8 merge note ("Update (2026-07-24): the original 'no
PyPI release' plan has been reversed..."); issue #16; issue #17; issue #21;
tags `v0.0.1`, `v0.1.0`.

## D10 — PEP 440 versions and a generated changelog

**Context:** The release machinery was `hip-cargo init` scaffold that had
drifted. `tbump.toml` declared a `[[file]]` entry searching for
`ghcr.io/landmanbester/meerkat-beams:{current_version}` in
`_container_image.py`, but that file holds `:latest` — and tbump validates
every `[[file]]` search string before bumping. `tbump` therefore refused
every version, failing with `Error: Current version string: (0.0.0) not
found in src/meerkat_beams/_container_image.py`. Separately there was no
changelog machinery, and the version regex matched bare semver only.

**Decision:** Ported hip-cargo's arrangement. `tbump.toml` takes the PEP 440
regex (optional `(a|b|rc)N`, optional `.postN`) plus `channel`/`release`/`post`
fields defaulting to `""`; `message_template` becomes `chore(release): bump
version to {new_version}`; the `[[file]]` entry for `_container_image.py` is
**deleted** rather than repaired. `cliff.toml` (new) drives git-cliff from two
`before_commit` hooks. `conventional-pre-commit` gates messages at
`commit-msg`.

**Rationale:** The deleted `[[file]]` entry was redundant, not just wrong —
the tag is already rewritten by the `before_commit` regex hook, and
`update-cabs.yml` resets it to `:latest` on `main` afterwards. That
`:latest`-on-main / pinned-on-tag cycle is deliberate and was already correct;
the `[[file]]` entry fought it. hip-cargo has the hook and no such entry.

**Consequences:**

- **`message_template` and the commit-msg hook are coupled.** The old
  `"Bump version to {new_version}"` is not conventional; installing the hook
  without changing it would make tbump's own release commit fail the gate it
  just added. Verified directly: that exact string is rejected by
  `conventional-pre-commit`, the new one passes. Do not revert one without
  the other.
- **`publish-container.yml` had to move from `type=semver` to `type=pep440`.**
  `v0.1.0rc1` is not valid semver, so a pre-release tag would have produced no
  container tags at all — silent until the first rc.
- **`publish-container.yml` does not run for pull requests.** It publishes on
  a push to `main` (`latest`, i.e. when a PR is merged), on a version tag, and
  on a manual `workflow_dispatch` run. It used to push a branch-named image
  for every open PR so that lightweight installs could test a feature branch;
  that was overkill, and a fork's `pull_request` run could not push anyway
  (read-only `GITHUB_TOKEN`, "installation not allowed to Write organization
  package", PR #46). To publish a feature-branch image, the maintainer runs
  `gh workflow run publish-container.yml --ref <branch>`, which tags the image
  with the branch name (`/` becomes `-`); a manual run on `main` republishes
  `latest`. Pointing `_container_image.py` at that tag on the branch is also a
  manual maintainer step — agents leave the tag at `:latest`. Two things
  follow: a PR that breaks the `Dockerfile` is not caught until it is merged,
  and `pull_request_target` must not be used to bring PR images back (it
  would build a fork's Dockerfile with a write token).
- **The image is multi-arch: `linux/amd64` and `linux/arm64` under one tag**
  (#43), so container dispatch works unchanged on arm hosts. Since #61 each
  architecture builds on a native runner (`ubuntu-latest`,
  `ubuntu-24.04-arm`) and pushes by digest; a `merge` job stitches the
  digests into one manifest under the tags from a shared `meta` job (which
  also supplies each image's OCI labels) and fails if a built architecture is
  missing. This replaced a single QEMU job, which was cheap only while every
  `[full]` dependency shipped an aarch64 wheel. A per-ref `concurrency` group
  lets the `update-cabs` push cancel the superseded `main` build, so `latest`
  comes from the newest commit. Both architectures install from `uv.lock`
  (D8). CI's arm64 test job (`Tests (3.14, arm64)`, one Python version by
  design) catches a missing aarch64 wheel in the locked environment first.
- **CI runs on pull requests, not on pushes** (#61, hip-cargo 0.5.0): PRs
  into `main` or a `dev-*` branch, the twice-weekly cron (the only run on
  `main` itself), and `workflow_dispatch` for anything else, e.g. a stacked
  PR (`gh workflow run ci.yml --ref <branch>`). The `[skip checks]` gate is
  gone from CI; only `update-cabs` still reads the tag, to avoid re-triggering
  on its own push. The tbump release commit reaches `main` without a PR, so
  `publish.yml` runs the test suite (3.11, 3.14) before uploading to PyPI.
  `publish-container.yml` publishes `:X.Y.Z` on the tag independently, so a
  release whose tests fail can leave an image with no PyPI release.
- **Do not restore the `[[file]]` entry for `_container_image.py`,** and do not
  "fix" that file to a version number on `main`. Both re-break `tbump`.
- **`CHANGELOG.md` is generated and hand edits do not survive.** `git-cliff -o`
  rewrites the file from full git history on every release, so it is not a
  prepend. Changelog defects must be fixed in `cliff.toml`.
- **Only the first line of a commit message is rendered.** Conventional
  commits already expose only their subject as `commit.message`, but
  `filter_unconventional = false` keeps unconventional ones whole, and PR #8's
  squash body alone once rendered 600 of the seeded changelog's 640 lines. The
  body template therefore renders `commit.message | split(pat="\n") | first`.
  This repo used to strip bodies with a `(?s)\r?\n.*` preprocessor instead;
  hip-cargo 0.5.0's template moved the cut into the template so that the body
  reaches git-cliff's parser, and `cliff.toml` now matches it (#61; the
  rendered changelog was byte-identical before and after).
- **A trailing `(#N)` is dropped only when N is the commit's own PR.** The
  body template strips `" (#" ~ commit.remote.pr_number ~ ")"` from the
  subject, since it already renders that PR as a link; `commit_preprocessors`
  is empty (hip-cargo 0.5.0's template). The preprocessor it replaced,
  `(?m) \(#[0-9]+\)$` → `""`, also ate issue references at the end of a
  subject. This repo merges with merge commits, so a subject's `(#N)` is an
  issue the author cited; the switch restored two of them (#39, #61) and
  changed nothing else in the rendered changelog.
- **Breaking changes are marked from the subject's `!`** (`refactor!: ...`)
  **or a `BREAKING CHANGE:` footer**; the `!` form was added for 0.4.0 (D21).
  The body template prefixes such a commit with `**BREAKING:**`, and
  `protect_breaking_commits = true` keeps a skip parser from dropping it. The
  footer form works only since bodies stopped being stripped (above).
- Commits predating enforcement land under `### Other` in the changelog. This
  is cosmetic and self-limiting — it cannot be tidied by hand (see above), and
  new commits are gated.
- **Every allowed commit type needs a parser in `cliff.toml`,** or its commits
  fall through to the `.*` catch-all and land under `### Other` too. `build:`
  had none until 0.4.0 (hip-cargo's template lacks one as well); it now maps
  to `### Build`. Adding a type to `conventional-pre-commit`'s list in
  `.pre-commit-config.yaml` means adding its parser in the same change.
- git-cliff is invoked via `uvx`, not declared as a dependency — cutting a
  release on a cold machine needs network access.
- This landed the machinery only. The first releases cut with it were
  `v0.0.1` and `v0.1.0` (see D9).

**Source:** `tbump.toml`; `cliff.toml`; `.pre-commit-config.yaml`;
`.github/workflows/publish-container.yml`, `ci.yml`, `publish.yml`;
`~/software/hip-cargo` at v0.3.0 (reference implementation), and its
templates at `v0.5.0` for the #61 changes.

## Recurring gotchas

- **Don't flip `interpolate_beam`'s `prefilter` back to `True`.** The
  cached array from `_get_prefilter` is already filtered; re-filtering it
  double-filters and silently corrupts interpolated values. See D1.
- **Don't hardcode the `_get_prefilter` output dtype to `float32`.** It's
  `np.iscomplexobj`-selected — complex variables (`jones`, `njones`,
  `mueller`, `nmueller`) need `complex64`, or the imaginary part is
  silently dropped rather than raising. See D1; `beamwizard.md`.
- **Don't re-transpose `get_rotation_averaged_beam`'s `(Y, X)` maps.**
  That index order is the settled convention as of commit `616906b`;
  a downstream on-receipt transpose (breifast's stopgap) is only correct
  because breifast hasn't adopted this package's output yet — don't add a
  new one against this package's maps. See D4.
- **Don't hand-edit `cli/*.py`.** All CLI-signature changes flow through
  the cab YAML plus `scripts/genfuncs.sh`; `test_roundtrip.py` exists to
  catch exactly this mistake. See D7.
- **The physical beam-orientation convention is provisional, not
  settled.** `get_source_coordinates`'s "0 is up, +90 is right" convention
  (distinct from D4's map-index order, which *is* settled) has not passed
  the M1 validation experiment as of this commit — see `beam-orientation.md`
  for the full status and open issues (#9–#12).

## D11 — katbeam as a synthesized BDS, interpolators retained

**Context:** Issue #22 asked for `katbeam`'s analytic MeerKAT beams to be
available through the same `BeamWizard` interface as the MdV holographic beams,
for two reasons: a lighter alternative needing no SARAO download, and an
independent model to cross-check ours against. The issue also asked for the
analytic beam to be evaluated **directly, without the scipy interpolators**,
since `JimBeam` is a closed-form function of `(l, m, freq)`.

Every BDS touchpoint in `BeamWizard` is narrow — `self.bds[var]`,
`coords["FREQ"]`, and `attrs["dx"/"dy"/"x0"/"y0"]` — but three call sites
(`get_source_coordinates`, `get_rotation_averaged_beam`, and `compute_plane`
inside `get_time_freq_beam`) each independently convert l/m degrees to beam
pixels before interpolating. That pixel conversion is exactly what an analytic
model has no analogue for.

**Decision:** Synthesize a BDS-shaped `xarray.Dataset` from katbeam
(`katbeam_bds.synthesize_katbeam_bds`) and let `BeamWizard` consume it as it
consumes an opened zarr. `spline_filter` and `map_coordinates` are **retained**;
the only `BeamWizard` changes are the construction branch, a `_get_prefilter`
guard, and the `average=` flag. The alternative considered and rejected was a
beam-source strategy object with an `evaluate_lm(...)` seam above the pixel
conversion, which would have delivered direct analytic evaluation and removed
the triplicated pixel arithmetic.

**Rationale:** `BeamWizard`'s interpolation, rotation and rendering code is left
completely untouched, so the MdV path cannot regress. The feature lands behind a
single construction line rather than a refactor of three call sites in a
900-line module.

**Consequences:**

- The issue's "without the need to use the `scipy` interpolators" is explicitly
  **not** delivered. Evaluation still goes through a spline fit to a sampled
  grid, so the synthesized beam carries interpolation error on top of the
  approximation error the analytic model already has. Anyone needing the exact
  analytic value must call `JimBeam` directly. Revisiting this means the
  strategy-object refactor, which this decision deferred rather than ruled out.
- The triplicated degrees→pixels arithmetic survives, so a future beam model
  that is not grid-shaped will face the same problem again.
- Frequencies outside the katbeam table are **refused**. `JimBeam`
  interpolates its squint/FWHM table with `np.interp`, which clamps silently, so
  asking the L model for 500 MHz would otherwise return the 856 MHz beam with no
  warning.
- The cosine-taper singularity at normalised radius `r = 0.4205339031217265` is
  replaced with its L'Hôpital limit `π/4`. In floating point it surfaces as
  `inf`, not `NaN` (the numerator is ~6.1e-17, not 0, so it is a divide-by-zero);
  `_sanitize` tests `~np.isfinite` and catches either. Left alone it smears
  across a whole slab in `spline_filter`. The replacement is currently
  unconditional on radius, so an unrelated non-finite value would also become
  `π/4` behind a warning — acceptable only because the taper is finite everywhere
  else and every model's FWHM is strictly positive (min 0.421 deg), leaving the
  singularity as the sole source.
- `npix` must be even, since `x0 = npix//2` lands on exactly 0° only then.
- Only the normalised variables exist, so `jones`/`stokes`/`mueller` raise: for
  katbeam the raw patterns differ from the normalised ones only by a
  per-frequency scalar, so there is no second, independent product to expose.
  The normalisation itself **is** applied, matching MdV — katbeam's raw `HH`/`VV`
  are only approximately unity on axis (0.9950 at 1712 MHz, because squint offsets
  each beam's peak), so without it the `n` prefix would mean something weaker here
  than it does for MdV and a caller correcting data would carry up to 0.5% on-axis
  error. The earlier claim that katbeam is "on-axis normalised by construction"
  was only approximately true and is why this needed fixing.
- `katbeam` is now in the `[full]` extra, resolved from **PyPI**, while the
  `dev` and `test` groups keep their `git+...@main` pin. A published `[full]`
  install therefore gets katbeam 0.1, which has **no S-band model** and a
  narrower L table (900–1650 vs 856–1712 MHz): S-band katbeam works only where
  git main is installed. This keeps the git-dependency pattern D8 retired
  confined to dev/test, at the cost of band support differing between install
  modes. Note `uv.lock` collapses both requirements to the git source, so any
  `uv sync` gets git main — the divergence bites only non-lock installs such as
  `pip install meerkat-beams[full]` and the `Dockerfile`, where the default L
  frequency axis also silently narrows. `require_model` names this explicitly
  when the S model is missing, and `BAND_GEOMETRY` refuses S-band geometry
  before that point, so neither failure is silent.
- Jones→Stokes conversion moved from `mdv_beams_to_bds` into `utils.py`
  (`jones_to_mueller`, `mueller_to_stokes`). Both models share it, which is what
  makes comparing our derived `nstokes[I,I]` against katbeam's own `I()` a real
  test of that conversion rather than a tautology. This is also why the
  synthesizer does **not** take the available shortcut of filling the four
  non-trivial Stokes entries directly — it would cut the per-block transient by
  ~10x instead of the ~2x complex64 achieves, but the cross-check would then
  verify the shortcut against katbeam rather than verifying our conversion, which
  is one of issue #22's two stated purposes. The memory was bounded by other
  means instead; see `data-model.md`.
- The per-block memory transient needed bounding twice over: an element-budgeted
  frequency chunk and complex64 arithmetic end to end. The naive combination of a
  fixed 256-frequency chunk and complex128 intermediates peaked at 3.3 GiB at
  `npix=128` — heavier than the MdV path this is meant to be a lighter
  alternative to. Reducing the chunk size alone does not help, because dask's
  threaded scheduler holds every live block concurrently.

## D12 — Baseline-group beams assembled on the fly, not stored

**Context:** Issue #30: a MeerKAT+ array mixes two dish types, so the beam on a
baseline depends on which pair of antennas forms it. Three groups are needed —
`MM`, `MPM`, `MPMP` — with the partitioning of visibilities left to the calling
application (pfb-imaging, QuartiCal).

**Decision:** BDS files on disk stay single-telescope; MKE is just another BDS.
`BeamWizard(band=..., group=...)` opens the two relevant stores and builds the
group's variables in memory at construction, assigning the result to `self.bds`.

**Rationale:** At the MdV-2026 grid (64 x 64 x 63) one Mueller variable is ~8 MB
and the full set ~25 MB, so eager assembly costs nothing and leaves
`_get_prefilter` and every downstream method untouched. The alternatives — baking
all three groups into the BDS schema (3x the Mueller on disk, a schema change,
three artefacts to distribute), one BDS per group, or lazy per-`(i, j)`
assembly — only pay off at the legacy 128 x 128 x 1024 size, which the 2026
generation does not use.

**Consequences:**
- A group wizard has no file behind it. Nothing reopens `self.bds`, and the
  dataset does not survive the process.
- Adding a group is a table entry (`GROUP_TELESCOPES`, `cache.GROUP_PRODUCTS`),
  not a data migration.
- Every existing `BeamWizard` method works against a group with no change,
  which is what makes `partition_mueller` (issue #27) a thin wrapper later.

## D13 — The mixed group stays complex, with p = MeerKAT

**Context:** For a baseline between antennas p and q, `V_pq = J_p X J_q^H`, so
the Stokes-basis block is `S^-1 (kron(J_p, conj(J_q))) S`. When p and q are the
same telescope this is real and `mdv_beams_to_bds`'s existing `.real` cast
applies. For a mixed pair it is genuinely complex, and it depends on which
antenna is first.

**Decision:** `MPM` keeps `complex64` Stokes variables; `MM` and `MPMP` take
`.real.astype(np.float32)` as before. The convention is fixed: the **first**
antenna of the baseline is MeerKAT and the second MeerKAT+.

**Rationale:** The imaginary part is a real component of the mixed-baseline
response, not numerical noise — discarding it to give callers one uniform dtype
would lose physics. The ordering matches MS antenna indexing, where MKE antennas
follow the MeerKAT ones, so a consistently-ordered partition always has
p in MeerKAT. Making the ordering a constructor argument was considered and
rejected: one documented convention beats two code paths that must agree.

**Consequences:**
- Callers must handle a complex block for `MPM` and a real one for the autos.
- The opposite ordering is a plain conjugate, with **no transpose**: baseline
  reversal Hermitian-conjugates the coherency matrix, and `P @ S == conj(S)` for
  the standard linear-feed basis, so `M_st(q,p) == conj(M_st(p,q))`. Beware the
  tempting wrong version — at the *coherency* level the relation is a permutation
  of the index `2*receptor_1 + receptor_2` by `[0, 2, 1, 3]`, because
  `kron(A, B)` and `kron(B, A)` differ by that permutation and not by a
  transpose. Both are pinned by tests (`test_group_bds.py`,
  `test_jones_mueller.py`); an early draft of each test asserted the conjugate
  transpose and was wrong.
- `jones`/`njones` are absent for `MPM`: a cross baseline has no single Jones
  matrix, only the outer product.

## D14 — Normalise each Jones first, then cross

**Context:** A group block can be normalised either by crossing the raw Jones
cubes and dividing by the result's own centre, or by crossing the two already
on-axis-normalised `njones` cubes.

**Decision:** Cross the stored `njones`, which are each pre-multiplied by the
inverse of their own central-pixel Jones.

**Rationale:** The product of two on-axis-normalised Jones matrices is the
identity on axis, so `MPM`'s `nstokes` behaves exactly like `MM`'s and
`MPMP`'s, and no new normalisation code is needed. Verified on the real beams:
all three groups are the identity on axis to 1e-3.

**Consequences:** A caller predicting apparent flux uses `nstokes`/`nmueller`;
`stokes`/`mueller` are the raw voltage products. This was folklore before and is
now stated in `data-model.md`.

## D15 — Generation follows group; L band only

**Context:** Two MdV generations exist on incompatible grids: the legacy
128 x 128 / 1024-channel / +-4 deg products behind `cache.BAND_GDRIVE_IDS`, and
the MdV-2026 64 x 64 / 63-channel / +-2 deg products, which are the only ones
with a matched MeerKAT/MeerKAT+ pair.

**Decision:** `group=None` resolves the legacy generation, unchanged. Asking for
**any** group switches to MdV-2026. Only L band supports groups; an S-band group
request raises. `_build_group_bds` requires exactly matching spatial grids and
performs no resampling.

**Rationale:** Mixing generations within one wizard would make `MM` and `MPM`
incomparable, which defeats the point of asking for a group. An explicit
`generation=` argument orthogonal to `group` was rejected for exactly that
reason. On L band the pair matches exactly (`beam_eavg_L` and `beam_mavg_L`:
both 64 x 64, `CDELT1 = 0.0625` deg, 63 channels from 869.375 MHz), so no
resampling is needed at all. S band has no such pair: MKE's `beam_eavg_S3`
(2420-3268 MHz, 0.03125 deg, +-1 deg) can pair with `beam_mavg_S04`, whose
channels align exactly (MKE S3 is its channels 48-110) but which sits on a
half-size +-0.5 deg grid, or with `beam_mavg_S0` + `beam_mavg_S4`, which match
spatially but leave a 27 MHz hole at 2611-2639 MHz straddling the middle of
MKE S3. Both were rejected over baking a cross-grid interpolation path in under
time pressure. **Do not re-litigate this without new MdV data** — the blocker is
the data, not the code.

**Consequences:**
- Single-telescope MKE S3 works today; only S-band *groups* are blocked.
- Channel centres are matched within `FREQ_MATCH_ATOL_HZ = 1 kHz` rather than
  for equality, since a 1e9 Hz centre round-tripped through float32 moves by
  ~64 Hz against a 13.375 MHz narrowest channel. One side covering more channels
  is sliced to the intersection.
- The MdV-2026 and MKE products are not published, so their `cache` entries
  carry `PLACEHOLDER_GDRIVE_ID`. `ensure_product_bds` refuses to download a
  placeholder and tells the caller to stage the input zarr by hand;
  `scripts/stage_group_cache.py` does that. Fill the real IDs into
  `MDV2026_GDRIVE_IDS` when the tarballs are published.
- `stage_product(..., force=True)` drops the **built BDS** as well as the
  staged input. `ensure_product_bds` returns early on `bds.exists()`, so a
  forced restage that left the BDS behind would silently keep serving a beam
  derived from the input the user had just replaced — the likeliest mistake
  in exactly the pre-publication window this script exists for.
- The channel match is required to be injective, and `fits_header` is
  refreshed when a frequency intersection slices the cube; see
  `data-model.md`.

**Testing note worth keeping:** the group fixtures deliberately give the
cross-hands `HV != VH` and the two stores different phase. An earlier
symmetric fixture left the whole group suite green under both a receptor-axis
transpose and a p/q swap — the on-axis identity check is symmetric under
both, and the conjugation test is symmetric under a p/q swap by construction,
so the `p = MeerKAT` contract was documented everywhere and pinned nowhere.
`test_nmueller_is_kron_of_p_with_conj_q` asserts the `kron` directly and also
asserts the reversed ordering does *not* satisfy it. Keep that asymmetry if
you touch the fixtures.

## Sources

- `src/meerkat_beams/utils.py:1086-1123,1261-1308` (`_get_prefilter`,
  `interpolate_beam`)
- `src/meerkat_beams/utils.py:1405-1690` (`get_rotation_averaged_beam`)
- `src/meerkat_beams/utils.py:1874-1955` (`get_time_freq_beam`,
  `_CANONICAL_DIM_NAMES` guard)
- `src/meerkat_beams/cache.py` (cache layout, `BAND_GDRIVE_IDS`,
  `ensure_band_bds`, `.partial` atomicity)
- `pyproject.toml:6-9,26,31-67,137-148` (Python support policy, hip-cargo
  dependency, `[full]` and test-group markers)
- `.github/workflows/ci.yml:58-244` (test matrix, `latest`, `zarr2` and `lightweight` jobs)
- `Dockerfile` (`git` layer removed in `2a15cbb`, back since #61 for the katbeam git pin; D8)
- `tests/test_beam_wizard.py`: `test_subpixel_matches_direct_scipy`,
  `test_prefilter_complex_var_is_complex64_without_warning`,
  `test_out_of_range_xy_returns_zero`,
  `test_time_freq_beam_rejects_non_canonical_dim_names`,
  `test_rotation_averaged_beam_1d_lm_returns_y_x_order`,
  `test_rotation_averaged_beam_map_indexes_as_y_x`,
  `test_beam_wizard_band_routes_through_cache`
- `tests/test_cache.py`: `test_registry_contains_expected_bands`,
  `test_ensure_band_bds_rejects_unknown_band`,
  `test_ensure_band_bds_clears_stale_partials`
- `tests/test_roundtrip.py`: the round-trip, signature and registration tests (D7)
- commit `0f2a4f4` ("test: add tests for complex Mueller term")
- commit `616906b` ("fix(utils)!: get_rotation_averaged_beam returns
  (Y, X)-ordered maps")
- commit `3bb9b3d` ("build: depend on hip-cargo>=0.3.0")
- issue #16 ("M2: Re-pin from hip-cargo git main to the next tagged
  release", closed 2026-07-27)
- issue #17 ("Cut the first PyPI release of meerkat-beams", closed
  2026-07-28)
- PR #8 (merge note, M1/M2 checklists)
- `docs/wiki/beamwizard.md`, `docs/wiki/beam-orientation.md`,
  `docs/wiki/data-model.md`
- AGENTS.md ("Architecture", "CLI ↔ cab generation", "Conventions"
  sections)
- issue #30 (MeerKAT+ Mueller blocks per baseline group), issue #27
  (`partition_mueller`, the follow-up this foundation is for)
- `src/meerkat_beams/utils.py` (`jones_to_mueller_cross`, `GROUP_TELESCOPES`,
  `FREQ_MATCH_ATOL_HZ`, `_build_group_bds`)
- `src/meerkat_beams/cache.py` (`GROUP_PRODUCTS`, `MDV2026_GDRIVE_IDS`,
  `ensure_group_bds`, `ensure_product_bds`)
- `tests/test_group_bds.py`, `tests/test_jones_mueller.py`,
  `tests/test_group_integration.py`, `tests/test_beam_wizard_group.py`

## D16 — `partition_mueller` assembles, it does not fuse

**Context.** A full 4×4 Mueller block means 16 calls to
`get_rotation_averaged_beam`. Each call recomputes the parallactic-angle geometry
and the rotated beam-pixel coordinates for the same times and the same pixels, so a
fused implementation could compute those once and interpolate all 16 elements
against them.

**Decision.** `partition_mueller` loops over `get_rotation_averaged_beam`, one call
per `(i, j)`, and stacks the means. No fused inner loop.

**Rationale.** The per-element cost is dominated by the order-3 `map_coordinates`
call, which evaluates 64 spline taps per point; the shared coordinate preparation
is roughly six numpy operations over the same points — on the order of 10% of the
work. Buying that 10% costs either a duplicated averaging core or a restructuring
of a load-bearing method that is already under test. One definition of
"rotation-averaged beam" is worth more than 10%.

The amortisation that actually matters is already there and is per *wizard*, not
per call: `_get_prefilter` caches on `(var, i, j, order)`, so the second and
subsequent partitions pay nothing for prefiltering. That is why `partition_mueller`
is a method.

**Consequences.** A fused version remains a drop-in replacement behind the same
signature if profiling in `pfb-imaging` ever justifies it — which is itself an
argument for having fixed the signature. The prefilter cache holds one cube per
block element for the wizard's lifetime; the sizes are tabulated in
[`beamwizard.md`](beamwizard.md) and in the method's docstring.

## D17 — katbeam is out of `partition_mueller` by scope, not by limitation

**Context.** `pfb-imaging` supports both `katbeam` and `BeamWizard`. Issue #27
proposed either giving `partition_mueller` a katbeam path returning a diagonal
block, or declaring katbeam the caller's own fallback, on the grounds that katbeam
"only gives per-correlation power beams, so at best it can produce a diagonal
Mueller".

**Decision.** `partition_mueller` raises `ValueError` for
`beam_model="katbeam"`, and the message says the exclusion is a scope decision.

**Rationale.** The stated grounds do not hold for this codebase:
`katbeam_bds.py` already synthesizes a full 4×4 `nstokes`/`nmueller` from a
diagonal Jones, and because HH ≠ VV the I↔Q coupling is genuinely non-zero. So a
katbeam path would have cost no extra code. The reason to leave it out is
different: katbeam has no MeerKAT+ model, so it could never serve the
`MM`/`MPM`/`MPMP` baseline groups this entry point exists alongside, and one
return type answering for two beam provenances is harder to reason about than one
that does not. `pfb-imaging` already has its katbeam fallback on its own side.

**Consequences.** A caller wanting an analytic Mueller block for a MeerKAT-only
array implements it, or asks for this decision to be revisited — in which case the
work is a few lines, not a feature. The error message is explicit so nobody
rediscovers the false premise. Note that `BeamWizard(beam_model="katbeam")` keeps
working for everything else, including `get_rotation_averaged_beam`.

## D18 — zarr is unpinned; we write zarr format 2

**Context.** `[full]` capped `zarr<3` from the first dependency commit, never
documented. dask-ms was the only other zarr constraint in the lock, and it went
with issue #28. A cap in a library's extra propagates: `pfb-imaging` is moving
to zarr 3, and a `meerkat-beams[full]` holding `zarr<3` would refuse to
co-install with it. Meanwhile consumers still on dask-ms need zarr 2.

**Decision.** `zarr` carries no bound. Every store we write is zarr **format**
2 (`utils.ZARR_FORMAT`) under either zarr-python major: xarray writers pass
`zarr_format=ZARR_FORMAT`; raw writes go through `zarr_open_group` /
`zarr_create_array`, which call `create_array(compressors=...)` on zarr 3 and
`create_dataset(compressor=...)` on zarr 2; `zarr_open_group` forces the
format only when creating (`"w"`/`"w-"`), so other modes open an existing
store in its own format. Inputs may be either format (`is_zarr_group`); a v3
input under zarr-python 2 fails early with a clear error
(`require_readable_zarr`). The floor is `xarray>=2025.8` (#47). Two
constraints set it. `zarr_format=` arrived in 2024.10, but xarray
2024.10–2025.4 fail to write under zarr 3 (reviewer bisect against zarr
3.1.6), which gave the original `>=2025.6`. Then pandas 3 made its new
`StringDtype` the default for string data, and xarray 2025.6–2025.7 cannot
encode it (`TypeError: Cannot interpret '<StringDtype(na_value=nan)>' as a
data type`), so every BDS string coordinate failed to write: 25 failures and
206 errors in the suite at 2025.7.1 with pandas 3.0.2, all passing at
2025.8.0. pandas and zarr are both unbounded, so a lower floor lets the
resolver pick a broken pair. CI's `floors` job runs the suite with xarray
pinned at the floor and everything else as locked, because the other jobs
only ever see the locked or the newest xarray. `[full]` installs nothing on
Python 3.10 (D5), so it carries no 3.10 xarray line; it used to keep
`xarray>=2025.6`, the last release there.

xarray has no **ceiling**, even though xarray>=2026.9 cannot drive
zarr-python 2 (#44). Upstream dropped zarr 2 on purpose: 2026.4 raised
xarray's own floor to `zarr>=3.0` and called zarr-python 2 unsupported, though
its compatibility code still ran (2026.4 and 2026.7 pass our suite on zarr
2.18.7); 2026.9 deleted that code, so every `open_zarr`/`to_zarr` raises
`TypeError: open_group() got an unexpected keyword argument 'zarr_format'`. A
cap cannot be made conditional on the zarr major, and a blanket
`xarray<2026.9` would hold zarr 3 users back. Instead
`require_zarr_xarray_compat()` raises `IncompatibleZarrStackError` naming the
fix (pin `xarray<2026.9` or move to `zarr>=3`) whenever zarr-python 2 meets
xarray>=`XARRAY_ZARR2_CAP`, pre-releases included (it compares release
tuples). The error subclasses `ImportError` so that the hip-cargo-generated
CLIs fall back to the container under `--backend auto`, whose stack is
consistent, while `--backend native` re-raises. Since hip-cargo 0.5.0 (#61)
the wrapper catches `ImportError` only from its pre-flight and from
*importing* core; the core call itself runs outside the guard, so an error
raised inside the command propagates. The pre-flight
(`hip_cargo.utils.runner.preflight`) reads package metadata and raises when a
`[full]` requirement is missing, but an installed version the specifier
excludes only warns, and zarr-python 2 with xarray>=2026.9 satisfies every
specifier anyway, so it cannot catch this pair. Every `core/` module therefore also calls
`require_zarr_xarray_compat()` at **module scope**: that is what triggers the
fallback, and the error carries no `name`, so the wrapper's re-raise for
errors naming `meerkat_beams` does not catch it. A consequence for library
callers: with a broken stack, `import meerkat_beams.core.<cmd>` itself raises.
Within the code the guard still runs before every **xarray** zarr call and
before any download feeding one: `require_readable_zarr`, both `BeamWizard`
BDS branches (ahead of `cache.ensure_band_bds`/`ensure_group_bds`, so a cold
cache does not download inputs only to fail), and the top of
`mdv_beams_to_bds`.
Raw zarr calls (`zarr_open_group`, `zarr_create_array`, `zarr.open`) are not
guarded: they work under zarr-python 2 on any xarray, so a katbeam wizard on a
FITS image still renders there. The same xarray
release also stopped accepting the zarr-2 encoding key `compressor`; xarray
writers build that entry with `zarr_compressor_encoding()`, which spells it
`compressors` under zarr 3 and `compressor` under zarr 2.

**Rationale.** zarr 3 reads and writes v2; zarr 2 cannot read v3. Writing v2
keeps every BDS and rendered beam readable by both camps, and the existing
caches and `tests/data` zarrs are v2 already. The helper is small because only
three raw call sites exist; the codec constant (`numcodecs` Blosc) is a
valid v2 codec under both majors, so it did not change.

**Consequences.**
- Do not call zarr's array-creation API directly — use `zarr_create_array`.
  It keeps `create_dataset`'s semantics, which matter: omitting `compressor`
  gives zarr's default, `compressor=None` writes uncompressed.
- Do not read codec settings through `Array.compressor` in tests; its meaning
  differs between majors. Read the store's `.zarray` JSON.
- CI runs the main matrix on the locked zarr 3, a `latest` job that upgrades
  xarray and zarr past the lock to their newest releases, and a `zarr2` job on
  `zarr<3` with the newest `xarray<2026.9` (not the locked one). Both use
  `uv pip install --upgrade-package xarray --upgrade-package zarr` and then
  `uv pip check`: a plain `--upgrade` re-resolves the whole tree (it pulled
  python-dateutil 3, which botocore rejects), so an unrelated transitive bump
  could pass for an xarray/zarr break. Moving the
  output to v3 would be a separate, breaking decision for zarr-2 consumers.
- **This decision now has an expiry date.** zarr-python 2 users are stuck on
  xarray<2026.9 and get no xarray fixes after that. Once the remaining
  zarr-2 consumers (dask-ms users) have moved, require `zarr>=3`, delete the
  zarr-2 branches in `_zarr_major` callers and the guard, drop the `zarr2`
  job, and supersede this entry.
- Pass compressors to xarray writers through `zarr_compressor_encoding`,
  never as a literal `compressor=`/`compressors=` key.
- A new path into xarray's zarr backend must call
  `require_zarr_xarray_compat()` first, and must add a case to
  `test_every_xarray_zarr_entry_point_is_guarded`
  (`tests/test_zarr_format.py`). Do not guard raw zarr calls
  (`test_raw_zarr_render_is_not_guarded`).
- Compressed chunk bytes are not reproducible run to run even on one zarr
  version (Blosc zstd encodes the same buffer differently twice). Compare
  stores by decoded values and `.zarray` metadata, never by `diff -r`.
- Compression is Blosc alone. The `Delta(float32)` filter that used to ride
  along was dropped after #42 found it lossy on floats and NaN-propagating in
  partly-filled edge chunks (see `data-model.md`). Any new filter must be
  lossless, and `test_compressed_bds_is_lossless` /
  `test_compressed_partial_edge_chunk_round_trips` must stay green.

**Source:** `utils.py:58-169`; the module-scope guard in each of
`core/mdv_beams_to_bds.py`, `core/bds_to_xradio.py` and `core/bds_to_fits.py`;
`tests/test_zarr_format.py` (`test_cli_auto_backend_falls_back_to_container`
drops the cached core module so the wrapper's import re-runs the guard); `.github/workflows/ci.yml`
(`latest` and `zarr2` jobs); `pyproject.toml` `[full]`; xarray `whats-new.rst`
(v2026.04.0 and v2026.09.0 breaking changes).

## D19 — Frequency extrapolation is opt-in λ/D scaling within one channel

**Context.** `interpolate_beam` refuses any frequency outside the BDS `FREQ`
axis. Every MdV product stops short of its upper band edge. MS channels and BDS
planes are both labelled `856 + k·Δ` for L band. Channel centres fall in
`[856, 1712)` MHz with 1284 MHz on channel `n/2`. D23 uses the closed nominal
passband `[856, 1712]` MHz to identify a receiver. The table rounds to the nearest kHz.
Use `bw.freq_range` for the exact limits in Hz, since rounding up can put
the last frequency outside the default range.

| product | range (MHz) | spacing (MHz) | short of receiver band |
|---|---|---|---|
| legacy U / L / S0 / S4 | 544.000–1087.469 / 856.000–1711.164 / 1750.000–2624.146 / 2625.000–3499.146 | 0.531 / 0.836 / 0.854 / 0.854 | top only, < 1 channel |
| derived S1 / S2 / S3 | 1968.750–2842.896 / 2187.500–3061.646 / 2406.250–3280.396 | 0.854 | top only, < 1 channel |
| MdV-2026 L (MeerKAT, MKE) | 869.375–1698.625 | 13.375 | 1 channel each end |
| MdV-2026 S0 / S4 / MKE S3 | 1763.672–2611.328 / 2638.672–3486.328 / 2419.922–3267.578 | 13.672 | 1 channel each end |

So a group wizard (`group="MM"/"MPM"/"MPMP"`) cannot evaluate 856–869.375 or
1698.625–1712 MHz, and on legacy L the top channel of a 4k (1711.79 MHz) or 32k
(1711.97 MHz) MS fails, though a 1k MS's (1711.164) does not. Consumers that
evaluate the beam per chunk (pfb-imaging's `degrid`, `imager` and `hci`) hit
this at both band edges, deep inside their workers (issue #41).

**Decision.** `BeamWizard(freq_extrapolation="raise"|"scale",
max_freq_extrapolation=None)`. `"raise"` (default) is unchanged. Under
`"scale"` a frequency `ν` within `max_freq_extrapolation` Hz of the BDS range
is evaluated on the nearest edge plane `ν_e` with pixel offsets scaled about the
pointing centre, `xp' = x0 + (xp − x0)·ν/ν_e` (and likewise `yp`), because the
main lobe scales as λ/D. The default margin is one BDS channel spacing. Beyond
it `"scale"` still raises. One `log.warning` per wizard. `freq_range` and
`check_freqs` are public for up-front validation. `"scale"` is refused with
`beam_model="katbeam"`.

**Rationale.**
- *Constructor, not a per-call argument.* The policy is a property of how a
  consumer uses a wizard, and the warn-once state lives with it. Threading an
  argument through `interpolate_beam` and four public methods would have
  repeated it five times and changed `partition_mueller`, which D16 keeps a
  per-call function of its partition.
- *No `"clamp"`.* It is strictly less accurate than `"scale"` at the same cost
  (measurement A). On axis the two coincide, which the tests use as an oracle.
- *One channel.* Per the table, it reaches the receiver band edge on every
  product, and exactly so on the 2026 grids (869.375 − 13.375 = 856.000, hence
  1 kHz of slack on the widened bounds). A Hz/MHz mix-up is off by 10⁶ and still
  raises.
- *Ripple.* MeerKAT beams carry a ~17 MHz standing-wave ripple. It is mostly an
  on-axis gain ripple, which bandpass calibration absorbs and normalising by the
  central Jones divides out, so consumers use `nstokes`/`njones` and the
  measurements below are on those. What remains is off-axis shape variation. The
  2026 grids cannot resolve it (13.375 MHz spacing); the legacy L product at a
  16-channel distance shows its size at the 2026 margin.

**Measurements (2026-10-21).** RMS error over BDS pixels within 1° of the
pointing centre; median over predicted planes (A) or chunks (B), max in
parentheses. The max is dominated by a few outlier channels and the
top-of-band chunk (centre ≈ 1685 MHz), where every predictor is about equally
poor, so only the median is pinned (`tests/test_freq_extrapolation_integration.py`,
bounds at 1.5× these values).

*A — predicting a plane from its neighbour `d` channels away, `nstokes[I,I]`:*

| product | distance | scale | clamp | ratio |
|---|---|---|---|---|
| MdV-2026 MeerKAT L | 13.375 MHz | 2.1e-3 (4.4e-3) | 7.8e-3 (1.1e-2) | 0.27 |
| MdV-2026 MKE L | 13.375 MHz | 1.3e-3 (4.1e-3) | 7.5e-3 (1.1e-2) | 0.17 |
| legacy L | 0.836 MHz | 2.4e-4 (1.6e-2) | 5.0e-4 (1.6e-2) | 0.49 |
| legacy L | 13.375 MHz | 2.1e-3 (3.2e-2) | 7.9e-3 (3.2e-2) | 0.27 |

`njones[0,0]` behaves the same way (ratios 0.37–0.64). The leakage terms
(`nstokes[I,Q]`, `[I,V]`, `njones[0,1]`) have ratio 0.98–1.03: they do not
follow λ/D, so `"scale"` neither helps nor hurts them. At the full 2026 margin
`"scale"` leaves about 0.2% RMS on `I→I`, against about 0.8% for clamping.

*B — the beam across one degrid chunk, `nstokes[I,I]`, predicting every BDS
plane in the chunk from its centre `ν₀`:*

| product | chunk | flat `M(ν₀)` | chord | λ/D slope |
|---|---|---|---|---|
| MdV-2026 MeerKAT L | 53.5 MHz | 9.3e-3 (2.5e-2) | 1.3e-3 (2.2e-2) | 2.3e-3 (2.5e-2) |
| MdV-2026 MKE L | 53.5 MHz | 8.6e-3 (1.2e-2) | 1.0e-3 (2.5e-3) | 1.9e-3 (4.1e-3) |
| legacy L | 53.5 MHz | 9.4e-3 (2.5e-2) | 1.5e-3 (2.2e-2) | 2.7e-3 (2.4e-2) |
| legacy L | 13.375 MHz | 2.3e-3 (1.2e-2) | 7.0e-4 (8.2e-3) | 1.0e-3 (1.2e-2) |

The chord is `(M(ν_hi) − M(ν_lo))/(ν_hi − ν_lo)` over the chunk's extreme
planes, which are themselves among the scored planes (zero error there). On
the 2026 grids a 53.5 MHz chunk holds only 4 planes, 2 of them endpoints, which
flatters the chord by about √2; the legacy 53.5 MHz rows (~64 planes per chunk)
are the unbiased comparison, and the chord still wins there. The λ/D slope is `dM/dν ≈ (l·∂M/∂l + m·∂M/∂m)/ν₀`, offsets about the
pointing centre, with gradients taken on the BDS pixel grid; the operator is
radial, so it commutes with parallactic rotation and rotation-averaging. On the
leakage terms the chord still helps (about 1.5×) and the λ/D slope does not.

**Consequences.**
- Holding the beam flat across a 53.5 MHz chunk costs about 0.9% RMS on `I→I`
  within 1°. A linear term removes most of it. pfb-imaging applies one itself
  (`degrid --spectral linear`, ratt-ru/pfb-imaging#385): it predicts the apparent
  visibilities at a chunk's two end channels and interpolates between them, which
  is the chord applied to beam × model together.
  The chord does better than the λ/D slope on every product, including the
  unbiased legacy rows (1.5e-3 against 2.7e-3), and also captures the leakage
  evolution, so it is the recommended slope.
  `test_chunk_slope_error_bound` asserts chord < λ/D < flat for `I→I` on
  every product, so this recommendation is reproducible from committed code. The λ/D slope is the
  fallback when only one plane can be evaluated. This repo ships no slope
  helper: pfb is the only consumer.
- The chord needs the beam at the chunk's extreme channels, so a band-edge
  chunk needs `"scale"` (856.000 and 1711.97 MHz are within the margin).
- Scaling outward at the top edge pushes pixels near the cube boundary
  off-cube, where D2's zero applies. At under 1% on a ±2° grid this does not
  matter inside the field of view.
- In-range results are bit-identical under both policies: only out-of-range
  rows of the coordinate array are rewritten.
- `check_freqs` rejects non-finite frequencies. A NaN makes the range
  comparisons False, and with the clip that `"scale"` needs it would otherwise
  let a far out-of-range value through on either policy
  (`test_non_finite_frequency_raises`).
- D2 is the spatial counterpart: off-cube in X/Y returns 0, off-cube in
  frequency raises, or scales within the margin when asked.

**Source:** `utils.py:793-804` (constructor validation), `utils.py:867-870`
(default margin), `utils.py:1229-1259` (`freq_range`, `check_freqs`),
`utils.py:1273-1295` (scaling); `tests/test_freq_extrapolation.py`,
`tests/test_freq_extrapolation_integration.py`; issue #41.

## D20 — FITS output matches eidos's layout, with corrected CTYPEs

**Context:** Consumers that read a primary beam FITS file — DDFacet / killMS
with `Beam.Model: FITS` — get such files from `../eidos` (the
`tmolteno/eidos` fork checkout), whose `write_fits`/`write_fits_cube` define
what "compatible" means: file names
(`<prefix>_re.fits` / `<prefix>_{ij}_{re,im}.fits`), FITS axis order,
`CRPIX = centre + 1` at 0-based `n/2` (the fork's `_crpix`,
`tmolteno/eidos#2` for issue `tmolteno/eidos#1` — *not* `ratt-ru/eidos#1`,
which is an unrelated 2018 packaging PR), `CDELT = diameter / pixels`,
`TELESCOP = MeerKAT`. Adding a third output
format to this package therefore had to be compatible in everything a
consumer computes, without quietly forking the format.

**Decision:** `bds-to-fits` (`core/bds_to_fits.py`) reproduces both eidos
layouts and every geometry keyword, makes four header corrections —
`CTYPE1`/`CTYPE2` (eidos swaps the X/Y labels relative to its own `CRPIX`
on the 5-axis hypercube), the polarization `CTYPE`s (blank unless the
channel count happens to be 2 for `H`/`V` or 4 for `Mx`/`My`; we write
`H`/`V` for Jones, the IAU Stokes codes 1–4 for `stokes`/`nstokes`, and the
FITS **correlation product codes** `XX=-5`/`YY=-6`/`XY=-7`/`YX=-8` for
`mueller`/`nmueller` — the BDS's IQUV labels on those variables are only
positional names for the coherency pairs, so `II` of `nmueller` is `XX`
(`|Jxx|^2`), never Stokes I→I), `DATE`
(ISO-8601 UTC instead of local `ctime`), and `BITPIX` (float32, the BDS's
precision, instead of float64) — and takes `TELESCOP` from the BDS
`telescope` attr (falling back to `MeerKAT`) rather than hard-coding it, so
the 2026 MKE store is not mislabelled. It also adds four non-WCS provenance
cards (`ORIGIN`, `BEAMTYPE`, `ELEMNT`, `PART`). The complex-Mueller `_im`
and the gapped-`--freqs` mean-`CDELT` rule are separate deliberate
deviations, covered below. The full header table, and the diff measured
against the `../eidos` fork at identical geometry, are in `data-model.md`.

**Rationale:**

- Pixel→world is identical either way — both sky axes share `CRVAL 0` and,
  on the square grids these files use, the same `CDELT` — so correcting the
  labels costs no compatibility while fixing a header that otherwise says
  "north" about the east axis.
- One `centre0` value drives both the sampled grid and `CRPIX`, so header
  and data cannot drift apart (the class of bug `tmolteno/eidos#1` reports
  against released eidos and `tmolteno/eidos#2` fixes).
- One `centre0` rule also means our `CRPIX` deliberately sits up to 1.5 px
  from *released* ratt-ru eidos 1.1.2 (which has no `_crpix`): header and
  data agree in our files, which is the property that matters to a consumer
  placing a beam on an image.
- The file set follows `--beam-type`, not the stored dtype: `jones`,
  `njones`, `mueller`, `nmueller` always get an `_im`, `stokes`/`nstokes`
  never do. Otherwise switching BDS store would change how many files appear.
- One sampling path: `--pixels`/`--diameter` resample through the existing
  `interpolate_beam` (D1 prefilter, D2 off-cube zero) rather than growing a
  second interpolator. The exception is the common case — native grid with
  frequencies that are exact BDS channels — which copies the stored planes
  bit-identically instead of interpolating them back onto their own grid.
  The off-FOV warning evaluates the mask at each distinct `nu/nu_e` scale, so
  an out-of-band `scale` plane that leaves the cube is reported even when the
  nominal native grid is entirely inside it.
- eidos is **not** a test dependency. Parity is pinned by our own header
  and peak-vs-`CRPIX` tests (mirroring eidos's `test_fits_centre.py`), so
  the suite stays hermetic and no GPL-3.0 package enters the test group;
  the header diff can be re-derived any time by running both tools at the
  same `-p`/`-d`.

**Consequences.**

- No image and no time axis: FITS output is the intrinsic beam, never
  parallactic-angle rotated. A caller wanting apparent or time-resolved
  beams uses `bds-to-xradio`; a caller wanting rotation-averaged maps uses
  the wizard directly.
- `--freqs` is **Hz** while eidos's `-f` is MHz. Consistent with every
  other frequency input in this package, and called out because it is the
  one place the two CLIs disagree on units.
- A `--diameter` wider than the beam model fills the excess with 0 and
  warns with the model's extent — eidos's own README carries the same
  caveat about its 10° model.
- A gapped `--freqs` has no linear `CDELT`: the mean spacing is written
  with a warning, rather than eidos's first-spacing rule, which would
  misplace every plane after the gap. A *duplicate* `--freqs` value has no
  representable `CDELT` at all (0 → singular WCS), so it is rejected with a
  `ValueError` before anything is opened or written.
- The off-FOV count is against scipy's zero-fill domain (`[0, n-1]` per
  axis), not a half-pixel footprint: `map_coordinates(mode="constant")`
  zeroes anything outside it, so a footprint-based count under-reports the
  edge row/column by a half-pixel band. The counted zeros now equal the
  zeros in the data, on in-band and scaled planes alike.
- A `file://` (or any URI) `prefix` with a missing parent directory works:
  `UPath.open` does not mkdir, so `_write_fits` creates the parent explicitly
  for URIs, as the plain-path branch already did.
- The cab declares `prefix` as `str` (not `File`) plus two *implicit* File
  outputs, `{prefix}_re.fits`/`{prefix}_im.fits` (PR #46). A prefix is not a
  file: as a `File` output its value never exists on disk, so Stimela's
  `skip_if_outputs` could never succeed and downstream steps had nothing real
  to reference. Explicit `List[File]` outputs were rejected because the file
  set is dynamic — `-o8` writes neither `_re`/`_im`, `stokes`/`nstokes` no
  `_im` — and hip-cargo passes non-implicit outputs to the core function, so
  they would also have become core parameters. Implicit outputs stay out of
  the signature (core call unchanged), give skip checks and recipes the real
  file names, and carry the container-dispatch rw mount now that `prefix` is
  not path-typed (default `must_exist` means a missing output blocks a skip,
  so `stokes`/`-o8` runs re-run rather than falsely skip; pinned by
  `tests/test_cab_outputs.py`).
- Orientation versus eidos is **unverified**: the `-o8` `px`/`py` labels
  match eidos's own `-o8` CTYPEs (so existing `FITSLAxis=±px` parsets read
  them), but nobody has checked that the BDS `X` axis points the same way as
  eidos's last numpy axis, and the BDS orientation convention is itself
  still provisional (M1 open in `beam-orientation.md`). DDFacet/Cattery
  `LMVoltageBeam` reads only the eight-file layout.
- `-o8` with a non-Jones `--beam-type` raises, mirroring eidos's refusal of
  `-o8` with `--Stokes`, and a hypercube Jones request that is not the full
  2×2 raises pointing at `--output-eight`.

**Source:** `core/bds_to_fits.py` (`_target_grid`, `_freq_cdelta`,
`_sky_cards`, `_provenance_cards`, `cube_header`/`element_header`,
`sample_element`, `_exact_channel_indices`, `_outside_count`, `_write_fits`,
`_CORRELATION_CODE`), `cabs/bds_to_fits.yml` (output contract),
`tests/test_bds_to_fits.py`, `tests/test_bds_to_fits_integration.py`,
`tests/test_cab_outputs.py`;
`../eidos/eidos/util.py:51-183` (the `tmolteno/eidos` fork);
`data-model.md` (FITS output section).

## D21 — Phase centre ≠ pointing centre: evaluate at mapped coordinates, rename hard

**Context.** Issue #57 (from ratt-ru/pfb-imaging#362). An image or model grid is
measured from its tangent point, the **phase centre**. The beam is centred on, and
turns about, where the dishes point, the **pointing centre**. They differ for a model
imaged at a shifted phase centre and for mosaic fields. Until 0.3 the wizard had one
`centre`, and its keyword names (`centre=`, `field_centre=`, `set_field_centre`) did
not say which of the two they meant. pfb-imaging covered the gap two ways. Its
`degrid` required the model's tangent point to be the field centre
(`check_tangent_point`). Its `hci` reprojected a pointing-centred beam with
`reproject_interp`, which spends most of its time in astropy's pixel-to-pixel
mapping (18 s of a 28 s 3840² image, pfb-imaging#358).

**Decision.**

1. The phase→pointing geometry is written once, as two module-level functions:
   `sky_rotation_matrix` (`M = R(pointing)ᵀ R(phase)`, exactly `np.eye(3)` for equal
   centres) and `phase_to_pointing_lm` (float64, masks directions off the sky or on
   the far hemisphere).
2. The render methods (`get_rotation_averaged_beam`, `partition_mueller`,
   `get_time_freq_beam`) take `phase_centre=` and evaluate the beam directly at the
   mapped coordinates. There is no resampling step. `bds-to-xradio` gains
   `--pointing-centre`.
3. Hard rename in 0.4.0, with no deprecation aliases:
   - `centre` → `pointing_centre`, and there is a new `phase_centre` property;
   - `set_field_centre` → `set_pointing_centre`;
   - the `centre=` and `field_centre=` keywords → `pointing_centre=`.

   `attach_image` stores the image's reference direction as the phase centre.
   Since #59 the default pointing is the original field direction recorded
   by [HCI](data-model.md#hci-image-inputs), falling back to the phase centre
   for FITS and images without pointing metadata. A single pointing cannot
   represent a mosaic, so a varying direction requires an explicit choice.
4. A fast resampler for beam maps that are already stored (pfb-imaging `hci`,
   pfb-imaging#401) is a separate, later PR. It reuses (1). It uses numba only if
   numba is faster or uses less memory than a numpy version.

**Rationale.**
- *Mapped coordinates rather than reprojection.* The degrid consumers already take a
  coarse Mueller block on the model's own separable axes from `partition_mueller`
  (pfb-model-spec's `BeamTerm` + `interp_mueller`). Evaluating there is one spline
  evaluation, has no second interpolation error and needs no pfb-model-spec change.
- *The map is exact, not flat-sky.* MdV confirmed the BDS grids are feed-plane
  direction cosines in degrees (ska-sa/katbeam#5). The feed plane is the pointing's
  SIN plane turned by parallactic angle, so a sky rotation followed by `lm_to_pixel`
  composes exactly.
- *Exact identity.* With `M = I` exactly, the single-field path is untouched and
  bit-identical to 0.3, rather than "equal to round-off".
- *Hard rename.* The owner maintains both known consumers (pfb-imaging,
  pfb-model-spec) and judged a deprecation window not worth carrying. Names that say
  which centre is meant are the point of the change.

**Consequences.**
- 0.4.0 breaks every caller of the old names. pfb-imaging must bump to
  `meerkat-beams>=0.4.0` and rename, and it can then drop `check_tangent_point` by
  passing `phase_centre=`.
- On a wizard with an attached image, a per-call `pointing_centre=` now means "the
  image grid seen from that pointing". In 0.3, `centre=` moved the grid's origin.
  BDS-only wizards are unaffected.
- `OFF_SKY_DEG` (1e6 deg) is the sentinel for masked directions. Any new
  interpolation path must treat it as off-cube, as `map_coordinates` with
  `mode="constant"` does (D2).
- Neither D16 nor D2 changes: nothing is fused, and off-coverage is 0.
- `interpolate_beam` and `get_source_coordinates` take absolute positions or BDS
  pixels, so they have no `phase_centre=`.

**Source:** `src/meerkat_beams/utils.py` (`sky_rotation_matrix`,
`phase_to_pointing_lm`, `BeamWizard._phase_rotation`, `_to_pointing_frame`, the
`pointing_centre`/`phase_centre` properties), `core/bds_to_xradio.py`
(`parse_pointing_centre`), `tests/test_phase_centre.py`, `beamwizard.md` ("Phase
centre and pointing centre"), issue #57, ska-sa/katbeam#5.

## D22 — `beam_on_grid` is a numba bilinear kernel, module-level, behind a lazy import

**Context.** Second half of issue #57 (D21 is the first). Beams that already exist
as arrays have to be placed onto an image grid about a different phase centre:
pfb-imaging `hci` evaluates a field-centred map once, and pfb-imaging#401 wants to
store a small beam per partition and place it every major cycle. pfb-imaging did
this with `reproject_interp`, which spent 18 s of a 28 s 3840² image mapping
pixels through astropy (pfb-imaging#358). The map is the closed-form rotation of
D21, so the work is one 3×3 matvec, one sqrt and a bilinear gather per pixel. The
user's rule for the kernel was set before any numbers came in: use numba only if
it is faster or uses less memory than numpy.

**Decision.** `utils.beam_on_grid(beam, l_beam, m_beam, pointing_centre,
phase_centre, l_out, m_out, out=None, nthreads=1)` is a plain module-level
function over numba kernels in `_resample.py`, imported only inside the call.
There are two kernels over one inlined row function:
- `nthreads=1` runs a plain `nogil` kernel;
- `nthreads > 1` runs a `parallel=True` kernel under a process-wide lock. numba joins the
`[full]` extra. The interpolation is bilinear. A pixel is 0 when it is off the
sky, on the far hemisphere, or when its fractional index leaves `[0, n − 1]`.

**Rationale.** Benchmark: 4 float32 planes, a 256² stored beam, 0.8° offset, best
of 3 warm runs, one process per configuration so that peak RSS is clean.

| grid | threads | numpy (row-blocked) | numba | numpy extra RSS | numba extra RSS |
|---|---|---|---|---|---|
| 3840² | 1 | 1.10 s | 0.15 s | 260 MB | 305 MB |
| 3840² | 8 | 0.37 s | 0.038 s | 509 MB | 287 MB |
| 8748² | 1 | 5.91 s | 0.81 s | 1248 MB | 1229 MB |
| 8748² | 8 | 2.22 s | 0.20 s | 1809 MB | 1230 MB |
| 8748² complex64 | 8 | 3.26 s | 0.33 s | 3102 MB | 2414 MB |

The output buffer alone is 225, 1168 and 2335 MB.
- **Speed.** numba is 7–11× faster in every configuration.
- **Memory.** numba never holds more than the output, apart from its compiler
  loading on the first call. Threaded numpy adds 300–700 MB of block
  temporaries.
- **First-call cost.** A cold compile takes ~0.7 s per dtype, and a cached load
  ~0.2 s.

numba already sits in the dependency trees of the packages that call this
(pfb-imaging, QuartiCal), and 0.68 supports the locked numpy 2.4, Python 3.14 and
arm64. CI's `latest` job moves only xarray and zarr, so numba's numpy cap does not
bite there.
- *Module-level, not a method.* It needs no wizard state. A caller holding stored
  arrays should not have to open a BDS.
- *Lazy import.* `import meerkat_beams.utils` stays free of numba and LLVM, so a
  wizard user who never resamples pays nothing.
- *Bilinear only.* The error is measured, not assumed: ≈ `(h/(λ/D))²` of peak at
  both 1284 and 1700 MHz. That is the rule pfb-imaging's `beam_grid` already
  sizes its axis by (table in `beamwizard.md`). A caller that needs more accuracy stores
  a denser map or uses the exact path of D21. A cubic gather would cost 16 taps
  per pixel instead of 4, and would bring back the prefilter questions of D1.

**Consequences.**
- One kernel serves both the identity case and the rotated case, which removes
  the two-code-path orientation risk (pfb-imaging#355).
- The study showed that "the native BDS grid needs no oversampling" (the #57
  issue comment) is wrong at the 0.4% level. The stored step is a budget
  decision for the caller.
- **Concurrency is part of the contract.** Callers sit in dask workers and
  thread pools. numba's `workqueue` threading layer (the fallback without TBB
  or OpenMP, and what our `python:3.11-slim` container gets) aborts the whole
  process when two Python threads launch parallel regions at once. That
  happened even at `nthreads=1` while every call went through `parallel=True`.
  It was caught in review before merge, and is now pinned by a subprocess test
  under `workqueue` and checked in the built image. The cost of the lock is
  that concurrent *threaded* calls queue. The default serial path never takes
  the lock.
- The serial kernel loses `parallel=True`'s optimisation passes, so the row
  function hoists its loop invariants by hand: 0.86 s serial at 8748², against
  0.81 s for the parallel kernel at one thread.
- `numba.set_num_threads` is thread-local, and is set and restored inside the
  lock. `nthreads` is clamped to `NUMBA_NUM_THREADS`.
- The kernel's on-disk cache lives in the package's `__pycache__`. Where that is
  read-only, as in some containers, numba falls back to its user cache
  directory.

**Source:** `src/meerkat_beams/utils.py` (`beam_on_grid`),
`src/meerkat_beams/_resample.py`, `tests/test_beam_on_grid.py`
(`test_concurrent_callers_do_not_abort`),
`scripts/beam_on_grid_accuracy.py`, `pyproject.toml` (`[full]`), issue #57.

## D23 — Band identification lives here, from nominal passbands

**Context.** ratt-ru/pfb-imaging#449 added `--beam-model auto`, which picks the beam
for each spectral window. Its first version kept the MeerKAT passbands and
the matching rules in pfb-imaging. It split the bands into those with a beam
(U, L, S0, S4) and S1–S3, which it refused. #75 published S1–S3 beams, so that
copy was stale before it merged. D6 already warned that band names
special-cased outside this package drift from the registry.

**Decision.** `meerkat_beams.bands` holds `BAND_FREQ_RANGES_HZ`, the nominal
receiver passband of every band in `cache.SUPPORTED_BANDS`, and
`identify_band(lo_hz, hi_hz, *, labels=(), edge_widths=(0, 0))`. The caller
passes the extent of the whole spectral window, its receiver labels and the
widths of its two edge channels. The function returns one band or raises
`ValueError`:
- a band wins when its closed passband contains the window;
- a single string counts as one label, so `"S2-band"` names S2 and the
  letters in `"unknown"` or `"cal"` cannot select U or L.
- labels are normalised by `normalise_band_label` (case, a `-band` suffix,
  `UHF` → `U`); labels that name no band, such as `spw0`, are ignored;
  two different named bands conflict;
- a label selects among overlapping bands but must contain the window;
- when no band, or not the labelled one, contains the window, each edge may
  move inwards by its own channel's absolute width; a non-finite width allows
  nothing;
- several candidates and no label is ambiguous.

The S-band passbands are the five tunings, 875 MHz wide from 1750 MHz in
218.75 MHz steps. The sources are SARAO's MeerKAT instrument table and
Table A1 of the S-band paper, as cited by ratt-ru/pfb-imaging#449.

**Rationale.**
- *Passband, not product range.* A beam product's frequency grid stops up to
  one channel short of its band (D19) and the MdV-2026 grids stop further in.
  Matching on the product grid would reject full-band windows. Identification
  uses the receiver passband; `BeamWizard.check_freqs` then checks the
  frequencies actually used against the product.
- *Plain numbers in, no Measurement Set.* Reading the window, its labels and
  its channel widths is the caller's job, which differs between MSv2 and MSv4.
  The function takes floats and strings, so the S-band overlaps are unit
  tested here without data.
- *Standard library only.* The lightweight install can import the module.
- *Whole window.* A frequency selection can fall inside the U/L overlap or
  the S-band overlaps. Only the full window identifies the tuning.

**Consequences.**
- A new band needs an entry in both `BAND_GDRIVE_IDS` and
  `BAND_FREQ_RANGES_HZ`; `test_every_supported_band_has_a_passband_and_no_other`
  enforces it.
- A narrow, unlabelled window between 2406.25 and 2625 MHz fits S0–S3 and
  raises. The caller must supply a label or an explicit band.
- A plain `S` label names no single tuning and is ignored.

**Source:** `bands.py`; `tests/test_bands.py`.
