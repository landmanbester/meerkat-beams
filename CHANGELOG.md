# Changelog

All notable changes to meerkat-beams are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0rc3] - 2026-12-15

### Added

- **bands**: Add nominal passbands and identify_band
- **cache**: Add separate S1, S2 and S3 mean beams

### CI

- Limit Dependabot to security updates, run the locked ruff in pre-commit

### Dependencies

- Require hip-cargo>=0.5.0
- Bump the Dockerfile's uv stage to 0.13.10

### Documentation

- Describe repaired S-band channels and the S0 and S4 cache refresh
- Clarify single receiver labels and qualify cross-repository links
- Record band identification as D23
- Give exact S-band endpoints and record the splice check
- Document S1–S3 frequency grids and repaired channels
- **wiki**: Correct the receptor-swap rule for IAU-relabelled data
- **wiki**: Record the flip_y default revert
- The cross-hand-phase ambiguity is phi versus phi + pi
- Add PrepKAT's feed flip to the orientation data-frame checklist
- Fold the MdV holography papers and EVLA Memo 219 into the wiki
- Record the build: changelog group in D10
- Record the hip-cargo 0.5.0 floor and the changelog template
- Name the command each pre-commit hook runs

### Fixed

- **cache**: Refresh S0 and S4 inputs and beams after the channel repair
- **bands**: Treat a single receiver string as one label
- Revert the flip_y default to False

### Miscellaneous

- Ignore per-developer agent setup
- Make AGENTS.md the canonical agent guide
- Group build: commits under Build in the changelog
- Adopt hip-cargo 0.5.0's changelog template

### Testing

- Check the repaired S-band join against Suricat HH


## [0.4.0rc2] - 2026-11-30

### Build

- Drop the <3.14 cap on requires-python
- Say uv needs --prerelease=allow for the hip-cargo rc floor

### CI

- Bracket the test matrix at 3.11 and 3.14, arm64 on 3.14

### Documentation

- Record Python 3.14 support and the uncapped requires-python
- Uv installs the 0.4.0rc1 release only with pre-releases enabled


## [0.4.0rc1] - 2026-11-30

### Added

- Take pointing_centre per call in get_time_variable_beamgain
- Flip the beam patterns vertically by default (flip_y)
- Place stored beam maps on a phase-centre grid with beam_on_grid
- **BREAKING:** Name the pointing and phase centres and map between them
- Add bds-to-fits command writing eidos-compatible FITS beam cubes

### Build

- Mark every [full] requirement python_version >= '3.11'
- Install the container from uv.lock and let Dependabot track uv

### CI

- Build the container natively per architecture and merge the manifest
- Run CI on pull requests only and bracket the test matrix
- Add an arm64 test job and publish a multi-arch container
- Publish containers on merge to main, tags and manual runs only
- Bump astral-sh/setup-uv
- Bump astral-sh/setup-uv
- Build but do not push the container image for fork PRs

### Changed

- Reduce cabs/__init__.py to a docstring
- Regenerate cli/ with the hip-cargo 0.5.0 generator
- Give the parallactic-rotation kernel one owner in BeamWizard
- Sweep dead code and redundant tests
- **BREAKING:** Remove the deprecated download-mdv-beams and mdv-to-xradio commands

### Dependencies

- Require hip-cargo>=0.5.0rc2 from PyPI and drop the git pin
- Move the hip-cargo pin to main after #136 and regenerate cli/
- Pin hip-cargo to git main for the 0.5.0 templates

### Documentation

- Record hip-cargo 0.5.0rc2 from PyPI and the 3.11+ [full] markers
- **wiki**: Record flip_y in get_source_coordinates
- **wiki**: Record the hip-cargo pin move past #136
- Record the hip-cargo 0.5.0 conformance (#61)
- **wiki**: Record the per-call pointing centre for source gains
- **wiki**: Record the interim flip_y default ([#62](https://github.com/landmanbester/meerkat-beams/pull/62))
- Wiki for the Greptile fixes on #60
- Re-stamp the wiki at the merge of the #58 review fixes
- Beam_on_grid concurrency contract and the (h/(lambda/D))^2 error rule
- Beam_on_grid in the wiki (D22, accuracy table) and README
- Wiki for the Greptile fixes on #58
- Re-stamp the wiki at the pointing-centre parser fix
- Phase centre vs pointing centre in the wiki, glossary and README
- Re-stamp the wiki at the merge of the floor and arm changes
- Record the xarray 2025.8 floor in D18
- Record the arm64 job and multi-arch image in D10
- Note the upsample-order test in the wiki
- Correct the rotation-kernel wiki section after review
- Document the rotation kernel in the wiki
- Update the wiki for the removed commands and the sweep
- Trim the agent files and add a domain glossary
- Record the merge-only container publishing and the image-tag rule
- Record the bds-to-fits PR #46 review fixes in the wiki
- Record the fork-PR container rule in D10
- Restamp the wiki at the main merge
- Record the #44 review fixes in D18 and repair wiki citations
- Document the xarray<2026.9 requirement for zarr-python 2 and restamp the wiki
- Record bds-to-fits review fixes and restamp the wiki
- Wiki for the eidos-compatible FITS output (bds-to-fits)

### Fixed

- Apply flip_y in get_source_coordinates as the renders do
- Beam_on_grid keeps edge samples, accepts float32 axes and out=beam
- Keep beam_on_grid safe for concurrent callers under numba's workqueue
- Refuse mixed-unit pointing centres; label xradio grids with their phase centre
- Refuse unitless sexagesimal pointing centres and map phase per chunk
- **deps**: Raise the xarray floor to 2025.8 for pandas 3
- Declare bds-to-fits prefix as str with implicit file outputs (PR #46)
- Correct bds-to-fits review findings (PR #46)
- Make the zarr/xarray guard an ImportError and tighten where it fires
- Guard zarr-python 2 against xarray>=2026.9 and track the newest xarray in CI
- Harden bds-to-fits frequency and off-FOV handling

### Miscellaneous

- Render a commit's first line in the template, not via a preprocessor
- Install the commit-msg hook by default and lock the hook tools
- Add docs/beam_orientation_diagram.pdf to gitignore
- Add the beam_on_grid stored-grid accuracy study script
- Mark breaking commits in the generated changelog
- Scaffold agent-skills config (issue tracker, triage labels, domain docs)
- Merge main (#45, zarr-python 2 / xarray 2026.9 guard) into feat/bds-to-fits

### Testing

- Adopt the hip-cargo 0.5.0rc2 round-trip template
- Adopt hip-cargo's round-trip and pre-commit template tests
- Pin the bilinear order of the pixel-stepping upsample
- Pin the sky-to-beam transform and the parallactic angle


## [0.3.0] - 2026-10-25

### Added

- Evaluate out-of-range frequencies by lambda/D scaling of the edge plane
- Add freq_extrapolation policy, freq_range and check_freqs to BeamWizard

### CI

- Bump astral-sh/setup-uv

### Documentation

- README review for release; document lossless compression, native CLI paths and the npz deprecation
- Point README at suricat-beams+MdV paper etc.
- Document manual data tests, their resources, and the offline IERS guard
- D19 points the linear term at pfb-imaging's --spectral linear
- D19 chord bias note, B-table maxima, non-finite frequency guard
- D19 frequency extrapolation policy and BeamWizard freq guard

### Fixed

- Accept the CLI's UPath arguments natively; deprecate the raw-npz commands
- Drop the lossy Delta filter from compressed zarr writes
- Reject non-finite frequencies in check_freqs; pin the chord in the chunk measurement

### Testing

- Skip IERS downloads under MBEAMS_OFFLINE so CI does not stall on dead IERS mirrors
- Bound lambda/D extrapolation and in-chunk beam error on the real L-band products
- Pin freq_extrapolation through the public BeamWizard entry points


## [0.2.0] - 2026-10-18

### Build

- Drop the Dockerfile git layer left over from the hip-cargo git pin

### CI

- Run the test suite against zarr-python 2

### Changed

- Thread and merge angles in get_rotation_averaged_beam (#39)

### Dependencies

- Unpin zarr, writing zarr v2 under zarr-python 2 or 3
- Drop dask-ms from the [full] extra

### Documentation

- List the speed options in the wiki index and re-stamp at 9f91975
- Record the hardened speed options, fix stale citations, re-stamp
- Record the rotation-averaging speed options and re-stamp the wiki
- Record the zarr unpin review fixes and re-stamp the wiki
- Record the zarr unpin and re-stamp the wiki
- Re-stamp beam-orientation at the ms_io TaQL fix
- Stamp wiki at the dask-ms removal
- Re-point stale wiki line citations and fix stamps after review
- Stamp design-decisions at the Dockerfile change and settle D8-D10
- Record #13/#21 closures and correct D8's stale #16 status

### Fixed

- Harden the rotation-averaging speed options (#40 review)
- Address review of the zarr unpin
- Select MS rows in NumPy instead of TaQL in ms_io

### Testing

- Mark the merge-to-mean-angle test unit, not its helper


## [0.1.0] - 2026-10-06

### Added

- Validate partition_mueller arguments with actionable messages
- Add BeamWizard.partition_mueller for per-partition Mueller blocks
- Let get_rotation_averaged_beam take an explicit pointing centre
- Add group= selector to BeamWizard for MM/MPM/MPMP baseline groups
- Assemble baseline-group beam datasets from two single-telescope BDSs
- **bds**: Carry telescope and provenance attrs from the input zarr
- **cache**: Key the beam cache on product names and add ensure_group_bds
- Add jones_to_mueller_cross for mixed-antenna baselines
- Add full azimuthal averaging to get_rotation_averaged_beam
- Add a beam_model option to BeamWizard
- Synthesize a BDS-shaped dataset from katbeam beams
- Add katbeam band mapping, model validation and grid geometry
- **scripts**: Add plots and CLI entry point to compare_katbeam
- **scripts**: Add orientation sweep and metrics assembly to compare_katbeam
- **scripts**: Load BDS products and evaluate katbeam in compare_katbeam
- **scripts**: Add frequency selection and residual stats to compare_katbeam
- **scripts**: Add geometry and shape helpers to compare_katbeam
- **scripts**: Add compare_katbeam skeleton and band-to-model map

### Build

- Upgrade hip-cargo >= 0.4.0

### CI

- Bump astral-sh/setup-uv
- Bump astral-sh/setup-uv in the github-actions group

### Changed

- Extract Jones to Stokes helpers into utils

### Dependencies

- Update uv-build requirement
- Add katbeam and dask to the full extra

### Documentation

- Fix the wiki stamping rule at the source, in CLAUDE.md
- Stamp the wiki pages at the commit their claims were checked against
- Document partition_mueller and the centre= override
- Record the post-review group fixes
- Document MeerKAT+ beams and MM/MPM/MPMP baseline groups
- **wiki**: Document the katbeam beam model and azimuthal averaging
- Ignore generated outputs/ and correct the uv sync incantation
- **wiki**: Record katbeam comparison findings and orientation probe

### Fixed

- Make the partition_mueller fixtures discriminating after review
- Harden group channel alignment and cache staging after review
- Pin the p=MeerKAT group contract and guard ambiguous channel matches
- **scripts**: Commit the plot_tag helper that f452ba1 left behind
- Normalise katbeam beams on axis and validate the frequency axis
- Reject non-positive geometry and halve block memory
- **scripts**: Re-register mirrors in compare_katbeam orientation sweep

### Testing

- Pin partition_mueller dtypes for the MM/MPM/MPMP groups
- Verify baseline groups against the real MKE and MdV-2026 beams
- Give three vacuous tests teeth, and bound block memory


## [0.0.1] - 2026-07-27

### Added

- Add BAND_INPUT_ZARR mapping to conftest for regression tests
- Port tests as pytest with skip markers
- Update CLI wrappers and add scientific dependencies
- Port core modules from suricat-beams

### Fixed

- Repair update-cabs workflow token and cab generation
- Skip antenna selection for zarr input in mdv_beams_to_bds

### Miscellaneous

- Remove scaffold onboard artifacts, update README
- Initial project scaffold

### Other

- PEP 440 versioning + git-cliff changelog (repairs tbump) ([#24](https://github.com/landmanbester/meerkat-beams/pull/24))
- Hip-cargo transition + beam-orientation validation (dev001 → main) ([#8](https://github.com/landmanbester/meerkat-beams/pull/8))

### Testing

- Test against suricat outputs. skip cab generation in pre-commits for time being
- Add parametrized BDS regression tests for mdv_beams_to_bds


[0.4.0rc3]: https://github.com/landmanbester/meerkat-beams/compare/v0.4.0rc2...v0.4.0rc3
[0.4.0rc2]: https://github.com/landmanbester/meerkat-beams/compare/v0.4.0rc1...v0.4.0rc2
[0.4.0rc1]: https://github.com/landmanbester/meerkat-beams/compare/v0.3.0...v0.4.0rc1
[0.3.0]: https://github.com/landmanbester/meerkat-beams/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/landmanbester/meerkat-beams/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/landmanbester/meerkat-beams/compare/v0.0.1...v0.1.0
[0.0.1]: https://github.com/landmanbester/meerkat-beams/releases/tag/v0.0.1

