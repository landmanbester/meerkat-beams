# meerkat-beams

This is a port of [suricat-beams](https://github.com/ratt-ru/suricat-beams) to the [hip-cargo](https://github.com/landmanbester/hip-cargo) format.

MeerKAT primary-beam modelling based on the holographic beam models of [M. de Villiers](https://doi.org/10.48479/wdb0-h061) (see [paper](https://ui.adsabs.harvard.edu/abs/2023AJ....165...78D/abstract)). Only the array mean beam is currently exposed.

## Installation

```bash
pip install meerkat-beams[full]
```

The `[full]` extra pulls in the scientific stack (`xarray`, `zarr`, `numcodecs`, `astropy`, `scipy`, `numpy`, `matplotlib`, `dask`, `gdown`, `requests`, `katbeam` for the analytic beam model, plus `hip-cargo[s3]` for `s3://` paths). Use plain `meerkat-beams` only if you need the CLI metadata for Stimela without running the implementations locally. Every store the package writes is zarr format 2, whether zarr-python 2 or 3 is installed, so its output stays readable by either. zarr-python 2 needs `xarray<2026.9`: xarray 2026.9 removed its zarr-python 2 support, so with zarr 2 install `meerkat-beams[full]` together with `"zarr<3" "xarray<2026.9"`; meerkat-beams raises an error naming this pin if it finds the incompatible pair.

### Python support

| Python | Support |
|---|---|
| 3.11 and newer | Full: `[full]` scientific stack, tested in CI on 3.11 and 3.14 |
| 3.10 | Lightweight only: base install (CLI + hip-cargo container dispatch via `--backend docker/podman/...`). The `[full]` stack is neither tested nor supported on 3.10, and `[full]` installs nothing extra there. |

On 3.10 the base install lets you run every `mbeams` command by dispatching the actual computation to the container image — nothing scientific runs natively. CI pins this with a dedicated lightweight-install job; the test matrix itself starts at 3.11 (do not add 3.10 to it).

## Quick start

`BeamWizard` is the main entry point. Give it a MeerKAT band code and the mean-beam zarr for that band is downloaded from Google Drive on first use, converted to a beam dataset (BDS), and cached locally:

```python
import numpy as np
import astropy.units as u
from astropy.time import Time
from meerkat_beams.utils import BeamWizard

bw = BeamWizard(band="L", image_name="my_image.fits")
src = bw.pointing_centre.directional_offset_by(45 * u.deg, 0.5 * u.deg)  # a source 0.5 deg from the pointing centre
times = Time("2024-01-01T18:00:00") + np.linspace(0, 8, 33) * u.hour
gain = bw.get_time_variable_beamgain(src, times=times, freq=np.array([1.0e9, 1.4e9]))
# gain.shape == (2, 33): centre-normalised Stokes I beam per frequency and time
```

The image supplies the phase centre (its reference direction) and the l/m grid.

- **A FITS image** carries no time axis, so pass `times=` to every method that tracks the parallactic angle, as above. Without it they raise.
- **A pfb-imaging `hci` zarr cube** supplies times in both the legacy (`fits_header`, `TIME`) and XRadio 0.0.2 (`coordinate_system_info`, `time`) layouts. You can omit `times=`.

For a rephased HCI cube, the beam follows the original field direction stored in `orig_phase_dir_ra` and `orig_phase_dir_dec`. The image grid stays at the phase centre. FITS images and cubes without these variables use the phase centre for both. You can override the pointing with `set_pointing_centre`, a per-call `pointing_centre=`, or `--pointing-centre` on the CLI. If the pointing varies over time, supply it separately for each time range with a single pointing. The CLI applies one pointing to the whole cube.

The image is optional. Without one, pass the pointing centre and times explicitly (`set_pointing_centre`, or `pointing_centre=` and `times=` on the methods that take them). When the image or model grid's phase centre is not the pointing centre, pass `phase_centre=` as well (or `pointing_centre=` to a wizard with an attached image, whose reference direction is the phase centre). Frequencies default to every BDS channel.

Supported bands are `U`, `L`, `S0`, `S1`, `S2`, `S3` and `S4`. To use a BDS you built yourself, pass `bds_name=` instead of `band=`.

Each S sub-band has its own download. For example, `BeamWizard(band="S2")` fetches only the S2 array mean. All five use the repaired array averages from [ratt-ru/suricat-beams#30](https://github.com/ratt-ru/suricat-beams/issues/30). The Suricat team repaired 41 channels around 2625 MHz before combining S0 and S4 to produce S1–S3. They also replaced the first S0 beam plane with a copy of the second.

| Band | First channel (MHz) | Last channel (MHz) |
|---|---:|---:|
| S0 | 1750.00 | 2624.1455078125 |
| S1 | 1968.75 | 2842.8955078125 |
| S2 | 2187.50 | 3061.6455078125 |
| S3 | 2406.25 | 3280.3955078125 |
| S4 | 2625.00 | 3499.1455078125 |

Use `bw.freq_range` for the exact limits in Hz. With the default frequency policy, rounding the last channel up puts it outside the allowed range.

`meerkat_beams.bands` names the band an observation used, so a pipeline can pick the beam from the data. `BAND_FREQ_RANGES_HZ` holds each band's nominal receiver passband. `identify_band(lo_hz, hi_hz, labels=..., edge_widths=...)` takes the lowest and highest channel frequencies of the whole spectral window. It returns the one band whose passband contains them. Receiver labels such as `UHF` or `S2-band` resolve windows in the overlap of two bands. Each edge channel's width allows for a regrid that moved it just outside its band. Ambiguous, conflicting or out-of-band input raises `ValueError`. The module uses only the standard library, so the lightweight install can import it. The passband is not the evaluable range of a beam product: check frequencies against `bw.freq_range` or `bw.check_freqs`.

```python
from meerkat_beams.bands import identify_band

identify_band(1968.75e6, 2842.9e6)               # "S1"
identify_band(2500e6, 2500e6, labels="S2-band")  # "S2"
identify_band(950e6, 1000e6, labels=["UHF"])     # "U" (without the label, U and L both fit)
```

### What else the wizard does

- `get_rotation_averaged_beam`: the beam averaged over the observation's parallactic angles, or over a full turn with `average="azimuth"`.
- `partition_mueller`: the rotation-averaged Stokes-basis Mueller block for one data partition, for imagers and calibrators that apply the full polarised beam.
- `get_time_freq_beam`: render a full `(time, frequency, polarization, l, m)` xradio zarr; `bds-to-xradio` wraps it together with the module-level `enrich_bds_xradio`.
- `phase_centre=` on the render methods, and `pointing_centre=` / `set_pointing_centre`: beams for an image or model whose phase centre is not where the dishes pointed.
- `beam_on_grid` (module-level): place beam maps you already hold, centred on the pointing, onto an image grid about a phase centre. It is fast (numba, bilinear); the wiki tabulates how dense the stored map must be for a given error.
- `beam_model="katbeam"`: the analytic katbeam model instead of the MdV holographic beams. Nothing is downloaded.
- `group="MM" | "MPM" | "MPMP"` (L band only): the baseline-group beams for a mixed MeerKAT / MeerKAT+ array, built from the 2026 MdV MeerKAT and MeerKAT+ products. These are not on the download mirrors yet, so stage them first with `scripts/stage_group_cache.py`.
- `freq_extrapolation="scale"`: evaluate frequencies up to one BDS channel past the BDS range by scaling the edge plane with λ/D, so data out to the receiver band edges can be modelled. `freq_range` and `check_freqs` let you validate frequencies up front. The default, `"raise"`, refuses anything outside the BDS range.

[`docs/wiki/beamwizard.md`](docs/wiki/beamwizard.md) documents every method, and [`docs/wiki/data-model.md`](docs/wiki/data-model.md) the BDS and xradio schemas.

### Cache layout

```
$MBEAMS_CACHE_DIR/  (or $XDG_CACHE_HOME/meerkat-beams, or ~/.cache/meerkat-beams)
├── inputs/<product>.zarr/      # downloaded (or staged) mean-beam zarr
└── bds/<product>.bds.zarr/     # BDS built from it locally, Blosc-compressed
```

`<product>` is `MeerKAT_<BAND>` for the band codes, and `MeerKAT_L_mdv2026` or `MKE_L` for the 2026 products behind `group=`. The repaired S0 and S4 inputs and BDSs use `MeerKAT_S0_v2` and `MeerKAT_S4_v2` so the first request after upgrading bypasses any older copies. Later constructions reuse the cached BDS, so to warm a band ahead of time, construct a wizard once.

**Concurrency:** the first-time download is not locked. Warm each band from a single process before fanning out.

**Upgrading from 0.2.0 or earlier:** those releases compressed the cached BDS with a lossy filter that also wrote NaNs into the MdV-2026 products. Delete `bds/` from the cache once, and it is rebuilt on next use.

## CLI

The `mbeams` command wraps each stage of the pipeline. The CLI is generated by [`hip-cargo`](https://github.com/landmanbester/hip-cargo). With the default `--backend auto`, each command runs natively and falls back to the container image only when the scientific stack is not installed, for example on a base install. Pass `--backend apptainer|singularity|docker|podman` to choose the container runtime explicitly.

```bash
# Convert a mean-beam zarr (or a raw MdV .npz) to a BDS
mbeams mdv-beams-to-bds --mdv-beams MeerKAT_L.zarr --bds MeerKAT_L.bds.zarr --compress

# Render a BDS to an xradio-compatible zarr along an image cube's WCS and time axis
mbeams bds-to-xradio --bds-path MeerKAT_L.bds.zarr --image-path image_cube.zarr --output beam_xradio.zarr

# Write eidos-compatible FITS beam cubes on the BDS's own grid
mbeams bds-to-fits --bds-path MeerKAT_L.bds.zarr --prefix beam_l

# ... resampled onto eidos's -p/-d geometry, one file pair per Jones element (eidos -o8)
mbeams bds-to-fits --bds-path MeerKAT_L.bds.zarr --prefix beam_l8 --pixels 256 --diameter 10 --output-eight
```

`bds-to-xradio` needs a zarr image cube with a time axis. A FITS image supplies no times. `bds-to-fits` needs no image at all: it writes the beam as `<prefix>_re.fits`/`<prefix>_im.fits` (plus `<prefix>_{ij}_{re,im}.fits` with `--output-eight`) in the layout `eidos` produces, so DDFacet/killMS-style `Beam.Model: FITS` consumers read either interchangeably. `--pixels`/`--diameter` resample the grid, `--beam-type` picks the BDS variable (`njones` by default), `--freqs` (Hz) or `--num-freq` select channels, and `--freq-extrapolation scale` reaches up to one BDS channel past the band edge. The header contract, and the four header corrections relative to eidos, are in [`docs/wiki/data-model.md`](docs/wiki/data-model.md). Each command accepts `--help`.

## Development

```bash
uv sync --group dev --group test --extra full   # always pass --extra full: without it uv removes the scientific stack
uv run pre-commit install                       # wires both the pre-commit and commit-msg hooks
uv run ruff check . && uv run ruff format --check .
MBEAMS_OFFLINE=1 uv run pytest                  # what CI runs: hermetic, ~20 s
uv run pytest                                   # online: L-band cache warm-up and live IERS tables
bash scripts/genfuncs.sh                        # regenerate cli/*.py from cabs/*.yml
```

`AGENTS.md` and the wiki under `docs/wiki/` hold the full architecture, conventions and test layout.

### CLI and cab generation

`src/meerkat_beams/cli/*.py` and `src/meerkat_beams/cabs/*.yml` are generated by [`hip-cargo`](https://github.com/landmanbester/hip-cargo), not written by hand. The `generate-cabs` pre-commit hook regenerates the cabs from the CLI on every commit (re-stage and commit again if it changes them), `scripts/genfuncs.sh` goes the other way, and `tests/test_roundtrip.py` fails if the two drift apart. Edit the plain-Python implementations in `core/` freely. See the [hip-cargo README](https://github.com/landmanbester/hip-cargo#readme) for the decorators, the generators and how native-then-container dispatch works.

### Tests

There are three tiers.

**CI** runs on pull requests and a twice-weekly cron. It runs `MBEAMS_OFFLINE=1 uv run pytest` on Python 3.11 and 3.14 (x86-64, plus one arm64 job on 3.14), on the newest xarray and zarr releases, on xarray at its declared floor, and on zarr-python 2 with the newest `xarray<2026.9`. `MBEAMS_OFFLINE=1` makes the run hermetic:

- it skips the L-band cache warm-up in `tests/conftest.py`, so tests that need real beams skip;
- it stops astropy downloading IERS Earth-orientation tables and uses the copy bundled with astropy, which is ample for parallactic angles. Without this, a failed download is retried by every test that computes a parallactic angle, at 30–75 s each, so an IERS outage stretches a one-minute CI run to hours.

**Online local runs** (`uv run pytest` without `MBEAMS_OFFLINE`) download the L-band input (~420 MB) from Google Drive and convert it into the cache on first use, and astropy uses live IERS tables. If the IERS servers are down the run stalls as described above; set `MBEAMS_OFFLINE=1` to fall back to the bundled table.

**Manual data tests** need beam products that are not public or are too big for CI, and skip silently unless their environment variables are set. Run them before a release, or when you touch the code they cover:

| tests | environment variables | data | cost (measured locally) |
|---|---|---|---|
| `test_mdv_beams_to_bds.py`: convert the legacy U and L inputs and compare against reference BDSs | `MBEAMS_REFERENCE_BDS_U`, `MBEAMS_REFERENCE_BDS_L` | Reference BDSs (5.4 GB each; not published, ask the maintainer). The inputs must already be in the cache: L is fetched by the warm-up, U by `meerkat_beams.cache.ensure_band_bds("U")`. | ~80 s, **~27 GB peak RAM**, ~5.4 GB scratch per band in `$TMPDIR` |
| `test_beam_consistency.py`, `test_rendered_beam.py`: time-variable gain vs rotation-averaged beam vs rendered zarr | `MBEAMS_BDS_PATH`, `MBEAMS_IMAGE_PATH` | Legacy L BDS and a single-pointing pfb-imaging `hci` zarr cube in either layout. A FITS image does not work: it has no time axis. | ~20 s, ~2 GB |
| `test_freq_extrapolation_integration.py`: λ/D extrapolation and in-chunk error bounds (D19) | `MBEAMS_BDS_PATH`, `MBEAMS_MK2026_BDS_PATH`, `MBEAMS_MKE_BDS_PATH` | Legacy L BDS, plus MdV-2026 MeerKAT and MeerKAT+ L BDSs (see below) | ~60 s, ~1 GB |
| `test_bds_to_fits_integration.py`: render the real L BDS to FITS and compare the planes against the stored ones | `MBEAMS_BDS_PATH` | Legacy L BDS | a few seconds, <100 MB |
| `test_group_integration.py`: baseline-group assembly on the real 2026 beams | `MBEAMS_MK2026_BDS_PATH`, `MBEAMS_MKE_BDS_PATH` | MdV-2026 MeerKAT and MeerKAT+ L BDSs | a few seconds |

`test_spliced_s_band_inputs` in `tests/test_mdv_beams_to_bds.py` runs when the S1, S2 and S3 input zarrs are in the cache. It checks the channel grids and compares all 41 repaired planes across the three bands without requiring reference BDSs. `test_repaired_s_band_edge` compares each cached S0 or S4 edge with S2 at the same frequencies and checks the first S0 plane against its neighbour.

The MdV-2026 products are not on the download mirrors yet. Stage their mean-beam zarrs with `scripts/stage_group_cache.py`, then construct `BeamWizard(band="L", group="MPM")` once (or call `mdv_beams_to_bds` directly) to build `<cache>/bds/MeerKAT_L_mdv2026.bds.zarr` and `<cache>/bds/MKE_L.bds.zarr`.

The conversion and rendering tests write multi-GB stores through `tempfile`, so point `TMPDIR` at a disk with room if `/tmp` is small or RAM-backed. A full manual run looks like:

```bash
export TMPDIR=/path/with/space
export MBEAMS_REFERENCE_BDS_U=/path/to/meerkat_U.bds MBEAMS_REFERENCE_BDS_L=/path/to/meerkat_L.bds
export MBEAMS_BDS_PATH=/path/to/meerkat_L.bds MBEAMS_IMAGE_PATH=/path/to/image_with_time.zarr
export MBEAMS_MK2026_BDS_PATH=~/.cache/meerkat-beams/bds/MeerKAT_L_mdv2026.bds.zarr
export MBEAMS_MKE_BDS_PATH=~/.cache/meerkat-beams/bds/MKE_L.bds.zarr
uv run pytest -rs        # -rs lists every skip with its reason
```

Even with everything set, some tests always skip:

- the S0–S4 conversion regressions, because there are no reference BDSs for those bands;
- one `test_zarr_format.py` test, which applies only under the other zarr-python major.
