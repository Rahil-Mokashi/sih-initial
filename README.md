# SIH26143 — Oil Spill Detection & Vessel Attribution

[![CI](https://github.com/Rahil-Mokashi/sih-initial/actions/workflows/ci.yml/badge.svg)](https://github.com/Rahil-Mokashi/sih-initial/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Problem statement (NTRO):** detect oil spills in Sentinel-1 SAR satellite imagery, trace
the spill backward through wind and ocean current data to estimate where and when it
started, then cross-reference AIS vessel tracking data to produce a **ranked,
evidence-backed list of vessels to check — not a single verdict.**

> A ranked lead is not evidence of guilt. The source may be a vessel not on the list.

![Drift map and highest-ranked lead, demo data with fictional vessels](docs/images/drift.png)

## Start the demo

Needs Python 3.10+ and Node 20.19+ (or 22.12+). No API keys, GPU or dataset. A fresh clone
opens two cases: the drift tracks come from this project's real runs, and every vessel is
fictional.

**Linux or macOS**
```
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-demo.txt
(cd oil-spill-attribution-system && npm ci)
python -m uvicorn backend.main:app --port 8000        # terminal 1, from the repo root
cd oil-spill-attribution-system && npm run dev        # terminal 2
```

**Windows**
```
python -m venv venv
venv\Scripts\pip.exe install -r requirements-demo.txt
cd oil-spill-attribution-system
npm ci
cd ..
venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000
rem in a second terminal, from the repo root:
cd oil-spill-attribution-system
npm run dev
```

Open http://localhost:3000. There is no login, so keep both servers on localhost.

- **Drift**: both wind sources' particles from the assumed release to a 24 h forecast
- **Leads**: the ranking, and a stress test of how often each lead stays near the top when the assumptions change
- **Evidence**: a timeline marking what was recorded, modelled or assumed
- **Detection**: the detector's error rates, and stored tiles with the failures first

![Stress test on a demo case where no lead is stable](docs/images/stress-test.png)

> [`LOG.md`](LOG.md) records what was done and [`DECISIONS.md`](DECISIONS.md) records why.

## What this project does

SAR detection (a U-Net + ResNet18 segmentation model) finds candidate oil slicks in
Sentinel-1 imagery; a physics-based drift model (ERA5/NCEP wind + HYCOM currents +
Ekman deflection) runs that detection backward in time to estimate where and when the
spill started; that origin estimate is cross-referenced against real AIS vessel traffic
(Global Fishing Watch) to produce a ranked, evidence-backed list of vessels to check; the dashboard
presents all of it together. 

**The detector is weak.** At threshold 0.35 on 386 validation images, with nodata masked:

| Oil-tile IoU | Precision | Recall | Lookalike tiles with a false alarm | Clean-ocean tiles with a false alarm |
|---:|---:|---:|---:|---:|
| 0.1056 | 0.1383 | 0.4800 | 86.3% | 62.4% |

Source: [`reports/phaseA/A6_nodata_masking_baseline.md`](reports/phaseA/A6_nodata_masking_baseline.md).
A second round of training on Band 2 is in progress; its evidence is not committed yet.

**The dashboard's two case studies (ow-0001, ow-0002) run on separate, time-anchored
real data** (a real historical detection coordinate/timestamp, real drift/AIS results
computed for that specific case) — detection does not yet feed the drift/attribution
stages live, end to end, in one click.

## Pipeline overview

```
SAR image  ──▶  detection model  ──▶  slick mask  ──▶  geometric characterization
                                          │              (area/length/width/orientation/shape)
                                          ▼
                              backward drift/advection (hindcast)
                          (ERA5 wind + HYCOM currents + Ekman)         forward drift/advection (forecast)
                                          │                                        │
                                          ▼                                        ▼
                              estimated origin region + time          predicted future slick position
                                          │
                                          ▼
                AIS vessel presence + trajectory + AIS-gap behavior
                          (Global Fishing Watch, full candidate pool)
                                          │
                                          ▼
                ranked, evidence-backed vessels to check (proximity, timing,
                    trajectory, behavioral anomaly all shown separately)
```

Each stage is real and independently runnable — see below.

## Other ways to run it

**With real cases.** Run the drift and attribution stages below. They write to
`data/processed/dashboard/`, and the app uses those files in place of the demo, case by case.
A real case shows real ship names: anonymise anything that leaves the room.

**With the detector.** Put the checkpoint at
`checkpoints/baseline_epoch39/unet_resnet18_epoch39.pt` and install PyTorch (below). A
checkpoint trained on other bands needs a JSON file of the same name beside it, for example
`{"bands": [2], "normalization_db": [[-30, -10]], "threshold": 0.35}` with its own values.

**Without a server.** `src/dashboard/output_anon/index.html` is the older static dashboard
with vessel names removed. It was built before the wording was corrected, so it still says
"suspect" and "confirmed"; read those as "lead" and "computed". Open it in a browser. Its maps load Leaflet and tiles from the internet.

## Prerequisites

- **Python 3.10+** (developed/tested on 3.10.10). Check: `python --version`.
- **Node.js 20.19+ or 22.12+** and **npm** (Vite 6 and its React plugin need it). Check:
  `node --version && npm --version`.
- **GDAL: no separate system install needed.** `rasterio`'s Windows/Linux/Mac wheels
  (installed via `requirements.txt` below) ship their own bundled GDAL — confirmed on
  this project's dev machine (`rasterio 1.4.4` bundling `GDAL 3.10.3`, `import rasterio`
  works with zero OS-level GDAL setup). Only worth revisiting if `pip install rasterio`
  ever falls back to building from source on an unusual platform.
- **A CUDA-capable GPU is strongly recommended** for training (not required for running
  the dashboards or attribution/drift stages, which are CPU-fine) — this project trains
  on a 6GB RTX 4050 laptop GPU. Without one, `torch.cuda.is_available()` is `False` and
  training falls back to CPU (correct, just slow).

## Setup

```
# 0. Clone
git clone https://github.com/Rahil-Mokashi/sih-initial.git
cd sih-initial

# 1. Create the venv
python -m venv venv

# 1b. Activate it
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac/Linux

# 2. Install PyTorch FIRST with the CUDA wheel for your GPU (plain `pip install torch`
#    gives you a CPU-only build) -- swap cu124 for your CUDA version, or drop
#    --index-url entirely for CPU-only
venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # Windows
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124                    # Mac/Linux, once activated

# 3. Everything else
venv\Scripts\pip.exe install -r requirements.txt   # Windows
pip install -r requirements.txt                    # Mac/Linux, once activated

# 4. React app's own dependencies (only needed for the primary dashboard, see
#    "Running the demo" above)
cd oil-spill-attribution-system
npm install
cd ..
```

Verify: `venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"`

### API keys (`.env`)

Copy real values into a `.env` file at the repo root (gitignored):

```
GFW_API_TOKEN=your-global-fishing-watch-token
```

- **Global Fishing Watch**: register at https://globalfishingwatch.org/our-apis, generate
  a token at https://globalfishingwatch.org/our-apis/tokens.
- **ERA5 / Copernicus CDS**: register at https://cds.climate.copernicus.eu, set up
  `~/.cdsapirc` per [DECISIONS.md](DECISIONS.md#wind-era5-via-copernicus-cds--requires-a-free-account-pending-like-gfw)
  (must be an actual **file**, not a folder — a real mistake hit during this project),
  and accept the dataset's license on its page before the API will serve data.
- **HYCOM** (ocean currents): no account needed, fully open.

## Repo structure

```
/data/raw            untouched downloaded datasets (gitignored)
/data/processed       despeckled/tiled data, checkpoints, dashboard JSON (gitignored)
/src/detection         SAR preprocessing + segmentation model + training loop + mask geometry
/src/drift              backward (hindcast) + forward (forecast) drift/advection (wind + currents)
/src/attribution        AIS scoring and ranking, plus the ranking stress test (stability.py)
/src/dashboard           builds the real dashboard (map + panels)
/backend                 FastAPI app: cases, tile upload, review log
/oil-spill-attribution-system   React app
/demo_data               two demo cases with fictional vessels (scripts/build_demo_cases.py)
/src/common              tiny shared utilities (geo math, vessel-identity anonymization)
/scripts                 one-off scripts: downloads, sanity checks, orchestration
/tests                   pytest suite (pure-logic pieces -- see "Tests" below)
/notebooks                exploration / debugging (currently empty)
/docs                     metric audit, live-pipeline plan, Colab notes, presentation audit
```

## Running each stage

**Detection (SAR → oil mask)**
```
venv\Scripts\python.exe scripts\download_zenodo_sample.py          # Zenodo Part I (oil-positive)
venv\Scripts\python.exe scripts\download_zenodo_part2_parallel.py  # Part II Lookalike images (fast, resumable)
venv\Scripts\python.exe scripts\download_zenodo_part2_part3.py     # Part II remainder + Part III (test set)
venv\Scripts\python.exe scripts\extract_zenodo_part2.py            # extract Part II (No_oil + Lookalike)
venv\Scripts\python.exe scripts\extract_zenodo_part3.py            # extract Part III (held-out test set)
venv\Scripts\python.exe scripts\build_training_pool.py             # verify + build train/val manifests
venv\Scripts\python.exe scripts\train_detection.py                 # real training run
venv\Scripts\python.exe scripts\evaluate_test_set.py               # real held-out accuracy (IoU/Dice) on Part III
venv\Scripts\python.exe scripts\render_detection_overlay.py        # overlay image + real mask geometry (area/length/width/orientation)
```
Architecture: U-Net + ResNet18 encoder (ImageNet-pretrained), Dice + weighted-BCE loss
(or `--loss tversky`, see below) by default, mixed precision, `num_workers>0` parallel
tile loading (single-threaded reads left the GPU starved on I/O — see DECISIONS.md).

**Config-driven training (Phase 1 infra) + Colab**: `train.py --config configs/<name>.yaml`
is a newer, config-driven entrypoint (seeding, `run_manifest.json`, per-epoch/RNG-state
resume) built for running experiments on Colab — see `docs/colab.md` and
`colab_bootstrap.ipynb`. It wraps the same `src/detection/train.py` loop `scripts/train_detection.py`
above uses, so both stay valid. **A dependency-version mismatch against `requirements-colab.txt`'s
pins invalidates any direct comparison to the epoch-39 baseline** (real oil-tiles-only IoU
0.1057, re-verified as 0.1074 in `docs/metric_audit.md`) — always check `run_manifest.json`'s
recorded versions before comparing two runs.
Zenodo downloads use a 4-connection resumable downloader
(`scripts/_zenodo_download_utils.py`'s `download_parallel`) rather than one slow
single-stream connection — see DECISIONS.md "Corrupted archive diagnosis and the
parallel-download-safety fix" for why, including a real corruption bug it was written to
fix. `train_detection.py` also resumes from the last completed epoch automatically if
interrupted (crash, sleep, etc.) rather than restarting from scratch.

`train_detection.py` is CLI-configurable, not hardcoded, for real experiment trials
(`--loss {dicebce,tversky}`, `--pos-weight`, `--oversample-oil-tiles`
`--target-oil-fraction`, `--use-lr-scheduler`, `--tag` to sandbox a trial's checkpoints
under `checkpoints/<tag>/` instead of the real top-level files, `--fresh` to force
epoch-1 rather than resuming) — see DECISIONS.md for why: the original 60-epoch run
plateaued *below* a trivial "predict all oil" baseline, and `scripts\
analyze_tile_oil_distribution.py` found 82.4% of real training tiles have zero oil
pixels at all, a signal-sparsity issue `--oversample-oil-tiles` addresses via a
`WeightedRandomSampler`.

Real geometric characterization (`src/detection/geometry.py`, `cv2` contour/
`minAreaRect`) computes area, length, width, orientation, and elongation from a mask —
pixel units only; real-world km²/m conversion is deliberately not applied since the
Zenodo dataset's own record doesn't document a Sentinel-1 product type or ground
resolution (checked directly, not assumed — see DECISIONS.md).

**Drift (backward hindcast + forward forecast advection)**
```
venv\Scripts\python.exe scripts\run_drift_skeleton.py               # prints origin estimate, ERA5 vs NCEP/NCAR
venv\Scripts\python.exe scripts\export_drift_dashboard_data.py      # dumps real particle tracks (both directions) to JSON for the dashboard
```
Edit `CASE_ID` / the `CASES` dict at the top of `export_drift_dashboard_data.py` to run a
different real case — validated on two so far (ow-0001, ow-0002) with zero methodology
changes between them. `src/drift/advect.py` runs the SAME physics both directions
(`backward_advect`/`forward_advect` share one `_advect()` core, differing only in a
`direction` sign) — backward reconstructs where the slick came from (hindcast), forward
predicts where it's headed (forecast), per the SIH problem statement's "trace... backward
AND forward" ask.

**Attribution (vessel ranking: proximity, timing, trajectory, behavioral anomaly)**
```
venv\Scripts\python.exe scripts\test_gfw_api.py            # confirm GFW auth + 4wings/report request format
venv\Scripts\python.exe scripts\test_gfw_events_api.py     # confirm v3/events real schema (course/speed/gap fields)
venv\Scripts\python.exe src\attribution\score_vessels.py   # real ranked vessel list for every case with a drift_{case}.json
```
Scoring has four real, separately-visible dimensions per vessel (not a black-box score):
distance + timing vs. the drift-estimated origin (`score`), trajectory (real presence
records across the whole query window, not just the closest one), and behavioral anomaly
(real AIS-gap check via GFW's v3/events, including GFW's own "intentional disabling" flag)
folded into a separate `composite_score` the ranking is sorted by. Behavioral/trajectory
checks run against the FULL raw candidate pool (hundreds to 1000+ vessels), not a
pre-filtered subset — GFW's `vessels[]` filter batches up to 20 IDs per request, so this
costs `ceil(n/20)` real requests, not one per vessel (confirmed by direct test — see
DECISIONS.md "Full-pool behavioral rescoring"). Course/heading and instantaneous
per-position speed are confirmed NOT available at this API tier (checked directly against
real responses, not assumed) — see DECISIONS.md. Not calibrated against labeled ground
truth; none exists for this problem, a permanent limitation, not a gap more tuning fixes.

**Dashboard**
```
venv\Scripts\python.exe src\dashboard\build_map.py           # real Leaflet map from drift JSON (backward + forward tracks)
venv\Scripts\python.exe src\dashboard\build_dashboard.py     # full page (map + status + panels + geometry + report export)
```
Add `--anonymize` to either command to build to `output_anon/` instead, with real vessel
names/MMSI/IMO replaced by fictional stand-ins (`src/common/anonymize.py`) — for a deck,
recording, or screenshot that may leave the room. The default (no flag) `output/` build
keeps real identities and is meant to be shown live, not shared onward — see DECISIONS.md.

Open `src/dashboard/output/index.html` in a real browser (`map.html` alongside it, same
folder) — the map's basemap tiles are loaded from external servers, so a sandboxed
preview (e.g. a chat tool's inline HTML viewer) may not render them. The dashboard's
"Export Report (PDF)" button uses the browser's native print-to-PDF (no server, no new
dependency) — enable "background graphics" in the print dialog to keep the dark theme.

## Tests

```
venv\Scripts\python.exe -m pytest tests\ -v
```

Covers the pure-logic pieces (geo math, GFW scoring math, bbox-to-mask rasterization, Ekman
deflection rotation, mask geometry) and specifically regression-tests `cycle_and_tau`'s
tau=24 rounding edge case, which was a real bug hit during development — see
DECISIONS.md "Drift model approach". Doesn't cover the network-dependent code (data
downloads, HYCOM/ERA5/GFW fetches) or model training — those are exercised for real by
the scripts above instead. The backend, demo data, stress test, upload checks and review log
are covered too. `test_dataset.py` and `test_losses.py` need PyTorch. CI runs the Python tests
and the frontend type-check and build on every push to main and every pull request.

## Current status

Real, working, and verified on real data: environment/GPU, all three raw data sources
(2570 real training images across oil/no_oil/lookalike, plus a 450-image held-out test
set), the drift model in BOTH directions (Ekman-corrected backward hindcast and forward
forecast, validated on two independent real cases against both ERA5 and NCEP/NCAR wind),
real geometric mask characterization, GFW API integration with real proximity + timing +
trajectory + AIS-gap-behavioral scoring against the FULL candidate pool (not a
pre-filtered subset), a pytest suite, an anonymized-build mode for anything that
leaves the room, a print-to-PDF report export, and a dashboard with real drift-animation
playback (both track directions), wind-vector overlay, data-provenance panel,
sortable/expandable vessel ranking, geometric-characterization panel, and a multi-case
comparison table. The one piece still weak: the detection model's real accuracy (see
LOG.md for the current state — a 60-epoch run plateaued below a trivial baseline;
diagnosis pointed at signal sparsity and loss/pos_weight interaction, and CLI-configurable
trial runs to fix it are documented there, not yet concluded as of the last update). Once
a real fix lands, `scripts/evaluate_test_set.py` gives the real held-out accuracy number
and the dashboard's detection panel gets the improved checkpoint swapped in. Full detail
— including bugs hit and fixed, and what's still open — is in LOG.md and DECISIONS.md.

## Known limitations (see DECISIONS.md for full writeups)

- Drift physics: simplified windage model (3% of wind speed) plus an empirical 20-degree
  Ekman/Coriolis deflection — real and hemisphere-aware, but still a simplification, not
  a full ocean-physics model. The forward forecast shares this same simplification (same
  physics, opposite time direction), so forecast uncertainty compounds the same way
  hindcast uncertainty does.
- Ocean currents: HYCOM barotropic (depth-averaged) velocity, not true 0m surface velocity.
- The release time is assumed to be 24 h before the image; it is not estimated. The stress test
  varies it from 6 to 24 h, over ranges that were chosen, not measured.
- A vessel that sent no AIS cannot appear in the ranking.
- Attribution scoring weights (proximity, timing, and the AIS-gap behavioral bonus) are a
  documented first pass, not calibrated against any labeled ground truth — no such labeled
  "this vessel caused this spill" dataset exists for this problem, so this is a permanent,
  accepted limitation rather than something more training or tuning resolves.
- Vessel course/heading and instantaneous per-position speed are confirmed NOT available
  from GFW's API at this access tier (checked directly against real v3/events responses,
  all 5 event types) — a real external constraint on how far "trajectory" scoring can go,
  not an implementation shortcut.
- Geometric characterization is pixel-units only — the Zenodo training dataset's own
  record doesn't document a Sentinel-1 product type or ground resolution, so no km²/m
  conversion is applied (checked directly against the dataset's record page, not assumed).
- Detection model accuracy is genuinely weak and the active subject of tuning trials —
  read LOG.md for the current real numbers rather than trusting this file, which may lag.

## Where to look next

- [`LOG.md`](LOG.md) — the full session-by-session history: what was built, what broke,
  what was fixed, real numbers throughout. This is the file to read for "what's the
  actual current state of the detection-tuning work."
- [`DECISIONS.md`](DECISIONS.md) — why things were built the way they were, and the
  tradeoffs considered at each real decision point.
- [`docs/metric_audit.md`](docs/metric_audit.md) — the detection metric audit (why raw
  `val_dice` was misleading, and how the real IoU/precision/recall numbers were derived).
