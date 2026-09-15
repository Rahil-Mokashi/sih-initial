# Live detection -> drift -> attribution pipeline: prep plan

**Status: prep/investigation only.** Nothing in this doc has been executed --
no real Copernicus data downloaded, no detection-to-drift wiring code written,
no checkpoint chosen. Written so Step 1 (real execution) is a scoped, known
task the moment there's a go-ahead, not a fresh investigation. Does not touch
`configs/`, any `exp01*` file, or the training pipeline.

## 0. Disk space reality check (done, no downloads)

Real numbers, checked directly on this machine, not assumed:

| | size |
|---|---|
| D: drive free (where this repo lives) | **57.1 GB** (166.7 GB used / 223.8 GB total) |
| `data/raw/` | **127.39 GB** |
| `data/processed/` | **15.11 GB** (grown from ~10GB earlier this project -- real growth from this session's exp01a/b + trial_* + three scratch-run checkpoints, each with its own `eval_cache/` probability-map cache) |

**Sentinel-1 IW GRDH product size** (the standard mode/resolution for this
project's use case -- matches the two validated PANGAEA cases' real product
type): a dual-polarization (VV/VH) product's two measurement GeoTIFFs are
individually ~800-900MB each **uncompressed** (a real example: ~861MB per
band, per Sentinel's own product documentation); the downloadable SAFE `.zip`
from CDSE (compressed, both bands + metadata/annotations) commonly runs
**roughly 1-1.6GB per scene**. Single-polarization (VV-only) products, if
that's sufficient for detection, would be roughly half that.

**Conclusion**: 3-5 scenes (~5-8GB total at dual-pol) fits comfortably in the
current 57.1GB free -- no need to free space or use external storage for a
small pilot batch. Worth revisiting if this grows to a real regional archive
(tens of scenes) rather than a handful for pilot testing.

## 1. The 5-step path, existing code vs. genuinely new work

| step | what it does | exists already? | new work needed |
|---|---|---|---|
| **1. Source timestamped scenes** | Query + download real, georeferenced Sentinel-1 GRD products for a bbox/date range | **Nothing exists.** All current SAR data (Zenodo, PANGAEA) is either not georeferenced (Zenodo: `rasterio` reports `NotGeoreferencedWarning`, identity transform, no CRS) or georeferenced-but-not-calibrated-dB (PANGAEA: real lon/lat corners + timestamp, but 8-bit quicklook JPGs, not calibrated Sigma0). | A CDSE query+download client (see Section 2), storage/naming convention for raw `.SAFE`/`.zip` products, and picking single- vs dual-pol. |
| **2. Preprocess through existing pipeline** | Radiometric calibration -> despeckle -> tile -> normalize | `src/detection/preprocess.py`'s `lee_filter`, `tile_image`, `normalize_db_fixed`/`normalize_db_per_channel`, `check_calibration` all operate on already-calibrated Sigma0-dB arrays and need **zero changes** to run on a new source, once that source produces calibrated dB. | **Radiometric calibration itself does not exist in this repo.** CDSE Sentinel-1 GRD ships as digital numbers (not calibrated dB) -- every existing calibrated source (Zenodo, and implicitly PANGAEA) arrived pre-calibrated from its provider. Needs a real calibration step (e.g. ESA SNAP/`snappy`, or a GDAL+XML-annotation-LUT approach) before `check_calibration()` (already written to sanity-check the *result*) would even pass. |
| **3. Run detection** | Forward pass through the trained U-Net checkpoint on real tiles | `src/detection/inference.py` (`predict_probs`/`predict_mask`) works on any correctly-preprocessed tile already -- no changes needed once Step 2 produces real calibrated tiles. | Nothing new, once Step 2 exists. Which checkpoint to use is explicitly deferred (per this task's constraint) to the subset-distribution diagnostic. |
| **4. Feed output into `src/drift`'s input format** | Convert a detection mask into the `detection_time` + lon/lat bbox format `advect.py`/`export_drift_dashboard_data.py` expect (exact spec in Section 3) | Nothing exists for this conversion. `src/detection/geometry.py`'s `characterize_mask()` already accepts an optional `pixel_size_m` and would start returning real `area_m2`/`length_m`/`width_m` immediately once a real Sentinel-1 IW GRDH scene (10m resolution) is used -- **zero changes needed there**. | The pixel-mask -> real lon/lat bounding box conversion. Nothing in this repo currently reads a raster's affine transform to convert pixel coordinates to lon/lat (checked: no `.transform`/`rasterio` CRS usage anywhere in `src/detection/` or `src/dashboard/`) -- this is the one genuinely missing piece of glue code, and it's straightforward (`rasterio`'s `dataset.transform` + `rasterio.transform.xy()`) once a real georeferenced scene exists to read it from. |
| **5. Attribution as-is** | GFW scoring against the drift-estimated origin | `src/attribution/gfw_client.py` + `score_vessels.py` take a drift-origin estimate (already exactly what `advect.py`'s `origin_region()` output looks like) and a detection time -- **zero changes needed**, this stage is already source-agnostic. | Nothing. |

**Bottom line**: Steps 3 and 5 need no new code at all. Step 2 needs no new
code EXCEPT real SAR radiometric calibration (missing entirely). Step 4 needs
one small, well-scoped new function (pixel-mask bbox -> real lon/lat bbox via
the source raster's own affine transform). Step 1 needs a new CDSE
query/download client (Section 2).

## 2. Copernicus Data Space Ecosystem (CDSE) -- access findings

**Registration**: free account at `dataspace.copernicus.eu`. No payment, no
approval wait (unlike GFW's registration, which had none either, or ERA5/CDS,
which needed a license click-through).

**Authentication**: OAuth2 token, obtained from
`https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token`
using `client_id=cdse-public` and a username/password grant (`grant_type=password`)
-- no separate app registration needed for basic scripted access, just the
account itself. Returns a short-lived Bearer access token (used as
`Authorization: Bearer <token>` on catalogue/download requests); CDSE's own
docs warn against hardcoding username/password in application code (use
environment variables / a `.env` entry, matching this project's existing GFW
token convention).

**Search (catalogue query) -- OData API**, no auth needed just to search:
```
GET https://catalogue.dataspace.copernicus.eu/odata/v1/Products
    ?$filter=Collection/Name eq 'SENTINEL-1'
      and OData.CSC.Intersects(area=geography'SRID=4326;POLYGON((lon1 lat1, lon2 lat2, lon3 lat3, lon4 lat4, lon1 lat1))')
      and ContentDate/Start gt 2022-05-20T00:00:00.000Z
      and ContentDate/Start lt 2022-05-21T00:00:00.000Z
    &$top=100
```
Polygon must close (first point == last point), coordinates in EPSG:4326.
CDSE's own docs recommend narrowing the date range for performance (split
multi-year queries by year).

**Download**, requires the Bearer token:
```
GET https://zipper.dataspace.copernicus.eu/odata/v1/Products(<product-id>)/$value
Authorization: Bearer <access_token>
```
(`download.dataspace.copernicus.eu` is an equivalent alias seen in CDSE's own
forum examples.)

**Python clients** (no single official one; community options, not yet
evaluated against each other for this project):
- `CDSETool` (github.com/CDSETool/CDSETool) -- `query_features()` with
  `contentDateStartGe`/`contentDateStartLe` params, has a download helper too.
- `cdse-client` (PyPI) -- `search(bbox=..., start_date=..., end_date=...,
  collection=...)`.
- `sentinelsat` -- originally built for the now-retired Copernicus Open
  Access Hub (SciHub); check current compatibility with CDSE's endpoint
  before relying on it, not verified here.
- `openEO` -- CDSE's own recommended API for server-side processing (not just
  download) if calibration/preprocessing could eventually run server-side
  instead of locally -- worth a look for Step 2's calibration gap, not
  investigated further in this pass.

None of these have been installed or tested against a real query in this
session -- picking one (or just hand-rolling `requests` calls against the raw
OData endpoints above, which is only a few lines) is a Step-1-execution
decision, not made here.

## 3. Exact drift-input format spec (from reading the real code, not assumed)

Read directly from `scripts/export_drift_dashboard_data.py`'s `CASES` dict and
`src/drift/advect.py`. This is everything Step 4's wiring code needs to
produce -- nothing more, nothing less.

**Per-case input** (`CASES[case_id]` today; a real detection would produce
the equivalent of one of these entries):
```python
{
    "detection_time": datetime(...),        # tz-AWARE UTC (see below), single point in time
    "obj_lon_range": (lon_min, lon_max),    # float degrees, EPSG:4326 -- the detected slick's bbox
    "obj_lat_range": (lat_min, lat_max),    # float degrees, EPSG:4326
    "geo_context": "human-readable place name",  # optional, cosmetic only (map label)
}
```
- `detection_time`: Python `datetime`, must carry `tzinfo=timezone.utc` at the
  `CASES`-dict level -- but note `advect.py`'s `_interp_wind()` immediately
  strips tzinfo (`time.replace(tzinfo=None)`) before comparing against the
  wind dataset's tz-naive netCDF time coordinate, so the wind/current fetch
  functions themselves expect naive UTC. Keep the tz-aware convention at the
  case-input level (matches both existing real cases) and let the existing
  code do the stripping -- don't naively pass a tz-naive datetime in from a
  new source, since other code (`wind_era5.py`/`wind_ncep.py`'s own window
  fetch) does its own tz handling on the aware version.
- `obj_lon_range`/`obj_lat_range`: a **bounding box**, not a polygon or mask
  -- `advect.seed_particles_in_bbox()` uniformly samples particles inside
  this box. A real detection mask needs to be reduced to its bbox (min/max
  lon/lat of oil pixels) for this step; the mask's actual shape only matters
  downstream, to `src/detection/geometry.py`'s separate
  characterization, not to seeding.
- No mask, no per-pixel data, no confidence/probability values are consumed
  by `advect.py` at all -- it is deliberately geometry-only at this
  interface.

**What the rest of `advect.py`/`export_drift_dashboard_data.py` computes from
that input** (no new work needed, already real code):
- `advect.seed_particles_in_bbox(*obj_lon_range, *obj_lat_range, n_particles)`
  -> `(lons0, lats0)` arrays.
- Wind window fetch: `wind_era5.fetch_wind_window(start, end, lat_range,
  lon_range)` / same signature for `wind_ncep` -- `lat_range`/`lon_range` here
  are the case's bbox **padded by `WIND_PADDING_DEG` (2.0 deg)**, computed by
  the caller (`run_source()` in `export_drift_dashboard_data.py`), not by
  `advect.py` itself.
- `advect.backward_advect(lons0, lats0, detection_time, hours_back, wind_ds,
  dt_hours=1.0)` / `forward_advect(...)` -> a `Trajectories` object (times,
  lons, lats arrays). HYCOM currents are fetched internally, automatically,
  keyed by `hycom_currents.cycle_and_tau(t)` -- the caller never touches
  currents directly.
- `advect.origin_region(traj)` -> `{centroid_lon, centroid_lat, lon_std,
  lat_std, lon_range, lat_range}` -- this IS the "estimated origin" that
  Step 5 (attribution) consumes as-is.

**What Step 4's new code must actually produce**: given a detection mask (in
pixel space) and the source raster it came from (with a real affine
transform, from Step 1's georeferenced scene), compute `obj_lon_range` /
`obj_lat_range` as the real-world bounding box of the mask's oil pixels
(`rasterio.transform.xy()` against the mask's min/max row/col), plus lift the
scene's real acquisition timestamp (from the CDSE product's own metadata,
already fetched in Step 1) into a tz-aware `detection_time`. That's the
entire Step-4 deliverable -- everything downstream of it is already-working
code.

## Where this leaves execution

Ready to run the moment there's a go-ahead: pick a CDSE Python client (or
hand-roll `requests` calls, genuinely simple per Section 2), pull 3-5 real
scenes (comfortably within the 57.1GB free per Section 0), write the
calibration step (the one real gap in Step 2), write the small bbox-conversion
function (Step 4, spec above), and pick a detection checkpoint once the
subset-distribution diagnostic concludes. No code changes made in this pass.
