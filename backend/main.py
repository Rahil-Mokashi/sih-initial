"""
Backend API for the React dashboard (oil-spill-attribution-system/).

This does NOT replace src/dashboard/build_dashboard.py's static HTML build
(kept as-is, still useful for a no-JS-server snapshot) -- it's a second,
live consumer of the exact same real data files that script already reads:
data/processed/dashboard/{drift,vessel_ranking}_*.json,
detection_overlay.png, detection_geometry.json, plus the real trained
detection checkpoint for the new upload/inference feature the mock React
app never had.

Every field this API returns is either read straight from one of those
real files, computed with the same real math build_dashboard.py already
uses (haversine distance, gather_provenance()), or -- for the upload
endpoint -- produced by an actual forward pass through a real trained
checkpoint via src/detection/inference.py. Fields the underlying pipeline
doesn't produce (per-vessel length/draft/speed/owner, sensor-corroboration
percentages, per-case slick geometry) are omitted rather than invented --
see oil-spill-attribution-system/src/types.ts for where each optional
field is documented as such.

Run: venv\\Scripts\\python.exe -m uvicorn backend.main:app --reload --port 8000
(from the repo root, so `backend` and `src` are both importable.)
"""

from __future__ import annotations

import base64
import functools
import io
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from attribution.score_vessels import GAP_ANY_BONUS, GAP_INTENTIONAL_BONUS, score_terms  # noqa: E402
from attribution.stability import explain, pool_from_ranking, stress_test  # noqa: E402
from common.geo import haversine_km  # noqa: E402
from dashboard.build_dashboard import (  # noqa: E402
    CASE_IDS,
    gather_provenance,
)
from backend.methodology import (  # noqa: E402
    DETECTION_BASELINE,
    LEAD_CAVEAT,
    build_methodology,
    external_checks,
    file_check,
)

DATA_DIR = REPO_ROOT / "data" / "processed" / "dashboard"
DEMO_DIR = REPO_ROOT / "demo_data"
DASHBOARD_OUTPUT_DIR = REPO_ROOT / "src" / "dashboard" / "output"
DETECTION_OVERLAY_PATH = DATA_DIR / "detection_overlay.png"
DETECTION_GEOMETRY_PATH = DATA_DIR / "detection_geometry.json"

# Real trained checkpoint used for the upload/inference endpoint -- the same
# validated one scripts/render_detection_overlay.py uses for the pre-rendered
# demo (checkpoints/baseline_epoch39/). Was pointed at
# data/processed/checkpoints/best_unet_resnet18.pt, an unverified epoch-44+
# continuation run -- the same stale-checkpoint bug already fixed in
# render_detection_overlay.py, found again here while building demo video
# assets and fixed the same way. Override with DETECTION_CHECKPOINT env var.
import os  # noqa: E402

DETECTION_CHECKPOINT = Path(
    os.environ.get(
        "DETECTION_CHECKPOINT",
        str(REPO_ROOT / "checkpoints" / "baseline_epoch39" / "unet_resnet18_epoch39.pt"),
    )
)

app = FastAPI(title="SIH26143 Oil Spill Attribution API")

# Permissive CORS for local dev only (Vite on :3000 talking to this on :8000).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


DEMO_NOTICE = "Demo: drift tracks from the project's real runs; all vessels are fictional."


def load_case(case_id: str) -> tuple[dict | None, dict | None, str]:
    """(drift, ranking, data_mode). Real files win. A case is all real or all
    demo: if the real drift file is there but its ranking is not, the case has
    no leads rather than fictional ones."""
    if case_id not in CASE_IDS:
        return None, None, "none"
    slug = _case_slug(case_id)
    for folder, mode in ((DATA_DIR, "real"), (DEMO_DIR, "demo")):
        drift = _load_json(folder / f"drift_{slug}.json")
        if drift is not None:
            return drift, _load_json(folder / f"vessel_ranking_{slug}.json"), mode
    return None, None, "none"


def adapt_geometry(g: dict | None) -> dict | None:
    """detection/geometry.py's characterize_mask() returns Python
    snake_case keys (area_px, n_components, length_px, ...) -- the React
    app's GeometricCharacterization type is camelCase, so this is the one
    conversion point both /api/detection/demo and /api/detect route through
    rather than leaving each caller to remember the mapping."""
    if g is None:
        return None
    return {
        "areaPx": g["area_px"],
        "lengthPx": g["length_px"],
        "widthPx": g["width_px"],
        "orientationDeg": g["orientation_deg"],
        "elongation": g["elongation"],
        "connectedComponents": g["n_components"],
    }


def _case_slug(case_id: str) -> str:
    return case_id.replace("-", "")


def _fmt_short(iso_ts: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        return dt.strftime("%d %b %Y, %H:%M UTC")
    except (ValueError, AttributeError):
        return iso_ts


def _fmt_ago(dt: datetime) -> str:
    delta = datetime.now(timezone.utc) - dt
    hours = delta.total_seconds() / 3600
    if hours < 1:
        return f"{int(delta.total_seconds() / 60)}m ago"
    if hours < 48:
        return f"{hours:.1f}h ago"
    return f"{hours / 24:.1f}d ago"


def adapt_vessel(v: dict, demo: bool = False) -> dict:
    gap_count = v.get("ais_gap_count") or 0
    gap_intentional = bool(v.get("ais_gap_intentional"))
    at_release = v["time_gap_hours"] == 0

    tags = []
    if v["rank"] == 1:
        tags.append("Highest rank")
    if gap_intentional:
        tags.append("Intentional AIS gap")
    elif gap_count > 0:
        tags.append("AIS gap")
    if at_release:
        tags.append("Present at assumed release")
    if v["distance_km"] < 10:
        tags.append("Near origin")

    if gap_intentional:
        ais_status = "Invented gap, marked likely intentional" if demo else "Gap GFW marks as likely intentional"
    elif gap_count > 0:
        ais_status = "Gap, cause unclassified"
    else:
        ais_status = "No gap in the demo data" if demo else "No gap found in GFW data"

    n_records = v["n_presence_records"]
    summary = (
        f"{v['ship_name'] or 'Unnamed vessel'} ({(v['vessel_type'] or 'type unknown').replace('_', ' ').lower()}) has an AIS "
        f"presence record {v['distance_km']:.1f} km from the estimated origin, "
        + ("covering" if at_release else f"{v['time_gap_hours']:.1f} h from")
        + f" the assumed release time. It has {n_records} presence record"
        f"{'' if n_records == 1 else 's'} in the search window."
    )
    if gap_count > 0:
        hours, km = v.get("ais_gap_duration_hours"), v.get("ais_gap_distance_km")
        size = f"{hours:.1f}-hour " if hours is not None else ""
        reach = f", with {km:.0f} km between its two ends" if km is not None else ""
        kind = "an AIS gap marked likely intentional" if gap_intentional else "an unclassified AIS gap"
        summary += (
            f" The search period includes {kind} ({size}gap{reach}). The saved data does not say "
            f"when the gap began, so it may not overlap the release."
        )

    composite = v.get("composite_score", v.get("score"))
    distance_term, time_term = score_terms(v["distance_km"], v["time_gap_hours"])
    return {
        "id": v["vessel_id"],
        "rank": v["rank"],
        "name": v["ship_name"] or "Unnamed vessel",
        "mmsi": v["mmsi"] or "",
        "imo": v["imo"] or "",
        "flag": v["flag"] or "",
        "countryCode": v["flag"] or "",
        "vesselType": v["vessel_type"] or "unknown",
        "matchScore": round(v["match_score_pct"]),
        "rawScore": composite,
        # Raw parts, shown before the percentage: distance + time - gap bonus,
        # floored at 0. scoreCapped marks a lead that hit that floor.
        "distanceTerm": round(distance_term, 4),
        "timeTerm": round(time_term, 4),
        "gapBonus": (
            GAP_INTENTIONAL_BONUS if gap_intentional else GAP_ANY_BONUS if gap_count > 0 else 0.0
        ),
        "scoreCapped": composite is not None and composite <= 0,
        "distFromOriginKm": v["distance_km"],
        "timeGapHours": v["time_gap_hours"],
        "aisStatus": ais_status,
        "aisGapCount": gap_count,
        "aisGapIntentional": gap_intentional,
        "aisGapHours": v.get("ais_gap_duration_hours"),
        "aisGapDistanceKm": v.get("ais_gap_distance_km"),
        "closestApproachKm": v["closest_approach_km"],
        "gfwPresenceRecords": n_records,
        "evidenceDate": v.get("evidence_date"),
        "entryTimestamp": v.get("entry_timestamp"),
        "exitTimestamp": v.get("exit_timestamp"),
        "evidenceTags": tags,
        "behaviorSummary": summary,
        "coordinates": [v["lat"], v["lon"]],
    }


def build_provenance(prov: dict, drift: dict, ranking: dict | None, data_mode: str) -> dict:
    ds = prov.get("dataset")
    if ds:
        training = f"{ds['n_train'] + ds['n_val']} images ({ds['n_train']} train / {ds['n_val']} validation)"
        training_detail = " / ".join(f"{v} {k}" for k, v in sorted(ds["by_label"].items()))
    else:
        training = "Dataset not in this copy"
        training_detail = "Zenodo Sentinel-1 tiles, downloaded separately"

    model = prov.get("model")
    if model is None:
        detection_model = "No checkpoint on this machine"
    elif model["is_sanity_only"]:
        detection_model = f"Four-image sanity checkpoint ({_fmt_ago(model['mtime'])})"
    else:
        detection_model = f"U-Net + ResNet18, epoch {model['epoch']}"
    b = DETECTION_BASELINE
    fetched = prov.get("last_drift_fetch")
    demo = data_mode == "demo"
    if demo:
        drift_detail = f"Tracks recovered from {drift['recovered_from']}"
    else:
        drift_detail = f"Case file written {_fmt_ago(fetched)}" if fetched else "Case file date unknown"
    return {
        "trainingDataset": training,
        "trainingDetail": training_detail,
        "detectionModel": detection_model,
        "detectionDetail": (
            f"Baseline on {b['validationImages']} validation images: oil-tile IoU {b['iou']:.4f}, "
            f"precision {b['precision']:.4f}, recall {b['recall']:.4f}"
        ),
        "driftModel": f"{' and '.join(s['name'] for s in drift['sources'])} wind, HYCOM currents",
        "driftDetail": drift_detail,
        "aisSource": (
            "Fictional vessels made by scripts/build_demo_cases.py" if demo
            else "Global Fishing Watch presence and gap records"
        ),
        "aisDetail": f"{ranking['n_candidates']} vessels in the search box" if ranking else "No ranking file",
    }


def add_stability(drift: dict, ranking: dict, vessels: list[dict]) -> dict | None:
    """Puts each lead's stress-test result on the lead and returns the case summary."""
    pool, scope = pool_from_ranking(ranking)
    result = stress_test(drift, pool)
    if not result["vessels"]:
        return None
    for v in vessels:
        row = result["vessels"].get(v["id"])
        v["stability"] = row and {
            "topCount": row["top_count"], "topCountWithoutGap": row["top_count_without_gap"],
            "rankP10": row["rank_p10"], "rankMedian": row["rank_median"], "rankP90": row["rank_p90"],
            "rankMedianWithoutGap": row["rank_median_without_gap"],
            **explain(row, result["scenarios"]),
        }
    stable = result["stable_lead"]
    return {
        "scenarios": result["scenarios"], "seed": result["seed"], "topK": result["top_k"],
        "poolSize": result["pool_size"], "scope": scope, "ranges": result["ranges"],
        "hasStableLead": stable is not None,
        "stableLeadId": stable,
        # Can be outside the saved leads: those come from the main ranking.
        "stableLeadName": next((v["name"] for v in vessels if v["id"] == stable), stable),
    }


def build_case_record(case_id: str) -> dict | None:
    slug = _case_slug(case_id)
    drift, ranking, data_mode = load_case(case_id)
    if drift is None:
        return None

    sources = {s["name"]: s for s in drift["sources"]}
    era5 = sources.get("ERA5") or next(iter(sources.values()))
    ncep = sources.get("NCEP/NCAR")

    detection_point = tuple(drift["detection_point"])  # (lon, lat)
    era5_centroid = tuple(era5["centroid"])  # (lon, lat)
    drift_back_km = haversine_km(detection_point, era5_centroid)

    env_disagreement_km = None
    if ncep is not None:
        env_disagreement_km = round(haversine_km(era5_centroid, tuple(ncep["centroid"])), 2)

    n_candidates = ranking["n_candidates"] if ranking else 0
    vessels = [adapt_vessel(v, data_mode == "demo") for v in ranking["ranking"]] if ranking else []

    stability = add_stability(drift, ranking, vessels) if ranking else None

    origin_estimate = ranking["origin_estimate"] if ranking else {
        "lat": era5_centroid[1], "lon": era5_centroid[0], "time_utc": None,
    }
    origin_time = origin_estimate.get("time_utc") or (
        datetime.fromisoformat(drift["detection_time_utc"]) - timedelta(hours=drift["hours_back"])
    ).isoformat()

    hours_back = drift["hours_back"]
    summary = (
        f"Drift run backward {hours_back} h from the slick puts its centre {drift_back_km:.1f} km away. "
        f"The {hours_back} h window is an assumption, not a measured release time."
    )
    if vessels:
        kind = "fictional demo vessels" if data_mode == "demo" else "vessels"
        summary += f" {n_candidates} {kind} had records in the search box; the ones shown are leads to check."

    map_file = "map.html" if case_id == CASE_IDS[0] else f"map_{slug}.html"

    # `basis` says where an entry comes from: assumed (we chose it), modelled
    # (drift output), recorded (in a source dataset). No confidence level is
    # given because nothing in the pipeline computes one.
    timeline = [
        {
            "time": origin_time,
            "source": "Drift model",
            "event": (
                f"Assumed release time, {hours_back} h before the image. Modelled slick centre: "
                f"{origin_estimate['lat']:.3f}, {origin_estimate['lon']:.3f}"
            ),
            "type": "drift",
            "basis": "assumed",
        },
        {
            "time": drift["detection_time_utc"],
            "source": "Sentinel-1 image, PANGAEA label",
            "event": f"Labelled slick at {detection_point[1]:.3f}, {detection_point[0]:.3f}",
            "type": "sar",
            "basis": "recorded",
        },
    ]
    if env_disagreement_km is not None:
        timeline.append({
            "time": origin_time,
            "source": "ERA5 and NCEP/NCAR wind",
            "event": f"The two wind sources put the origin {env_disagreement_km:.2f} km apart",
            "type": "weather",
            "basis": "modelled",
        })
    ais_source, ais_basis = ("Fictional AIS", "fictional") if data_mode == "demo" else ("GFW AIS", "recorded")
    for v in vessels[:3]:
        if v.get("entryTimestamp"):
            timeline.append({
                "time": v["entryTimestamp"],
                "source": f"{ais_source} presence",
                "event": f"{v['name']} (rank {v['rank']}) presence record begins, {v['distFromOriginKm']:.1f} km from the origin",
                "type": "ais",
                "basis": ais_basis,
            })
        if v["aisGapCount"]:
            hours = f"{v['aisGapHours']:.1f} h " if v["aisGapHours"] is not None else ""
            timeline.append({
                "time": None,  # the saved gap record has a length but no start time
                "source": f"{ais_source} gap events",
                "event": f"{v['name']}: {hours}AIS gap somewhere in the search period",
                "type": "ais",
                "basis": ais_basis,
            })
    timeline.sort(key=lambda e: (e["time"] is None, e["time"] or ""))

    return {
        "id": case_id,
        "dataMode": data_mode,
        "notice": DEMO_NOTICE if data_mode == "demo" else None,
        "code": case_id.upper(),
        "name": f"Case {case_id.upper()}",
        "locationName": drift.get("geo_context") or "Unknown location",
        "region": (drift.get("geo_context") or "").split(",")[0],
        "detectionTime": _fmt_short(drift["detection_time_utc"]),
        "originEstimatedTime": _fmt_short(origin_time),
        # The two cases start from slicks labelled in the PANGAEA dataset. This
        # project's own detector did not find them, so do not imply it did.
        "slickSource": "Labelled in the PANGAEA dataset, not found by this project's model",
        "summary": summary,
        "caveat": LEAD_CAVEAT,
        "satelliteSensor": "Sentinel-1 SAR",
        "mapUrl": f"/api/cases/{case_id}/classic-map" if data_mode == "demo" else f"/api/dashboard-static/{map_file}",
        "coordinates": {"lat": detection_point[1], "lng": detection_point[0]},
        "hoursBack": hours_back,
        "environmental": {
            "driftBackDistanceKm": round(drift_back_km, 2),
            "vesselsEvaluated": n_candidates,
            "environmentalDisagreementKm": env_disagreement_km,
            "era5OriginCoords": [era5_centroid[1], era5_centroid[0]],
            "ncepOriginCoords": [ncep["centroid"][1], ncep["centroid"][0]] if ncep else None,
            "detectionCoords": [detection_point[1], detection_point[0]],
        },
        "topLead": vessels[0] if vessels else None,
        "rankedCandidates": vessels,
        "nCandidatesTotal": n_candidates,
        "stability": stability,
        "provenance": build_provenance(gather_provenance(), drift, ranking, data_mode),
        "evidenceTimeline": timeline,
    }


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/methodology")
def methodology():
    drift = next((d for d, _, _ in map(load_case, CASE_IDS) if d), None)
    return build_methodology(drift)


@app.get("/api/status")
def status():
    """Only things this process can check by looking. External services are
    listed as not checked, because the app never contacts them."""
    checks = [
        file_check(f"Case file {cid.upper()}", DATA_DIR / f"drift_{_case_slug(cid)}.json",
                   "No real data here, so this case opens as the demo"
                   if load_case(cid)[2] == "demo" else "Not here. Run scripts/export_drift_dashboard_data.py")
        for cid in CASE_IDS
    ]
    checks.append(file_check("Detection checkpoint", DETECTION_CHECKPOINT,
                             "Not here, so tile upload is off. Checkpoints are kept out of Git"))
    return {"checks": checks, "external": external_checks()}


@app.get("/api/cases")
def list_cases():
    cases = [build_case_record(cid) for cid in CASE_IDS]
    return [c for c in cases if c is not None]


@app.get("/api/cases/{case_id}")
def get_case(case_id: str):
    case = build_case_record(case_id)
    if case is None:
        raise HTTPException(404, f"No data for case {case_id!r}")
    return case


@app.get("/api/cases/{case_id}/tracks")
def case_tracks(case_id: str):
    """Every particle as one path of hourly [lon, lat] points, from hours_back
    before the image to hours_forward after it."""
    drift, _, _ = load_case(case_id)
    if drift is None:
        raise HTTPException(404, f"No data for case {case_id!r}")
    back, forward = drift["hours_back"], drift.get("hours_forward") or 0
    sources = []
    for s in drift["sources"]:
        # Both halves start at the image time; keep that point once.
        ahead = s.get("forecast_tracks") or [t[:1] for t in s["tracks"]]
        sources.append({"name": s["name"], "paths": [b[::-1] + f[1:] for b, f in zip(s["tracks"], ahead)]})
    box = drift.get("detection_bbox")
    return {
        "imageTime": drift["detection_time_utc"],
        "hoursBack": back,
        "hoursForward": forward if all(s.get("forecast_tracks") for s in drift["sources"]) else 0,
        "slickBox": [box["lon_range"][0], box["lat_range"][0], box["lon_range"][1], box["lat_range"][1]] if box else None,
        "sources": sources,
    }


@functools.lru_cache(maxsize=4)
def _demo_map_html(case_id: str) -> str:
    """The committed maps show real vessels, so the demo gets its own, drawn
    by the same builder from demo_data/."""
    import folium
    from dashboard.build_map import build_map

    slug = _case_slug(case_id)
    m = build_map(_load_json(DEMO_DIR / f"drift_{slug}.json"), _load_json(DEMO_DIR / f"vessel_ranking_{slug}.json"))
    m.get_root().html.add_child(folium.Element(
        '<div style="position:absolute;bottom:0;left:0;right:0;z-index:1001;background:#fbefd6;color:#1b2a38;'
        f'padding:6px 12px;font:13px system-ui,sans-serif;">{DEMO_NOTICE}</div>'
    ))
    return m.get_root().render()


@app.get("/api/cases/{case_id}/classic-map")
def classic_map(case_id: str):
    if load_case(case_id)[2] != "demo":
        raise HTTPException(404, f"No demo map for case {case_id!r}")
    return HTMLResponse(_demo_map_html(case_id))


@app.get("/api/dashboard-static/{filename}")
def dashboard_static(filename: str):
    """Serves the real, already-built Leaflet drift maps
    (src/dashboard/build_map.py's map.html / map_{case}.html) for the React
    app to <iframe>, instead of reimplementing real particle-track
    rendering in a second, less-verified way."""
    path = DASHBOARD_OUTPUT_DIR / filename
    if not path.exists() or path.suffix != ".html":
        raise HTTPException(404, f"{filename} not found -- run src/dashboard/build_map.py first")
    return HTMLResponse(path.read_text(encoding="utf-8"))


@app.get("/api/detection/demo")
def detection_demo():
    geo = _load_json(DETECTION_GEOMETRY_PATH)
    return {
        "demoImage": geo.get("demo_image") if geo else None,
        "overlayUrl": "/api/detection/demo/overlay.png" if DETECTION_OVERLAY_PATH.exists() else None,
        "groundTruth": adapt_geometry(geo.get("ground_truth")) if geo else None,
        "prediction": adapt_geometry(geo.get("prediction")) if geo else None,
        "checkpoint": str(DETECTION_CHECKPOINT.name) if DETECTION_CHECKPOINT.exists() else None,
    }


@app.get("/api/detection/demo/overlay.png")
def detection_demo_overlay():
    if not DETECTION_OVERLAY_PATH.exists():
        raise HTTPException(404, "No demo overlay yet -- run scripts/render_detection_overlay.py")
    return FileResponse(DETECTION_OVERLAY_PATH)


# ---------------------------------------------------------------------------
# Upload feature: real forward pass through the real trained checkpoint.
# ---------------------------------------------------------------------------

_MODEL_CACHE: dict = {}


def _get_model():
    import torch
    from detection.inference import load_model_for_inference

    key = str(DETECTION_CHECKPOINT)
    if key not in _MODEL_CACHE:
        if not DETECTION_CHECKPOINT.exists():
            raise HTTPException(503, "No detection checkpoint on this machine")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_model_for_inference(DETECTION_CHECKPOINT, device)
        _MODEL_CACHE[key] = (model, device)
    return _MODEL_CACHE[key]


def _load_uploaded_array(raw_bytes: bytes, filename: str) -> tuple[np.ndarray, str]:
    """
    rasterio/GDAL happily opens plain PNG/JPEG too, so file format alone
    can't tell a real calibrated GeoTIFF apart from a generic photo --
    checked directly (a synthetic 8-bit PNG round-tripped through rasterio
    without error). The real disambiguator is dtype: this project's real
    calibrated Sigma0-dB tiles are stored as float32 (negative dB values),
    while any generic display image (PNG/JPG, or an integer-dtype TIFF) is
    an 8/16-bit pixel-intensity image, not calibrated dB -- see
    DECISIONS.md / scripts/render_detection_overlay.py for the same
    assumption the rest of this pipeline already makes about this dataset.
    """
    import rasterio
    from rasterio.io import MemoryFile

    arr = None
    try:
        with MemoryFile(raw_bytes) as memfile:
            with memfile.open() as src:
                if src.dtypes[0] in ("float32", "float64"):
                    return src.read(1).astype(np.float32), "geotiff_dB"
                arr = src.read(1).astype(np.float32)
                arr_max = float(np.iinfo(src.dtypes[0]).max) if np.issubdtype(src.dtypes[0], np.integer) else 255.0
    except Exception:
        pass

    if arr is None:
        from PIL import Image

        img = Image.open(io.BytesIO(raw_bytes)).convert("L")
        arr = np.asarray(img).astype(np.float32)
        arr_max = 255.0

    # Map the image's pixel range onto the same dB range training data was
    # normalized against (normalize_db_fixed's EXPECTED_DB_RANGE), so the
    # already-trained model sees inputs in roughly the range it expects
    # instead of raw 0-255 values that would saturate the sigmoid input.
    from detection.preprocess import EXPECTED_DB_RANGE

    lo, hi = EXPECTED_DB_RANGE
    arr = lo + (arr / arr_max) * (hi - lo)
    return arr, "generic_image_best_effort"


def _resize_to_tile(arr: np.ndarray, tile_size: int = 512) -> np.ndarray:
    import cv2

    return cv2.resize(arr, (tile_size, tile_size), interpolation=cv2.INTER_AREA)


def _render_overlay_png(despeckled_norm: np.ndarray, mask: np.ndarray) -> bytes:
    """Amber mask over a grayscale despeckled tile -- same color language as
    scripts/render_detection_overlay.py's prediction panel."""
    from PIL import Image

    gray = (np.clip(despeckled_norm, 0, 1) * 255).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1).astype(np.float32)
    amber = np.array([244, 185, 90], dtype=np.float32)
    alpha = 0.55 * (mask > 0)[..., None]
    blended = rgb * (1 - alpha) + amber * alpha
    img = Image.fromarray(blended.astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@app.post("/api/detect")
async def detect(file: UploadFile = File(...)):
    from detection.geometry import characterize_mask
    from detection.inference import predict_probs
    from detection.preprocess import lee_filter, normalize_db_fixed

    raw_bytes = await file.read()
    arr, input_format = _load_uploaded_array(raw_bytes, file.filename or "upload")
    original_size = (arr.shape[1], arr.shape[0])

    tile = _resize_to_tile(arr, 512) if arr.shape != (512, 512) else arr

    model, device = _get_model()
    probs = predict_probs(model, tile, device)
    # 0.35, not 0.5 -- checkpoints/baseline_epoch39's own MANIFEST.json-verified
    # best threshold. This checkpoint's probabilities rarely cross 0.5 even on
    # real oil (same reason scripts/render_detection_overlay.py uses 0.35), so
    # 0.5 here would silently produce a near-empty mask on every upload.
    mask = (probs > 0.35).astype(np.float32)
    geometry = adapt_geometry(characterize_mask(mask))

    despeckled_norm = normalize_db_fixed(lee_filter(tile.astype(np.float32)))
    overlay_bytes = _render_overlay_png(despeckled_norm, mask)
    overlay_b64 = base64.b64encode(overlay_bytes).decode("ascii")

    note = (
        "Calibrated Sigma0-dB GeoTIFF read directly (same format training data uses)."
        if input_format == "geotiff_dB"
        else (
            "Uploaded file wasn't a readable calibrated GeoTIFF -- decoded as a generic "
            "grayscale image and rescaled onto the model's expected dB range as a "
            "best-effort approximation. Treat this result as a rough demo, not a "
            "calibrated measurement."
        )
    )

    return JSONResponse({
        "overlayPngBase64": overlay_b64,
        "geometry": geometry,
        "checkpoint": DETECTION_CHECKPOINT.name,
        "inputFormat": input_format,
        "resizedTo": [512, 512],
        "originalSize": list(original_size),
        "note": note,
    })
