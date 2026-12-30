"""Tests for backend/main.py. Vessels here are made up."""

import io
import json
import re
from pathlib import Path

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from PIL import Image

from attribution import score_vessels as sv
from backend import detect, main
from backend.methodology import DETECTION_BASELINE
from detection.preprocess import EXPECTED_DB_RANGE
from drift import advect

REPO_ROOT = Path(__file__).resolve().parent.parent
CAVEAT = "A ranked lead is not evidence of guilt. The source may be a vessel not on this list."


def vessel(rank, **extra):
    v = {
        "rank": rank, "vessel_id": f"TEST-{rank}", "mmsi": f"TEST-{rank}", "imo": None,
        "ship_name": f"Test Vessel {rank}", "flag": None, "vessel_type": "CARGO",
        "distance_km": 5.0 * rank, "time_gap_hours": 0.0, "lon": 32.9, "lat": 33.2,
        "evidence_date": "2019-01-01", "entry_timestamp": "2018-12-31T03:00:00Z",
        "exit_timestamp": "2018-12-31T05:00:00Z", "hours_present": 2.0,
        "score": 0.05 * rank, "composite_score": 0.05 * rank, "match_score_pct": 100 - 5.0 * rank,
        "n_presence_records": 1, "closest_approach_km": 5.0 * rank, "ais_gap_count": 0,
        "ais_gap_intentional": None, "ais_gap_duration_hours": None, "ais_gap_distance_km": None,
    }
    return {**v, **extra}


def write_case(folder: Path, vessels: list[dict]):
    """Same shape as scripts/export_drift_dashboard_data.py and score_vessels.py write."""
    track = [[33.05 - 0.005 * i, 33.25 - 0.002 * i] for i in range(25)]
    source = {
        "centroid": track[-1], "lon_std": 0.0, "lat_std": 0.0, "tracks": [track],
        "final_positions": [track[-1]], "wind_snapshot": [], "forecast_centroid": track[0],
        "forecast_lon_std": 0.0, "forecast_lat_std": 0.0, "forecast_tracks": [track[::-1]],
        "forecast_final_positions": [track[0]],
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "drift_ow0001.json").write_text(json.dumps({
        "case": "ow-0001", "detection_point": [33.05, 33.25],
        "detection_time_utc": "2019-01-01T03:42:35+00:00",
        "detection_bbox": {"lon_range": [33.04, 33.06], "lat_range": [33.24, 33.26]},
        "geo_context": "Test sea", "hours_back": 24, "hours_forward": 24, "n_particles": 1,
        "sources": [{"name": "ERA5", **source}, {"name": "NCEP/NCAR", **source}],
    }))
    (folder / "vessel_ranking_ow0001.json").write_text(json.dumps({
        "case": "ow-0001",
        "origin_estimate": {"lon": track[-1][0], "lat": track[-1][1], "time_utc": "2018-12-31T03:42:35+00:00"},
        "n_candidates": 40, "ranking": vessels,
    }))


@pytest.fixture(autouse=True)
def private_review_log(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.reviews.DB_PATH", tmp_path / "reviews.sqlite3")


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def real_case(tmp_path, monkeypatch):
    gap = dict(ais_gap_count=1, ais_gap_intentional=True, ais_gap_duration_hours=30.0, ais_gap_distance_km=80.0)
    write_case(tmp_path, [vessel(1, composite_score=0.0, match_score_pct=100.0, **gap), vessel(2)])
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)


def test_methodology_matches_the_python_constants(client, real_case):
    m = client.get("/api/methodology").json()
    s, d = m["scoring"], m["drift"]
    assert (s["distanceWeight"], s["timeWeight"]) == (sv.DISTANCE_WEIGHT, sv.TIME_WEIGHT)
    assert (s["distanceScaleKm"], s["timeScaleHours"]) == (sv.DISTANCE_SCALE_KM, sv.TIME_SCALE_HOURS)
    assert (s["gapIntentionalBonus"], s["gapAnyBonus"]) == (sv.GAP_INTENTIONAL_BONUS, sv.GAP_ANY_BONUS)
    assert (s["searchPaddingDeg"], s["dateWindowDays"]) == (sv.PAD_DEG, sv.DATE_WINDOW_DAYS)
    assert d["windagePct"] == advect.WINDAGE * 100
    assert d["deflectionDeg"] == advect.DEFLECTION_ANGLE_DEG
    assert (d["hoursBack"], d["particles"], d["windSources"]) == (24, 1, ["ERA5", "NCEP/NCAR"])
    assert m["caveat"] == CAVEAT


def test_detection_figures_are_the_ones_in_the_cited_report():
    report = (REPO_ROOT / DETECTION_BASELINE["source"]).read_text(encoding="utf-8")
    for key in ("iou", "precision", "recall"):
        assert f"{DETECTION_BASELINE[key]:.4f}" in report
    for key in ("lookalikeFalseAlarmPct", "cleanOceanFalseAlarmPct"):
        assert f"{DETECTION_BASELINE[key]}%" in report


def test_status_reports_only_what_it_checked(client, real_case):
    status = client.get("/api/status").json()
    states = {c["name"]: c["state"] for c in status["checks"]}
    assert states["Case file OW-0001"] == "ok"
    assert states["Case file OW-0002"] == "missing"
    assert {c["state"] for c in status["external"]} == {"not_checked"}


def test_case_shows_raw_score_parts_and_flags_the_floor(client, real_case):
    case = client.get("/api/cases/ow-0001").json()
    lead, second = case["rankedCandidates"]
    assert lead["matchScore"] == 100 and lead["scoreCapped"] is True
    assert lead["distanceTerm"] == 0.05 and lead["timeTerm"] == 0 and lead["gapBonus"] == sv.GAP_INTENTIONAL_BONUS
    assert second["scoreCapped"] is False and second["gapBonus"] == 0
    assert "may not overlap the release" in lead["behaviorSummary"]
    assert second["aisStatus"] == "No gap found in GFW data"
    assert case["caveat"] == CAVEAT


def test_timeline_gives_a_basis_not_a_confidence(client, real_case):
    events = client.get("/api/cases/ow-0001").json()["evidenceTimeline"]
    assert all("confidence" not in e for e in events)
    assert {e["basis"] for e in events} <= {"assumed", "modelled", "recorded"}
    gap = next(e for e in events if "AIS gap" in e["event"])
    assert gap["time"] is None  # the saved data has no start time for a gap


def test_no_wording_implies_guilt_or_verification(client, real_case):
    text = client.get("/api/cases").text + client.get("/api/methodology").text
    assert not re.search(r"suspect|culprit|guilty|verified|confirmed", text, re.I)


def test_unknown_case_is_404(client):
    assert client.get("/api/cases/nope").status_code == 404


# --- uploads. None of these needs PyTorch: the model is replaced or never reached.

def png(size=(64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("L", size, 90).save(buf, "PNG")
    return buf.getvalue()


def tiff(tmp_path, bands=1, value=-20.0, dtype="float32") -> bytes:
    path = tmp_path / "tile.tif"
    with rasterio.open(path, "w", driver="GTiff", width=64, height=64, count=bands, dtype=dtype) as dst:
        for b in range(1, bands + 1):
            dst.write(np.full((64, 64), value * b, dtype=dtype), b)
    return path.read_bytes()


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    """A stand-in checkpoint file; calls records what the model would be given."""
    path, calls = tmp_path / "model.pt", []
    path.write_bytes(b"not real weights")

    def fake(tile, cfg):
        calls.append((tile, cfg))
        probs = np.zeros((512, 512), dtype=np.float32)
        probs[100:200, 100:300] = 0.4
        return probs

    monkeypatch.setattr(detect, "CHECKPOINT", path)
    monkeypatch.setattr(detect, "_run_model", fake)
    return path, calls


def upload(client, data, **kw):
    return client.post("/api/detect", files={"file": ("tile", data)}, **kw)


def test_upload_runs_and_reports_the_mask(client, checkpoint, tmp_path):
    r = upload(client, tiff(tmp_path))
    body = r.json()
    assert r.status_code == 200 and body["inputFormat"] == "geotiff_dB"
    assert body["geometry"]["areaPx"] == 100 * 200 and body["originalSize"] == [64, 64]
    tile, cfg = checkpoint[1][0]
    assert tile.shape == (512, 512) and tile[0, 0] == -20.0
    assert (cfg.bands, cfg.ranges, cfg.threshold) == ([1], [EXPECTED_DB_RANGE], 0.35)


def test_plain_picture_is_accepted_and_labelled_as_rough(client, checkpoint):
    assert upload(client, png()).json()["inputFormat"] == "generic_image_best_effort"


@pytest.mark.parametrize("data,code", [
    (b"hello", 415), (b"", 415), (b"<VRTDataset></VRTDataset>", 415),
    (b"II*\x00" + b"\xff" * 50, 422), (png()[:60], 422),
])
def test_bad_bytes_are_refused(client, checkpoint, data, code):
    assert upload(client, data).status_code == code


def test_oversized_body_is_refused(client, checkpoint, monkeypatch):
    monkeypatch.setattr(detect, "MAX_UPLOAD_BYTES", 1000)
    assert upload(client, b"x" * 1500).status_code == 413     # read by the handler
    assert upload(client, b"x" * 200_000).status_code == 413  # cut off while arriving
    assert checkpoint[1] == []


def test_oversized_dimensions_are_refused_from_the_header(client, checkpoint, monkeypatch, tmp_path):
    monkeypatch.setattr(detect, "MAX_PIXELS", 64 * 64 - 1)
    assert upload(client, png()).status_code == 413
    assert upload(client, tiff(tmp_path)).status_code == 413


def test_missing_checkpoint_is_explained(client, monkeypatch, tmp_path):
    monkeypatch.setattr(detect, "CHECKPOINT", tmp_path / "none.pt")
    r = upload(client, tiff(tmp_path))
    assert r.status_code == 503 and "no detection checkpoint" in r.json()["detail"]
    assert client.get("/api/detection/gallery").json()["canUpload"] is False


def test_sidecar_sets_bands_and_a_file_without_them_is_refused(client, checkpoint, tmp_path):
    path, calls = checkpoint
    path.with_suffix(".json").write_text(json.dumps({"bands": [2], "normalization_db": [[-30, -10]], "threshold": 0.5}))
    assert upload(client, tiff(tmp_path)).status_code == 422
    assert upload(client, png()).status_code == 422
    body = upload(client, tiff(tmp_path, bands=2)).json()
    tile, cfg = calls[0]
    assert tile[0, 0] == -40.0  # band 2, not band 1
    assert cfg.ranges == [(-30.0, -10.0)]
    assert body["geometry"]["areaPx"] == 0  # 0.4 is under the sidecar's threshold

    path.with_suffix(".json").write_text('{"bands": []}')
    assert upload(client, tiff(tmp_path)).status_code == 503


def test_other_sites_cannot_use_the_api(client, checkpoint):
    evil = {"Origin": "https://example.com"}
    assert upload(client, png(), headers=evil).status_code == 403
    assert "access-control-allow-origin" not in client.get("/api/cases", headers=evil).headers
    mine = {"Origin": "http://localhost:3000"}
    assert upload(client, png(), headers=mine).status_code == 200
    assert client.get("/api/health", headers=mine).headers["access-control-allow-origin"] == mine["Origin"]


def test_gallery_lists_failures_without_local_paths(client):
    r = client.get("/api/detection/gallery")
    tiles = r.json()["tiles"]
    assert len(tiles) == 10 and sum(t["label"] != "oil" for t in tiles) == 4
    assert "D:" not in r.text and "\\\\" not in r.text
    assert all(client.get(url).status_code == 200 for t in tiles for url in t["images"].values())
    assert client.get("/api/detection/gallery/..%2Fsummary/raw.png").status_code == 404
