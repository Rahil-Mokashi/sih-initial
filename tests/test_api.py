"""Tests for backend/main.py. Vessels here are made up."""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from attribution import score_vessels as sv
from backend import main
from backend.methodology import DETECTION_BASELINE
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
