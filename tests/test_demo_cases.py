"""Tests for demo_data/ and how the backend chooses between real and demo files."""

import importlib.util
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import main
from common.geo import haversine_km
from test_api import vessel, write_case

REPO_ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("build_demo_cases", REPO_ROOT / "scripts" / "build_demo_cases.py")
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)

CASES = ("ow0001", "ow0002")


def load(kind, slug):
    return json.loads((REPO_ROOT / "demo_data" / f"{kind}_{slug}.json").read_text(encoding="utf-8"))


def centroid(source):
    ends = [t[-1] for t in source["tracks"]]
    return tuple(sum(p[i] for p in ends) / len(ends) for i in (0, 1))


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)  # as on a fresh clone
    return TestClient(main.app)


def test_rebuilding_gives_the_committed_files(tmp_path):
    first = demo.build(tmp_path / "a")
    second = demo.build(tmp_path / "b")
    for a, b in zip(first, second, strict=True):
        assert a.read_bytes() == b.read_bytes()
        assert a.read_text(encoding="utf-8") == (REPO_ROOT / "demo_data" / a.name).read_text(encoding="utf-8")


@pytest.mark.parametrize("slug,to_origin,between_winds", [("ow0001", 12.9, 7.23), ("ow0002", 31.4, 11.75)])
def test_recovered_tracks_agree_with_the_committed_dashboard(slug, to_origin, between_winds):
    drift = load("drift", slug)
    for s in drift["sources"]:
        for tracks in (s["tracks"], s["forecast_tracks"]):
            assert len(tracks) == 50 and {len(t) for t in tracks} == {25}
    era5, ncep = (centroid(s) for s in drift["sources"])
    assert haversine_km(tuple(drift["detection_point"]), era5) == pytest.approx(to_origin, abs=0.1)
    assert haversine_km(era5, ncep) == pytest.approx(between_winds, abs=0.1)


@pytest.mark.parametrize("slug", CASES)
def test_every_demo_vessel_is_fictional(slug):
    r = load("vessel_ranking", slug)
    assert r["data_mode"] == "demo" and r["n_candidates"] == len(r["pool"]) == 60
    assert all(v["vessel_id"].startswith("DEMO-") for v in r["pool"] + r["ranking"])
    assert all(v["ship_name"].startswith("Demo Vessel ") and v["mmsi"] == v["vessel_id"] for v in r["ranking"])


def test_fresh_clone_serves_two_demo_cases(client):
    cases = client.get("/api/cases").json()
    assert [c["dataMode"] for c in cases] == ["demo", "demo"]
    assert all(c["notice"] == main.DEMO_NOTICE and c["rankedCandidates"] for c in cases)
    assert "GFW" not in json.dumps([c["rankedCandidates"] for c in cases])


def test_real_file_takes_priority_and_is_not_mixed_with_demo(client, tmp_path):
    write_case(tmp_path, [vessel(1)])
    real, other = client.get("/api/cases").json()
    assert real["dataMode"] == "real" and real["notice"] is None
    assert [v["name"] for v in real["rankedCandidates"]] == ["Test Vessel 1"]
    assert other["dataMode"] == "demo"

    (tmp_path / "vessel_ranking_ow0001.json").unlink()
    alone = client.get("/api/cases/ow-0001").json()
    assert alone["dataMode"] == "real" and alone["rankedCandidates"] == [] and alone["topLead"] is None


def test_demo_map_has_demo_vessels_only(client):
    html = client.get("/api/cases/ow-0001/classic-map").text
    assert main.DEMO_NOTICE in html and "Demo Vessel" in html
    assert "Vessel A" not in html


def test_demo_cases_show_both_stress_test_outcomes(client):
    one, two = client.get("/api/cases").json()
    assert one["stability"]["scenarios"] == 500 and one["stability"]["poolSize"] == 60
    assert one["stability"]["scope"] == "among all 60 vessels scored"
    assert one["stability"]["stableLeadId"] == "DEMO-0007" and one["topLead"]["id"] != "DEMO-0007"
    assert two["stability"]["hasStableLead"] is False
    assert all(v["stability"]["against"] for v in two["rankedCandidates"][:3])


def test_real_file_without_a_pool_says_so(client, tmp_path):
    write_case(tmp_path, [vessel(1), vessel(2)])
    assert client.get("/api/cases/ow-0001").json()["stability"]["scope"] == "among the 2 saved leads"


@pytest.mark.parametrize("slug,case_id", [("ow0001", "ow-0001"), ("ow0002", "ow-0002")])
def test_track_endpoint_ends_match_the_case_file(client, slug, case_id):
    t = client.get(f"/api/cases/{case_id}/tracks").json()
    assert (t["hoursBack"], t["hoursForward"]) == (24, 24)
    for got, saved in zip(t["sources"], load("drift", slug)["sources"], strict=True):
        assert {len(p) for p in got["paths"]} == {49}
        assert [p[0] for p in got["paths"]] == saved["final_positions"]
        assert [p[-1] for p in got["paths"]] == saved["forecast_final_positions"]
        assert [p[24] for p in got["paths"]] == [q[0] for q in saved["tracks"]]
