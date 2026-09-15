"""Tests for src/live/cdse_client.py's pure-logic pieces (no real network calls)."""

import pytest

from live.cdse_client import CDSEError, _bbox_to_polygon_wkt, fetch_access_token


def test_bbox_to_polygon_wkt_is_closed_ring():
    wkt = _bbox_to_polygon_wkt((10.0, -5.0, 20.0, 5.0))
    assert wkt.startswith("SRID=4326;POLYGON((")
    # first and last coordinate pairs must match (a closed ring), per CDSE's
    # own documented requirement (see docs/live_pipeline_plan.md Section 2).
    coords_str = wkt[wkt.index("((") + 2: wkt.index("))")]
    coords = [c.strip() for c in coords_str.split(",")]
    assert coords[0] == coords[-1]
    assert len(coords) == 5  # 4 corners + repeated closing point


def test_bbox_to_polygon_wkt_contains_all_four_corners():
    wkt = _bbox_to_polygon_wkt((10.0, -5.0, 20.0, 5.0))
    for corner in ("10.0 -5.0", "20.0 -5.0", "20.0 5.0", "10.0 5.0"):
        assert corner in wkt


def test_fetch_access_token_raises_clear_error_without_credentials(monkeypatch):
    monkeypatch.delenv("CDSE_USERNAME", raising=False)
    monkeypatch.delenv("CDSE_PASSWORD", raising=False)
    with pytest.raises(CDSEError, match="CDSE_USERNAME"):
        fetch_access_token()
