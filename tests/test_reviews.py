"""Tests for the append-only review log, against the fictional demo cases."""

import sqlite3
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import main, reviews

URL = "/api/cases/ow-0001/reviews"
REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(reviews, "DB_PATH", tmp_path / "log" / "reviews.sqlite3")
    return TestClient(main.app)


def post(client, **kw):
    return client.post(URL, json={"vesselId": "DEMO-0007", "status": "unlikely", "note": "", **kw})


def test_history_keeps_every_entry_newest_first(client):
    assert client.get(URL).json() == []
    assert post(client, note="first look").status_code == 201
    assert post(client, status="worth follow-up").status_code == 201
    assert [(r["status"], r["note"]) for r in client.get(URL).json()] == [("worth follow-up", ""), ("unlikely", "first look")]
    assert client.get("/api/cases/ow-0002/reviews").json() == []


def test_history_survives_a_restart(client):
    post(client, note="keep me")
    assert TestClient(main.app).get(URL).json()[0]["note"] == "keep me"


def test_sql_in_a_note_is_stored_as_text(client):
    note = "'); DROP TABLE reviews; --"
    post(client, note=note)
    post(client, note="still here")
    assert [r["note"] for r in client.get(URL).json()] == ["still here", note]


def test_note_length_and_status_are_limited(client):
    assert post(client, note="x" * reviews.NOTE_MAX).status_code == 201
    assert post(client, note="x" * (reviews.NOTE_MAX + 1)).status_code == 422
    for status in ("guilty", "confirmed", ""):
        assert post(client, status=status).status_code == 422


def test_unknown_vessel_or_case_is_refused(client):
    assert post(client, vesselId="nobody").status_code == 404
    assert client.post("/api/cases/nope/reviews", json={"vesselId": "DEMO-0007", "status": "unlikely"}).status_code == 404


def test_rows_cannot_be_changed_or_deleted(client):
    post(client)
    db = sqlite3.connect(reviews.DB_PATH)
    for sql in ("UPDATE reviews SET status = 'worth follow-up'", "DELETE FROM reviews"):
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute(sql)
    db.close()


def test_other_sites_cannot_write(client):
    r = client.post(URL, json={"vesselId": "DEMO-0007", "status": "unlikely"}, headers={"Origin": "https://example.com"})
    assert r.status_code == 403 and client.get(URL).json() == []


def test_database_file_is_ignored_by_git():
    r = subprocess.run(["git", "check-ignore", "-q", "data/reviews.sqlite3"], cwd=REPO_ROOT)
    assert r.returncode == 0
