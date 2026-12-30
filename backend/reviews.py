"""
A log of what people thought about each lead.

One SQLite table that only grows: changing your mind adds a row, and triggers
in the database refuse updates and deletes. There is no login, so an entry
says when, not who. Keep the server on localhost.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

DB_PATH = Path(os.environ.get("REVIEWS_DB", Path(__file__).resolve().parent.parent / "data" / "reviews.sqlite3"))
NOTE_MAX = 1000
# Deliberately no status that says a vessel did it.
STATUSES = ("needs more evidence", "unlikely", "worth follow-up")

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS reviews (
    id         INTEGER PRIMARY KEY,
    case_id    TEXT NOT NULL,
    vessel_id  TEXT NOT NULL,
    status     TEXT NOT NULL CHECK (status IN {STATUSES}),
    note       TEXT NOT NULL CHECK (length(note) <= {NOTE_MAX}),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS reviews_by_vessel ON reviews (case_id, vessel_id, id);
CREATE TRIGGER IF NOT EXISTS reviews_no_update BEFORE UPDATE ON reviews
BEGIN SELECT RAISE(ABORT, 'reviews are append-only'); END;
CREATE TRIGGER IF NOT EXISTS reviews_no_delete BEFORE DELETE ON reviews
BEGIN SELECT RAISE(ABORT, 'reviews are append-only'); END;
"""

router = APIRouter()


class NewReview(BaseModel):
    vesselId: str = Field(min_length=1, max_length=200)
    status: Literal["needs more evidence", "unlikely", "worth follow-up"]
    note: str = Field(default="", max_length=NOTE_MAX)


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=5)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    return db


def add(case_id: str, review: NewReview) -> dict:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(connect()) as db, db:
        row_id = db.execute(
            "INSERT INTO reviews (case_id, vessel_id, status, note, created_at) VALUES (?, ?, ?, ?, ?)",
            (case_id, review.vesselId, review.status, review.note.strip(), now),
        ).lastrowid
        return _out(db.execute("SELECT * FROM reviews WHERE id = ?", (row_id,)).fetchone())


def history(case_id: str) -> list[dict]:
    """Newest first."""
    with closing(connect()) as db:
        return [_out(r) for r in db.execute("SELECT * FROM reviews WHERE case_id = ? ORDER BY id DESC", (case_id,))]


def _out(r: sqlite3.Row) -> dict:
    return {"id": r["id"], "vesselId": r["vessel_id"], "status": r["status"], "note": r["note"], "createdAt": r["created_at"]}


def status_check() -> dict:
    try:
        with closing(connect()) as db:
            db.execute("BEGIN IMMEDIATE")  # takes the write lock, writes nothing
            db.rollback()
            count = db.execute("SELECT count(*) FROM reviews").fetchone()[0]
        return {"name": "Review log", "state": "ok", "detail": f"Writable, {count} entr{'y' if count == 1 else 'ies'}"}
    except (sqlite3.Error, OSError):
        return {"name": "Review log", "state": "missing", "detail": "Cannot be written, so reviews will not be saved"}


@router.get("/api/cases/{case_id}/reviews")
def list_reviews(case_id: str):
    return history(case_id)


@router.post("/api/cases/{case_id}/reviews", status_code=201)
def add_review(case_id: str, review: NewReview):
    from backend.main import load_case  # main imports this module

    _, ranking, _ = load_case(case_id)
    if ranking is None or review.vesselId not in {v["vessel_id"] for v in ranking["ranking"]}:
        raise HTTPException(404, "That vessel is not a lead in this case")
    return add(case_id, review)
