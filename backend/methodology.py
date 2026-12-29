"""
What the app says about its own method, and what is actually on this machine.

The React app used to describe the method in hand-typed prose, and the prose
drifted away from the code (another drift library, a longer time window, far
more particles, different score weights). Everything here is read from the
modules that do the work, so a changed constant changes the screen too.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from attribution import score_vessels as sv

REPO_ROOT = Path(__file__).resolve().parent.parent

LEAD_CAVEAT = (
    "A ranked lead is not evidence of guilt. The source may be a vessel not on this list."
)

# Measured baseline, copied from the report below and checked against its text
# by tests/test_api.py. Not computed here: the evaluation needs the dataset.
DETECTION_BASELINE = {
    "iou": 0.1056,
    "precision": 0.1383,
    "recall": 0.4800,
    "lookalikeFalseAlarmPct": 86.3,
    "cleanOceanFalseAlarmPct": 62.4,
    "threshold": 0.35,
    "validationImages": 386,
    "source": "reports/phaseA/A6_nodata_masking_baseline.md",
}


def _drift_constants() -> dict:
    """advect.py pulls in xarray and the HYCOM client; if those are missing
    the app must still start, so say the constants are unavailable instead of
    falling back to typed-in copies."""
    try:
        from drift import advect
    except ImportError:
        return {"available": False}
    return {
        "available": True,
        "windagePct": advect.WINDAGE * 100,
        "deflectionDeg": advect.DEFLECTION_ANGLE_DEG,
        "integration": "Explicit Euler, one-hour steps",
        "waveDrift": False,
    }


def build_methodology(drift: dict | None) -> dict:
    """`drift` is any loaded case file: it knows its own window and particle count."""
    return {
        "drift": {
            **_drift_constants(),
            "hoursBack": drift["hours_back"] if drift else None,
            "hoursForward": drift.get("hours_forward") if drift else None,
            "particles": drift["n_particles"] if drift else None,
            "windSources": [s["name"] for s in drift["sources"]] if drift else [],
        },
        "scoring": {
            "distanceWeight": sv.DISTANCE_WEIGHT,
            "timeWeight": sv.TIME_WEIGHT,
            "distanceScaleKm": sv.DISTANCE_SCALE_KM,
            "timeScaleHours": sv.TIME_SCALE_HOURS,
            "gapIntentionalBonus": sv.GAP_INTENTIONAL_BONUS,
            "gapAnyBonus": sv.GAP_ANY_BONUS,
            "searchPaddingDeg": sv.PAD_DEG,
            "dateWindowDays": sv.DATE_WINDOW_DAYS,
            "calibrated": False,
        },
        "detection": DETECTION_BASELINE,
        "caveat": LEAD_CAVEAT,
    }


def _mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def file_check(name: str, path: Path, missing: str) -> dict:
    ok = path.exists()
    return {
        "name": name,
        "state": "ok" if ok else "missing",
        "detail": f"Found, last changed {_mtime(path)}" if ok else missing,
    }


# Reached only by the offline pipeline scripts. This app never calls them, so
# it cannot say whether they are up.
EXTERNAL_SERVICES = [
    ("Copernicus Sentinel-1 catalogue", "Used by src/live/ scripts"),
    ("ERA5 wind (Copernicus CDS)", "Used by scripts/export_drift_dashboard_data.py"),
    ("HYCOM ocean currents", "Used by src/drift/currents.py"),
    ("Global Fishing Watch AIS", "Used by src/attribution/gfw_client.py"),
]


def external_checks() -> list[dict]:
    return [{"name": n, "state": "not_checked", "detail": d} for n, d in EXTERNAL_SERVICES]
