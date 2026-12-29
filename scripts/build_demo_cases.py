"""
Builds demo_data/, the two cases a fresh clone can open with no API keys,
GPU or dataset.

Two parts, kept apart on purpose:
  - Drift tracks and slick outlines are this project's real output. They are
    read back out of the committed src/dashboard/output_anon/ maps, as text;
    nothing in those pages is executed.
  - Vessels are invented here from a fixed seed. No ship, name, number or
    position comes from AIS, and the anonymised real vessels in those maps are
    not read. A few are placed by hand so the cases show something: in ow-0001
    one vessel stays near the drift path for hours, in ow-0002 several fit
    about equally well.

The invented vessels are ranked by the real scoring code. Running this twice
gives identical files.

Usage: python scripts/build_demo_cases.py [output_dir]
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
from attribution.score_vessels import DATE_WINDOW_DAYS, PAD_DEG, build_ranking  # noqa: E402

MAP_DIR = REPO_ROOT / "src" / "dashboard" / "output_anon"
OUT_DIR = REPO_ROOT / "demo_data"
SEED = 26143
N_VESSELS = 60
GRID_DEG = 0.01  # GFW's HIGH resolution cell, which real records are snapped to

# Hand-placed vessels: number -> (km east, km north of the modelled origin,
# [(start, end) hours after the assumed release], gap hours, gap km, intentional)
CASES = {
    "ow-0001": {
        "map": "map.html",
        "min_lat": None,
        "placed": {
            7: ((4.0, 1.5), [(-1, 6), (6, 13), (13, 20)], None),
            23: ((13.0, -9.0), [(2, 5)], (41.0, 96.0, True)),
            31: ((-8.0, 12.0), [(9, 12)], None),
            44: ((19.0, 6.0), [(-6, -2)], (9.5, 22.0, False)),
            52: ((6.0, -16.0), [(15, 19)], None),
        },
    },
    "ow-0002": {
        "map": "map_ow0002.html",
        "min_lat": 31.62,  # keeps invented vessels north of the Nile Delta coast
        "placed": {
            4: ((9.0, 7.0), [(-3, 1)], None),
            12: ((30.0, 16.0), [(8, 10)], None),
            19: ((30.0, 14.0), [(15, 19)], None),
            28: ((-14.0, 10.0), [(0, 3)], (27.0, 58.0, True)),
            36: ((18.0, 22.0), [(4, 7)], None),
            41: ((29.0, 4.0), [(12, 14)], None),
            57: ((17.0, 27.0), [(6, 9)], (6.0, 11.0, False)),
        },
    },
}
VESSEL_TYPES = ["CARGO", "CARGO", "TANKER", "BUNKER", "FISHING", "PASSENGER", "OTHER"]


# --- drift: read back from the committed maps -------------------------------

def _one(pattern: str, text: str) -> str:
    found = re.findall(pattern, text)
    if len(found) != 1:
        raise ValueError(f"expected one match for {pattern!r}, found {len(found)}")
    return found[0]


def _tracks(html: str, layer: str) -> list[list[list[float]]]:
    """Every polyline in one named layer, as [lon, lat] points (Leaflet stores [lat, lon])."""
    group = _one(rf'"{re.escape(layer)}"\s*:\s*(feature_group_[0-9a-f]+)', html)
    lines = re.findall(
        rf"L\.polyline\(\s*(\[\[.*?\]\]),\s*\{{[^}}]*\}}\s*\)\.addTo\({group}\);", html,
    )
    return [[[round(lon, 6), round(lat, 6)] for lat, lon in json.loads(line)] for line in lines]


def _spread(points: list[list[float]]) -> tuple[list[float], float, float]:
    n = len(points)
    mean = [sum(p[i] for p in points) / n for i in (0, 1)]
    std = [math.sqrt(sum((p[i] - mean[i]) ** 2 for p in points) / n) for i in (0, 1)]
    return [round(m, 6) for m in mean], round(std[0], 6), round(std[1], 6)


def recover_drift(case_id: str, path: Path) -> dict:
    html = path.read_text(encoding="utf-8")  # newlines normalised, so the hash is the same on Windows
    when, place = re.search(
        r"<b>Detection \(" + case_id + r"\)</b><br>[^<]*<br>([^<]+)<br>Sentinel-1 · ([^<]+)<", html,
    ).groups()
    (south, west), (north, east) = json.loads(_one(r"L\.rectangle\(\s*(\[\[.*?\]\]),", html))
    lat, lon = json.loads(re.search(r"L\.marker\(\s*(\[[^\]]+\]),", html).group(1))

    sources = []
    for name in ("ERA5", "NCEP/NCAR"):
        back = _tracks(html, f"{name}: raw particle tracks (50)")
        fwd = _tracks(html, f"{name}: raw forecast tracks (forward, 24h)")
        ends, fwd_ends = [t[-1] for t in back], [t[-1] for t in fwd]
        centroid, lon_std, lat_std = _spread(ends)
        f_centroid, f_lon_std, f_lat_std = _spread(fwd_ends)
        sources.append({
            "name": name, "centroid": centroid, "lon_std": lon_std, "lat_std": lat_std,
            "tracks": back, "final_positions": ends, "wind_snapshot": [],
            "forecast_centroid": f_centroid, "forecast_lon_std": f_lon_std, "forecast_lat_std": f_lat_std,
            "forecast_tracks": fwd, "forecast_final_positions": fwd_ends,
        })
    return {
        "data_mode": "demo",
        "recovered_from": path.relative_to(REPO_ROOT).as_posix(),
        "recovered_sha256": hashlib.sha256(html.encode("utf-8")).hexdigest(),
        "case": case_id,
        "detection_point": [lon, lat],
        "detection_bbox": {"lon_range": [west, east], "lat_range": [south, north]},
        "detection_time_utc": when,
        "geo_context": place,
        "hours_back": len(sources[0]["tracks"][0]) - 1,
        "hours_forward": len(sources[0]["forecast_tracks"][0]) - 1,
        "n_particles": len(sources[0]["tracks"]),
        "sources": sources,
    }


# --- vessels: invented ------------------------------------------------------

def _snap(deg: float) -> float:
    return round(round(deg / GRID_DEG) * GRID_DEG, 2)


def invent_vessels(case_id: str, drift: dict, origin_time: datetime) -> tuple[list[dict], dict]:
    spec = CASES[case_id]
    rng = random.Random(f"{SEED}-{case_id}")
    o_lon, o_lat = drift["sources"][0]["centroid"]
    d_lon, d_lat = drift["detection_point"]
    south = max(d_lat - PAD_DEG, spec["min_lat"] or -90)
    km_lat, km_lon = 111.2, 111.2 * math.cos(math.radians(o_lat))

    records, gaps = [], {}
    for n in range(1, N_VESSELS + 1):
        vid = f"DEMO-{n:04d}"
        placed = spec["placed"].get(n)
        if placed:
            (east, north), windows, gap = placed
            spots = [(o_lon + east / km_lon + 0.01 * i, o_lat + north / km_lat, a, b)
                     for i, (a, b) in enumerate(windows)]
        else:
            # Background traffic: a straight pass through the box at some point
            # in the search period.
            lon, lat = rng.uniform(d_lon - PAD_DEG, d_lon + PAD_DEG), rng.uniform(south, d_lat + PAD_DEG)
            heading, step_deg = rng.uniform(0, 2 * math.pi), rng.uniform(0.1, 0.4)
            start = rng.uniform(-24 * DATE_WINDOW_DAYS, 24 * DATE_WINDOW_DAYS)
            spots = []
            for i in range(rng.randint(1, 5)):
                x, y = lon + i * step_deg * math.cos(heading), lat + i * step_deg * math.sin(heading)
                if i == 0 or (abs(x - d_lon) < PAD_DEG and south < y < d_lat + PAD_DEG):
                    spots.append((x, y, start + 2 * i, start + 2 * i + 1))
            gap = (round(rng.uniform(4, 60), 1), round(rng.uniform(5, 150), 1), rng.random() < 0.3) \
                if rng.random() < 0.08 else None
        vtype = rng.choice(VESSEL_TYPES)
        for lon, lat, a, b in spots:
            entry, exit_ = (
                (origin_time + timedelta(hours=h)).replace(minute=0, second=0, microsecond=0) for h in (a, b)
            )
            records.append({
                "vesselId": vid, "mmsi": vid, "imo": None, "shipName": f"Demo Vessel {n:02d}",
                "flag": None, "vesselType": vtype, "lon": _snap(lon), "lat": _snap(lat),
                "entryTimestamp": entry.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "exitTimestamp": exit_.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "date": entry.date().isoformat(), "hours": round(b - a, 1),
            })
        if gap:
            hours, km, intentional = gap
            gaps[vid] = [{"gap": {"durationHours": hours, "distanceKm": km, "intentionalDisabling": intentional}}]
    return records, gaps


def build(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for case_id, spec in CASES.items():
        drift = recover_drift(case_id, MAP_DIR / spec["map"])
        origin_time = datetime.fromisoformat(drift["detection_time_utc"]) - timedelta(hours=drift["hours_back"])
        records, gaps = invent_vessels(case_id, drift, origin_time)
        ranking = {
            "data_mode": "demo",
            "seed": SEED,
            **build_ranking(case_id, tuple(drift["sources"][0]["centroid"]), origin_time, records, gaps),
        }
        slug = case_id.replace("-", "")
        for name, data in ((f"drift_{slug}.json", drift), (f"vessel_ranking_{slug}.json", ranking)):
            path = out_dir / name
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
            written.append(path)
    return written


if __name__ == "__main__":
    for p in build(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_DIR):
        print(f"wrote {p} ({p.stat().st_size / 1000:.0f} kB)")
