"""
Ranking stress test: does a lead stay near the top when the assumptions change?

The main ranking uses one origin point, one release time and one hand-picked
set of weights. None of those is known. This re-ranks the vessels under many
seeded scenarios and counts how often each one still lands in the top three.

Each scenario picks, together:
  - a wind source, one particle, and a release time RELEASE_HOURS back along
    that particle's own track, so place and time stay consistent;
  - a distance scale, time scale, distance weight and AIS-gap bonus from the
    ranges below.

The ranges are CHOSEN, not measured. So a count such as "top three in 410 of
500" describes how much the ranking depends on our assumptions. It is not the
probability that a vessel is the source, and must never be shown as one.

Unlike composite_score, scenario scores are not floored at 0. The floor would
tie every vessel whose gap bonus exceeds its base score and make a gap look
like a perfect fit.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from attribution.score_vessels import GAP_ANY_BONUS, GAP_INTENTIONAL_BONUS

N_SCENARIOS = 500
SEED = 26143
TOP_K = 3
RANGES = {
    "release_hours_back": (6, 24),
    "distance_scale_km": (25.0, 100.0),
    "time_scale_hours": (12.0, 48.0),
    "distance_weight": (0.3, 0.7),
    "gap_bonus": (0.0, GAP_INTENTIONAL_BONUS),
}
# A gap GFW does not mark as intentional counts for the same fraction of the
# bonus as in the main score.
UNCLASSIFIED_GAP_SHARE = GAP_ANY_BONUS / GAP_INTENTIONAL_BONUS
# Differences in the average score part smaller than this are not worth calling
# evidence either way.
NOTABLE = 0.02


def _epoch_hours(ts: str) -> float:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp() / 3600


def _haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def sample_scenarios(drift: dict, n: int = N_SCENARIOS, seed: int = SEED) -> dict[str, np.ndarray]:
    """Arrays of length n: where and when the release is, and how to score."""
    rng = np.random.default_rng(seed)
    tracks = np.array([s["tracks"] for s in drift["sources"]], dtype=float)  # source, particle, hour, lon/lat
    lo, hi = RANGES["release_hours_back"]
    back = rng.integers(min(lo, drift["hours_back"]), min(hi, drift["hours_back"]) + 1, n)
    source = rng.integers(0, tracks.shape[0], n)
    particle = rng.integers(0, tracks.shape[1], n)
    where = tracks[source, particle, back]
    return {
        "lon": where[:, 0], "lat": where[:, 1],
        "time": _epoch_hours(drift["detection_time_utc"]) - back,
        "distance_scale": rng.uniform(*RANGES["distance_scale_km"], n),
        "time_scale": rng.uniform(*RANGES["time_scale_hours"], n),
        "distance_weight": rng.uniform(*RANGES["distance_weight"], n),
        "gap_bonus": rng.uniform(*RANGES["gap_bonus"], n),
    }


def ranks(scores: np.ndarray) -> np.ndarray:
    """Rank along each row, lowest score first. Equal scores share the better
    rank (1, 1, 3), so the result never depends on input order."""
    scores = np.round(scores, 9)
    ordered = np.sort(scores, axis=1)
    return np.stack([np.searchsorted(o, s, side="left") for o, s in zip(ordered, scores)]) + 1


def pool_from_ranking(ranking: dict) -> tuple[list[dict], str]:
    """Rows to re-rank, and how to describe them. Older ranking files saved
    only the displayed leads, with one record each."""
    if ranking.get("pool"):
        return ranking["pool"], f"among all {len(ranking['pool'])} vessels scored"
    rows = [
        {
            "vessel_id": v["vessel_id"], "ais_gap_count": v.get("ais_gap_count"),
            "ais_gap_intentional": v.get("ais_gap_intentional"),
            "records": [[v["lon"], v["lat"], v["entry_timestamp"], v["exit_timestamp"]]],
        }
        for v in ranking["ranking"]
    ]
    return rows, f"among the {len(rows)} saved leads"


def stress_test(drift: dict, pool: list[dict], n: int = N_SCENARIOS, seed: int = SEED) -> dict:
    result = {
        "scenarios": n, "seed": seed, "top_k": TOP_K, "pool_size": 0,
        "ranges": {k: list(v) for k, v in RANGES.items()}, "stable_lead": None, "vessels": {},
    }
    pool = sorted((v for v in pool if v["records"]), key=lambda v: v["vessel_id"])
    if not pool:
        return result

    sc = {k: a[:, None] for k, a in sample_scenarios(drift, n, seed).items()}
    rec = [(i, r) for i, v in enumerate(pool) for r in v["records"]]
    first = np.flatnonzero(np.diff([i for i, _ in rec], prepend=-1))  # each vessel's first record column
    lon, lat = (np.array([r[k] for _, r in rec], dtype=float) for k in (0, 1))
    entry, exit_ = (np.array([_epoch_hours(r[k]) for _, r in rec]) for k in (2, 3))

    km = _haversine_km(sc["lon"], sc["lat"], lon, lat)
    hours = np.maximum(np.maximum(entry - sc["time"], sc["time"] - exit_), 0)
    distance = sc["distance_weight"] * np.minimum(km / sc["distance_scale"], 1)
    time = (1 - sc["distance_weight"]) * np.minimum(hours / sc["time_scale"], 1)

    # As in score_vessels(): each vessel is judged on its best record.
    base = np.minimum.reduceat(distance + time, first, axis=1)
    is_best = distance + time == np.repeat(base, np.diff(np.append(first, len(rec))), axis=1)
    distance = np.minimum.reduceat(np.where(is_best, distance, np.inf), first, axis=1)
    time = base - distance

    share = np.array([
        1.0 if v.get("ais_gap_intentional") else UNCLASSIFIED_GAP_SHARE if v.get("ais_gap_count") else 0.0
        for v in pool
    ])
    gap = sc["gap_bonus"] * share
    with_gap, without_gap = ranks(base - gap), ranks(base)

    def effect(part: np.ndarray) -> np.ndarray:
        """Average advantage over the middle vessel. Positive lifts the lead."""
        return (np.median(part, axis=1, keepdims=True) - part).mean(axis=0)

    effects = {"distance": effect(distance), "time": effect(time), "ais_gap": gap.mean(axis=0)}
    top, top_no_gap = (with_gap <= TOP_K).sum(axis=0), (without_gap <= TOP_K).sum(axis=0)
    p10, p50, p90 = np.percentile(with_gap, [10, 50, 90], axis=0, method="inverted_cdf")
    p50_no_gap = np.percentile(without_gap, 50, axis=0, method="inverted_cdf")
    for i, v in enumerate(pool):
        result["vessels"][v["vessel_id"]] = {
            "top_count": int(top[i]), "top_count_without_gap": int(top_no_gap[i]),
            "rank_p10": int(p10[i]), "rank_median": int(p50[i]), "rank_p90": int(p90[i]),
            "rank_median_without_gap": int(p50_no_gap[i]),
            "effects": {k: round(float(e[i]), 4) for k, e in effects.items()},
        }
    result["pool_size"] = len(pool)
    if top.max() * 2 >= n:
        best = max(range(len(pool)), key=lambda i: (top[i], -p50[i]))
        result["stable_lead"] = pool[best]["vessel_id"]
    return result


def explain(row: dict, scenarios: int) -> dict[str, list[str]]:
    """Plain sentences for and against a lead, from one vessel's result."""
    e = row["effects"]
    points: dict[str, list[str]] = {"for": [], "against": []}
    for key, closer, further in (
        ("distance", "Closer to the possible release points than the typical vessel here",
         "Further from the possible release points than the typical vessel here"),
        ("time", "Its records sit nearer the possible release times than is typical",
         "Its records sit further from the possible release times than is typical"),
    ):
        if e[key] > NOTABLE:
            points["for"].append(closer)
        elif e[key] < -NOTABLE:
            points["against"].append(further)
    if e["ais_gap"] > 0:
        points["for"].append("Has an AIS gap in the search period, which the score rewards")
        lost = row["top_count"] - row["top_count_without_gap"]
        if lost > 0:
            points["against"].append(
                f"In the top {TOP_K} {lost} fewer time{'' if lost == 1 else 's'} when the AIS gap is ignored")
        points["against"].append("The gap's start time is unknown, so it may not overlap the release")
    if row["top_count"] * 2 < scenarios:
        points["against"].append(f"Outside the top {TOP_K} in {scenarios - row['top_count']} of {scenarios} scenarios")
    if row["rank_p90"] - row["rank_p10"] >= 5:
        points["against"].append(
            f"Its rank moves a lot with the assumptions, from {row['rank_p10']} to {row['rank_p90']}")
    return points
