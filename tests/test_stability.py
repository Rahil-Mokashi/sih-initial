"""Tests for src/attribution/stability.py on made-up tracks and vessels."""

import time

import numpy as np
import pytest

from attribution.stability import explain, pool_from_ranking, ranks, sample_scenarios, stress_test

DETECTED = "2019-01-02T00:00:00+00:00"
ALL_DAY = ("2019-01-01T00:00:00Z", "2019-01-02T00:00:00Z")
LAST_WEEK = ("2018-12-26T00:00:00Z", "2018-12-26T02:00:00Z")


def drift(n_particles=50):
    def source(slope):
        return {"tracks": [[[33.0 - 0.005 * h, 33.0 + slope * h + 0.0001 * p] for h in range(25)]
                           for p in range(n_particles)]}
    return {"detection_time_utc": DETECTED, "hours_back": 24, "sources": [source(0.001), source(-0.001)]}


def ship(vid, lon=33.0, lat=33.0, when=ALL_DAY, intentional=None):
    return {"vessel_id": vid, "ais_gap_count": 0 if intentional is None else 1,
            "ais_gap_intentional": intentional, "records": [[lon, lat, *when]]}


def far(n, km_step=0.02):
    return [ship(f"far-{i:02d}", lon=33.4 + km_step * i, when=LAST_WEEK) for i in range(n)]


def test_same_seed_gives_the_same_result():
    pool = [ship("a"), *far(8)]
    assert stress_test(drift(), pool) == stress_test(drift(), pool)
    assert stress_test(drift(), pool, seed=1) != stress_test(drift(), pool, seed=2)


def test_input_order_does_not_matter():
    pool = [ship("a"), ship("b", lon=33.1, intentional=True), *far(8)]
    assert stress_test(drift(), pool) == stress_test(drift(), pool[::-1])


def test_dominant_vessel_stays_first():
    r = stress_test(drift(), [ship("near"), *far(10)])
    row = r["vessels"]["near"]
    assert (row["top_count"], row["rank_p10"], row["rank_p90"]) == (r["scenarios"], 1, 1)
    assert r["stable_lead"] == "near"


def test_gap_only_vessel_drops_when_the_bonus_is_removed():
    others = [ship(f"n{i}", lon=33.30 + 0.001 * i, when=LAST_WEEK) for i in range(6)]
    gapped = ship("gap", lon=33.32, when=LAST_WEEK, intentional=True)  # a little worse on distance
    row = stress_test(drift(), [gapped, *others])["vessels"]["gap"]
    assert row["rank_median"] == 1 and row["rank_median_without_gap"] == 7
    assert row["top_count_without_gap"] < row["top_count"]
    against = explain(row, 500)["against"]
    assert any("when the AIS gap is ignored" in s for s in against)
    assert any("may not overlap" in s for s in against)


def test_identical_vessels_share_a_result():
    v = stress_test(drift(), [ship("twin-1"), ship("twin-2"), *far(5)])["vessels"]
    assert v["twin-1"] == v["twin-2"] and v["twin-1"]["rank_p90"] == 1


def test_ties_share_the_better_rank():
    assert ranks(np.array([[0.2, 0.1, 0.1, 0.3]])).tolist() == [[3, 1, 1, 4]]


def test_no_stable_lead_when_nothing_reaches_half():
    pool = [ship(f"same-place-{i}", lon=32.92,
                 when=(f"2019-01-01T{2 * i:02d}:00:00Z", f"2019-01-01T{2 * i + 1:02d}:00:00Z")) for i in range(9)]
    r = stress_test(drift(), pool)
    assert max(v["top_count"] for v in r["vessels"].values()) < 250
    assert r["stable_lead"] is None


def test_empty_pool():
    r = stress_test(drift(), [])
    assert (r["vessels"], r["stable_lead"], r["pool_size"]) == ({}, None, 0)


def test_best_of_several_records_counts():
    two = {**ship("two", lon=35.0, when=LAST_WEEK)}
    two["records"] = two["records"] + ship("x")["records"]
    v = stress_test(drift(), [two, ship("one"), *far(3)])["vessels"]
    assert v["two"] == v["one"]


def test_release_place_and_time_come_from_the_same_point_on_a_track():
    d = drift(n_particles=1)
    s = sample_scenarios(d)
    back = np.round((np.datetime64("2019-01-02T00").astype("datetime64[h]").astype(int)) - s["time"])
    assert back.min() == 6 and back.max() == 24
    assert s["lon"] == pytest.approx(33.0 - 0.005 * back)


def test_ranking_file_without_a_pool_uses_its_saved_leads():
    ranking = {"ranking": [{"vessel_id": "a", "lon": 33.0, "lat": 33.0, "entry_timestamp": ALL_DAY[0],
                            "exit_timestamp": ALL_DAY[1], "ais_gap_count": 0, "ais_gap_intentional": None}]}
    rows, label = pool_from_ranking(ranking)
    assert label == "among the 1 saved leads" and stress_test(drift(), rows)["pool_size"] == 1


def test_a_thousand_vessels_finish_in_time():
    rng = np.random.default_rng(0)
    pool = [ship(f"v{i:04d}", lon=x, lat=y) for i, (x, y) in enumerate(rng.uniform(32, 34, (1000, 2)))]
    start = time.perf_counter()
    stress_test(drift(), pool)
    took = time.perf_counter() - start
    print(f"\n500 scenarios x 1000 vessels: {took:.2f} s")
    assert took < 5
