"""Evidence-focused trip state: branch pinning, active-journey recompute, honest stop counting."""

import time
from types import SimpleNamespace


from voxbox.brain.trips import Trips


# ---------------------------------------------------------------------------
# Branch / place persistence across follow-ups
# ---------------------------------------------------------------------------


def test_branch_persistence_across_followups():
    trips = Trips()
    trips.candidates = [
        {"name": "Costa", "lat": 51.529, "lon": -0.125, "address": "Argyle Street", "id": "c1", "opening_hours": "Mo-Su 07:00-18:00"},
        {"name": "Costa", "lat": 51.515, "lon": -0.131, "address": "Soho", "id": "c2"},
    ]
    intent = trips.followup("the other one")
    assert intent[0] == "how_far"
    assert intent[1]["destination"] == "51.515,-0.131"
    assert trips.label == "Costa"
    assert trips.place["id"] == "c2"
    assert trips.place["opening_hours"] is None  # honest unknown when the branch has no hours

    take = trips.followup("take me there")
    assert take == ("route", {"destination": "", "mode": "walk"})


def test_run_or_walk_followup_returns_walk_route():
    trips = Trips()
    trips.destination = "Museum"
    for phrase in ("what if i ran", "could i walk it", "what if i walked"):
        assert trips.followup(phrase) == ("route", {"destination": "Museum", "mode": "walk"})


def test_is_it_open_followup_targets_last_place():
    trips = Trips()
    trips.destination = "Library"
    trips.label = "Library"
    assert trips.followup("is it open") == ("place_hours", {"destination": "Library"})

    fresh = Trips()
    assert fresh.followup("is it open") == ("place_hours", {"destination": ""})


# ---------------------------------------------------------------------------
# Active journey recompute / one-time alert
# ---------------------------------------------------------------------------


def _start_feasible_trip(trips, mode="walk"):
    trips.remember(
        "Museum",
        SimpleNamespace(
            ok=True,
            state={
                "feasible": True,
                "slack_min": 14,
                "destination": "Museum",
                "arrive_by": "16:00",
                "mode": mode,
                "buffer_min": 5,
            },
        ),
    )


def test_recompute_alert_fires_once_then_silences():
    trips = Trips()
    _start_feasible_trip(trips)
    assert trips.active_journey() is not None
    now = time.monotonic()
    bad = SimpleNamespace(ok=True, state={"feasible": False, "slack_min": -3})
    alert = trips.recompute_alert(bad, now)
    assert alert is not None
    assert "may not make Museum" in alert
    assert trips.recompute_alert(bad, now + 1) is None  # never repeat after warning
    assert trips.active_journey()["feasible"] is False


def test_recompute_alert_on_slack_drop():
    trips = Trips()
    _start_feasible_trip(trips)
    now = time.monotonic()
    alert = trips.recompute_alert(SimpleNamespace(ok=True, state={"feasible": True, "slack_min": 1}), now)
    assert alert is not None
    assert "slack" in alert
    assert trips.recompute_alert(SimpleNamespace(ok=True, state={"feasible": True, "slack_min": 10}), now + 2) is None


def test_trip_clear_resets_state():
    trips = Trips()
    _start_feasible_trip(trips)
    assert trips.active_journey() is not None
    assert trips.command("cancel trip") == "Trip cleared."
    assert trips.active_journey() is None
    assert trips.place is None
    assert trips.recompute_alert(SimpleNamespace(ok=True, state={"feasible": False}), time.monotonic()) is None


# ---------------------------------------------------------------------------
# Two-stops-before: honest refusal vs matched transit + reliable fix
# ---------------------------------------------------------------------------


def test_stop_count_honest_refusal_without_matched_transit():
    trips = Trips()
    assert "don't have live stop progress" in trips.command("tell me two stops before")


def test_stop_count_requires_matched_transit_stops_and_reliable_fix():
    trips = Trips()
    trips.remember(
        "Museum",
        SimpleNamespace(
            ok=True,
            state={
                "feasible": True,
                "slack_min": 10,
                "destination": "Museum",
                "arrive_by": "16:00",
                "mode": "transit",
                "buffer_min": 5,
                "stops": ["Alpha", "Beta", "Gamma", "Museum"],
            },
        ),
    )
    # No reliable fix yet -> honest refusal, even with stop data.
    assert "don't have live stop progress" in trips.command("tell me two stops before")

    # A fresh, accurate fix enables the stop watch.
    assert trips.update(dict(lat=51, lon=-1, accuracy_m=10, ts_ms=time.time() * 1000))
    assert "I'll count stops" in trips.command("tell me two stops before")


def test_stop_count_stale_fix_rejected():
    trips = Trips()
    trips.remember(
        "Museum",
        SimpleNamespace(
            ok=True,
            state={
                "feasible": True,
                "slack_min": 10,
                "destination": "Museum",
                "arrive_by": "16:00",
                "mode": "transit",
                "buffer_min": 5,
                "stops": ["Alpha", "Beta", "Gamma", "Museum"],
            },
        ),
    )
    stale = dict(lat=51, lon=-1, accuracy_m=10, ts_ms=(time.time() - 200) * 1000)
    assert not trips.update(stale)
    assert trips.fix is None
    assert "don't have live stop progress" in trips.command("tell me two stops before")
