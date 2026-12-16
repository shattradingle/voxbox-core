import time

from voxbox.brain.world import (
    anything_before_i_go,
    have_i_got_time,
    should_i_leave,
    what_now,
    WorldModel,
)


class Clock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _scene(now: float) -> dict:
    return {
        "time": {
            "ts": now,
            "weekday": "Wed",
            "next_commitment": "lecture",
            "next_commitment_at": now + 1800,
            "free_minutes": 25,
        },
        "location": {
            "ts": now,
            "lat": 51.5,
            "lon": -0.1,
            "place": "library",
            "accuracy_m": 12,
            "probable_destination": "campus",
            "eta_minutes": 18,
        },
        "activity": {
            "ts": now,
            "state": "walking",
            "headphones_connected": True,
            "music_playing": False,
            "in_call": False,
            "attention": "route",
        },
        "work": {
            "ts": now,
            "active_projects": ["voxbox"],
            "running_agents": ["a", "b"],
            "blocked_agents": 1,
            "outstanding_decisions": ["pick a db", "ship tests"],
        },
        "personal": {
            "ts": now,
            "priorities": ["college"],
            "deadlines": ["essay friday"],
            "unresolved_commitments": ["email tutor"],
        },
        "environment": {"ts": now, "weather": "overcast", "battery_pct": 64, "network": "wifi"},
    }


def test_snapshot_metadata_and_values_are_built_from_providers():
    now = 1_000_000.0
    model = WorldModel(_scene(now), clock=lambda: now)
    snap = model.snapshot()
    assert snap["at"] == now
    for name in ("time", "location", "activity", "work", "personal", "environment"):
        assert snap[name]["fresh"] is True, name
        assert snap[name]["source"] == f"provider:{name}"
        assert snap[name]["age_s"] == 0
        assert snap[name]["confidence"] == 1.0
    assert snap["location"]["value"]["place"] == "library"
    assert snap["work"]["value"]["running_agents"] == 2
    assert snap["activity"]["value"]["state"] == "walking"
    line = model.context_line()
    assert "Wed" in line and "heading to campus" in line and "headphones on" in line
    assert "1 agents running" not in line
    assert "2 agents running" in line


def test_stale_fix_is_rejected_by_age_and_helpers_stay_honest():
    now = 1_000_000.0
    payload = _scene(now)
    payload["location"] = {"ts": now - 120, "lat": 51.5, "lon": -0.1, "place": "library"}
    snap = WorldModel(payload, clock=lambda: now).snapshot()
    assert snap["location"]["fresh"] is False
    assert snap["location"]["age_s"] == 120
    assert snap["location"]["value"]["place"] == "library"
    situation = WorldModel(payload, clock=lambda: now).situation()
    assert should_i_leave(situation) == "I don't have fresh location data."


def test_invalid_coordinates_never_become_a_location():
    now = 1_000_000.0
    for bad in (
        {"ts": now, "lat": 99, "lon": 0},
        {"ts": now, "lat": 0, "lon": 0},
        {"ts": now, "lat": 51.5, "lon": -0.1, "accuracy_m": 500},
        {"ts": now, "lat": 51.5},
    ):
        situation = WorldModel({"location": bad}, clock=lambda: now).situation()
        assert situation.location.value is None
        assert situation.location.fresh is False


def test_missing_sections_are_none_and_helpers_say_what_is_missing():
    now = 1_000_000.0
    situation = WorldModel(
        {"time": {"ts": now, "weekday": "Wed"}}, clock=lambda: now
    ).situation()
    assert situation.location.value is None
    assert situation.work.fresh is False
    assert have_i_got_time(situation, 5) == "I don't have fresh calendar data."
    assert what_now(situation).startswith("I don't have fresh")
    assert anything_before_i_go(situation).startswith("I don't have fresh")
    assert situation.context_line().startswith("Wed")


def test_have_i_got_time_answers_from_free_time():
    now = 1_000_000.0
    situation = WorldModel(_scene(now), clock=lambda: now).situation()
    assert have_i_got_time(situation, 20) == "Yes, about 25 minutes free before lecture."
    assert have_i_got_time(situation, 40) == "No, only about 25 minutes before lecture."


def test_should_i_leave_compares_eta_with_next_commitment():
    now = 1_000_000.0
    payload = _scene(now)
    payload["time"]["next_commitment_at"] = now + 900
    payload["location"]["eta_minutes"] = 20
    assert should_i_leave(WorldModel(payload, clock=lambda: now).situation()) == (
        "Yes — leave now for campus."
    )
    payload["time"]["next_commitment_at"] = now + 3600
    payload["location"]["eta_minutes"] = 10
    assert should_i_leave(WorldModel(payload, clock=lambda: now).situation()) == (
        "No — you have about 50 minutes for campus."
    )
    payload["location"].pop("eta_minutes")
    assert should_i_leave(WorldModel(payload, clock=lambda: now).situation()) == (
        "I don't have fresh ETA."
    )


def test_what_now_and_before_you_go_use_fresh_sections():
    now = 1_000_000.0
    situation = WorldModel(_scene(now), clock=lambda: now).situation()
    assert what_now(situation) == "1 agent(s) blocked and need a decision."
    answer = anything_before_i_go(situation)
    assert answer == (
        "Before you go: next up is lecture; 1 unresolved commitment(s); "
        "deadline essay friday; 2 open decision(s)."
    )
    empty = WorldModel(
        {
            "work": {"ts": now, "running_agents": 0, "blocked_agents": 0},
            "personal": {"ts": now},
        },
        clock=lambda: now,
    ).situation()
    assert what_now(empty).startswith("I don't have fresh")
    assert anything_before_i_go(empty) == "Nothing outstanding that I know about."


def test_snapshot_cache_refreshes_only_when_stale():
    clock = Clock(1_000_000.0)
    calls: list[float] = []

    def provider() -> dict:
        calls.append(clock.now)
        return {"ts": clock.now, "weekday": "Wed", "free_minutes": 5}

    model = WorldModel({"time": provider}, max_age_s={"time": 60}, clock=clock)
    assert model.snapshot()["time"]["fresh"] is True
    model.snapshot()
    assert len(calls) == 1
    clock.now += 30
    assert model.snapshot()["time"]["fresh"] is True
    assert len(calls) == 1
    clock.now += 40
    assert model.snapshot()["time"]["fresh"] is True
    assert len(calls) == 2


def test_broken_provider_does_not_break_a_snapshot():
    now = 1_000_000.0

    def broken() -> dict:
        raise RuntimeError("sensor offline")

    snap = WorldModel({"location": broken}, clock=lambda: now).snapshot()
    assert snap["location"]["value"] is None
    assert snap["location"]["fresh"] is False
    assert snap["location"]["source"] is None


def test_future_and_low_confidence_data_is_not_fresh():
    now = 1_000_000.0
    future = WorldModel(
        {"time": {"ts": now + 600, "weekday": "Wed", "free_minutes": 5}},
        clock=lambda: now,
    ).situation()
    assert future.time.fresh is False
    unsure = WorldModel(
        {"activity": {"ts": now, "state": "walking", "confidence": 0.1}},
        clock=lambda: now,
    ).situation()
    assert unsure.activity.fresh is False


def test_time_field_can_derive_weekday_from_snapshot_clock():
    now = 1_000_000.0
    payload = {"time": {"ts": now, "next_commitment": "lecture"}}
    snap = WorldModel(payload, clock=lambda: now).snapshot()
    assert snap["time"]["fresh"] is True
    assert snap["time"]["value"]["next_commitment"] == "lecture"
    situation = WorldModel(payload, clock=lambda: now).situation()
    assert time.strftime("%a", time.localtime(now)) in situation.context_line()
