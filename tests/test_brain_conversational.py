"""Conversational intelligence layer tests: language.py, Tier0 integration, router, corrections."""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from voxbox.brain import language
from voxbox.brain.organizer import Organizer
from voxbox.brain.router import BrainRouter
from voxbox.brain.tier0 import Tier0Router
from voxbox.brain.types import BrainContext


class FakeGeoHost:
    """Records tool calls and returns a canned geo result (no real MCP transport)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def has_tool(self, name: str) -> bool:
        return bool(name)

    async def call_tool(self, name: str, args: dict, **_kw) -> SimpleNamespace:
        self.calls.append((name, dict(args)))
        return SimpleNamespace(
            summary=f"12 minutes to {args.get('destination', '')}".strip(),
            state={"map_url": "https://maps.test/?lat=51.5&lon=-0.12", "destination": args.get("destination", "")},
            card=None,
            ok=True,
        )


# --- Tier0 geo paraphrases with a pinned destination -----------------------

_GEO_PARAPHRASES = [
    ("how far from tesco?", "how_far", "tesco", None),
    ("how long until tesco?", "how_far", "tesco", None),
    ("am i anywhere near tesco?", "how_far", "tesco", None),
    ("what's the nearest tesco?", "how_far", "tesco", None),  # nearest maps to how_far tool
    ("how long would it take me to get there?", "how_far", "Tesco", None),  # pinned
    ("how far now?", "how_far", "Tesco", None),  # pinned
    ("how much further?", "how_far", "Tesco", None),  # pinned
    ("could i walk it?", "route", "Tesco", "walk"),  # pinned
    ("what about walking?", "route", "Tesco", "walk"),  # pinned
    ("is it worth getting a bus?", "transit", "Tesco", None),  # pinned
    ("what if i ran?", "route", "Tesco", "walk"),  # pinned
]


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance,expected_tool,expected_dest,expected_mode", _GEO_PARAPHRASES)
async def test_geo_paraphrases_route_via_tier0_with_pinned_destination(
    utterance: str, expected_tool: str, expected_dest: str, expected_mode: str | None
) -> None:
    host = FakeGeoHost()
    router = Tier0Router(mcp_host=host)
    router.trips.destination = "Tesco"
    router.trips.label = "Tesco"

    res = await router.try_handle(BrainContext(transcript=utterance))

    assert res is not None, f"Tier0 missed: {utterance}"
    assert res.intent == "quick_geo"
    tool, args = host.calls[-1]
    assert tool == expected_tool, f"{utterance!r} -> {tool!r}, expected {expected_tool!r}"
    assert args["destination"] == expected_dest
    if expected_mode is not None:
        assert args["mode"] == expected_mode


@pytest.mark.asyncio
async def test_rerun_followup_reuses_last_intent_with_new_destination() -> None:
    host = FakeGeoHost()
    router = Tier0Router(mcp_host=host)

    await router.try_handle(BrainContext(transcript="how far from library"))
    res = await router.try_handle(BrainContext(transcript="same thing but for london."))

    assert res is not None
    assert host.calls[-1] == ("how_far", {"destination": "london"})


# --- Controls --------------------------------------------------------------

_CONTROLS = [
    ("stop", "stop", "control"),
    ("that's it", "stop", "control"),
    ("wait", "wait", "control"),
    ("continue", "continue", "control"),
    ("keep working", "keep_working", "control"),
    ("hold that thought", "hold", "control"),
    ("back to what we were saying", "back", "control"),
    ("go deeper", "deeper", "control"),
    ("screen", "screen", "control"),
    ("desktop", "desktop", "control"),
    ("later", "later", "control"),
    ("never mind", "never_mind", "control"),
    ("what did you just do", "repeat", "control"),
    ("less of that", "less", "preference"),
]


@pytest.mark.parametrize("utterance,expected_action,expected_kind", _CONTROLS)
def test_controls_parse_to_structured_objects(utterance: str, expected_action: str, expected_kind: str) -> None:
    ctrl = language.parse_control(utterance)
    assert ctrl is not None, f"missing control: {utterance}"
    assert ctrl.action == expected_action
    assert ctrl.kind == expected_kind


@pytest.mark.asyncio
async def test_tier0_controls_actionable_and_non_actionable() -> None:
    router = Tier0Router()

    # Actionable: replay last reply.
    router.remember_reply(spoken="It's 14 minutes walking.", full_text="It's 14 minutes walking along High St.")
    rep = await router.try_handle(BrainContext(transcript="what did you just do"))
    assert rep is not None and rep.intent == "repeat" and "14 minutes" in rep.spoken

    # Actionable: expand last reply (go deeper -> details).
    det = await router.try_handle(BrainContext(transcript="go deeper"))
    assert det is not None and det.intent == "details" and "High St" in det.full_text

    # Non-actionable: canonical intent/action, no crash, nothing spoken.
    less = await router.try_handle(BrainContext(transcript="less of that"))
    assert less is not None and less.intent == "preference" and less.action == "less"
    wait = await router.try_handle(BrainContext(transcript="wait"))
    assert wait is not None and wait.intent == "control_wait" and wait.action == "wait"
    assert wait.spoken == ""


# --- Corrections -----------------------------------------------------------

_CORRECTIONS = [
    ("actually six", "correction: six", "number"),
    ("actually six pm", "correction: six pm", "time"),
    ("no, friday", "correction: friday", "date"),
    ("make that tomorrow", "correction: tomorrow", "date"),
    ("i meant the bigger one", "correction: the bigger one", "choice"),
]


@pytest.mark.parametrize("utterance,expected_canonical,expected_kind", _CORRECTIONS)
def test_corrections_rewrite_to_canonical(utterance: str, expected_canonical: str, expected_kind: str) -> None:
    corr = language.parse_correction(utterance)
    assert corr is not None, f"missing correction: {utterance}"
    assert corr.canonical == expected_canonical
    assert corr.kind == expected_kind
    assert language.rewrite_correction(utterance) == expected_canonical
    assert corr.repair()["kind"] == expected_kind


def test_correction_no_duplicate_slot(tmp_path) -> None:
    org = Organizer(tmp_path / "org.db")
    try:
        org.handle("remind me to call mom at 5 pm")
        canonical = language.rewrite_correction("actually six pm")
        assert canonical is not None
        reply = org.handle(canonical)
        assert reply is not None  # Organizer handled the correction (matched _CORRECT_RE)

        conn = sqlite3.connect(str(tmp_path / "org.db"))
        try:
            n = conn.execute(
                "SELECT COUNT(*) FROM schedules WHERE kind = 'reminder' AND status = 'active'"
            ).fetchone()[0]
        finally:
            conn.close()
        assert n == 1, "correction must update the last reminder, not create a duplicate"
    finally:
        org.close()


# --- Follow-ups ------------------------------------------------------------

_FOLLOWUPS = [
    ("and tomorrow?", "slot_repair", "date", "tomorrow"),
    ("the other one.", "slot_repair", "candidate", "other"),
    ("nah, closer.", "slot_repair", "candidate", "closer"),
    ("five minutes earlier.", "slot_repair", "time", "-five minutes"),
    ("same thing but for london.", "rerun", None, None),
]


@pytest.mark.parametrize("utterance,expected_kind,expected_slot,expected_value", _FOLLOWUPS)
def test_followups_parse(utterance: str, expected_kind: str, expected_slot: str | None, expected_value: str | None) -> None:
    fu = language.parse_followup(utterance)
    assert fu is not None, f"missing followup: {utterance}"
    assert fu.kind == expected_kind
    if expected_slot is not None:
        assert fu.slot == expected_slot
        assert fu.value == expected_value
    else:
        assert fu.destination == "london"


# --- Router classification keeps quick local commands in Tier0 -------------


def test_router_keeps_quick_local_commands_in_tier0() -> None:
    router = BrainRouter(tier0=Tier0Router())
    quick = [
        "how far now?",
        "could i walk it?",
        "what's the nearest tesco?",
        "is it worth getting a bus?",
        "actually six pm",
        "less of that",
        "what time is it",
        "stop",
    ]
    for phrase in quick:
        assert router.classify(BrainContext(transcript=phrase)).tier == 0, phrase

    # Conversational questions still go to the fast LLM lane.
    assert router.classify(BrainContext(transcript="what is the capital of japan")).tier == 1


# --- Map assistance: meetup/Agenda context, nearest vs pinned, modes, backup, disruption ---


class MapGeoHost:
    """Deterministic read-only geo tool host for map-planning scenarios."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.refreshed = False
        self.leave_fail = False

    def has_tool(self, name: str) -> bool:
        return name in {
            "search_place", "place_hours", "leave_by", "route", "how_far", "transit",
        }

    async def call_tool(self, name: str, args: dict, **_kw) -> SimpleNamespace:
        self.calls.append((name, dict(args)))
        if name == "search_place":
            return SimpleNamespace(
                ok=True,
                state={
                    "query": args.get("query"),
                    "places": [
                        {"name": "Far Cafe", "distance_m": 420, "lat": 51.501, "lon": -0.12},
                        {"name": "Near Cafe", "distance_m": 90, "lat": 51.500, "lon": -0.12},
                    ],
                },
                summary="found 2 places",
                card=None,
            )
        if name == "route":
            return SimpleNamespace(
                ok=True,
                state={"destination": args.get("destination"), "mode": args.get("mode", "walk"), "duration_min": 20.0, "distance_m": 1600},
                summary="20 minutes walking.",
                card=None,
            )
        if name == "place_hours":
            dest = str(args.get("destination", ""))
            return SimpleNamespace(
                ok=True,
                state={
                    "destination": dest,
                    "hours_known": True,
                    "open_at_arrival": True,
                    "closes_at": "22:00",
                    "freshness": "checked now",
                },
                summary=f"{dest} is open until 22:00.",
                card=None,
            )
        if name == "leave_by":
            if self.leave_fail:
                return SimpleNamespace(ok=False, state={}, summary="Maps didn't respond. Try again.", card=None)
            if args.get("refresh"):
                self.refreshed = True
            state = {
                "destination": args.get("destination"),
                "arrive_by": args.get("arrive_by"),
                "mode": args.get("mode"),
                "buffer_min": args.get("buffer_min"),
                "feasible": True,
                "leave_by": "14:45",
                "slack_min": 12.0,
                "disruptions": [],
                "freshness": "fresh",
            }
            if args.get("refresh"):
                state["slack_min"] = 4.0
                state["leave_by"] = "14:50"
                state["disruptions"] = ["Minor delays on the bus"]
            return SimpleNamespace(ok=True, state=state, summary="you can make it", card=None)
        return SimpleNamespace(ok=False, state={}, summary="unsupported", card=None)


def _meetup(**overrides):
    from voxbox.brain.map_assistant import MeetupContext

    base = {
        "title": "Project meetup",
        "destination": "Station Square",
        "arrive_by": "15:30",
        "backup_spot": "Backup Cafe",
        "pinned_food_spot": "Pinned Cafe",
        "cuisine": "food",
        "food_minutes": 15,
        "spare_minutes": 5,
        "cost_note": "about £8-12",
        "agenda_source": "synthetic agenda",
        "as_of": "today",
    }
    base.update(overrides)
    return MeetupContext(**base)


@pytest.mark.asyncio
async def test_map_food_plan_nearest_vs_pinned_and_running_vs_walking() -> None:
    meetup = _meetup()
    nearest_host = MapGeoHost()
    nearest_router = Tier0Router(mcp_host=nearest_host, meetup_provider=lambda: meetup)
    nearest = await nearest_router.try_handle(
        BrainContext(transcript="can I grab the nearest food before meeting them?")
    )
    assert nearest is not None and nearest.intent == "map_plan"
    assert "Near Cafe" in nearest.spoken and "Pinned Cafe" not in nearest.spoken
    assert nearest.card is not None and nearest.card.payload["pinned"] is False
    assert any(name == "search_place" for name, _ in nearest_host.calls)

    pinned_host = MapGeoHost()
    pinned_router = Tier0Router(mcp_host=pinned_host, meetup_provider=lambda: meetup)
    pinned = await pinned_router.try_handle(
        BrainContext(transcript="can I grab food before meeting them?")
    )
    assert pinned is not None and pinned.intent == "map_plan"
    assert "Pinned Cafe" in pinned.spoken
    assert pinned.card is not None and pinned.card.payload["pinned"] is True
    assert all(name != "search_place" for name, _ in pinned_host.calls)

    walk = await pinned_router.try_handle(BrainContext(transcript="what if I walk?"))
    assert walk is not None and "Walking route" in walk.spoken
    assert any(name == "route" and args.get("mode") == "walk" for name, args in pinned_host.calls)
    run = await pinned_router.try_handle(BrainContext(transcript="what if I ran?"))
    assert run is not None and "Running that route" in run.spoken
    assert "versus 20.0 min walking" in run.spoken
    route_calls = [args for name, args in pinned_host.calls if name == "route"]
    assert len(route_calls) == 2 and all(args.get("mode") == "walk" for args in route_calls)


@pytest.mark.asyncio
async def test_map_plan_backup_spare_and_disruption_recompute() -> None:
    meetup = _meetup()
    host = MapGeoHost()
    router = Tier0Router(mcp_host=host, meetup_provider=lambda: meetup)
    first = await router.try_handle(BrainContext(transcript="can I grab food before meeting them?"))
    assert first is not None
    first_leave = [args for name, args in host.calls if name == "leave_by"][-1]
    assert first_leave["buffer_min"] == 20 and first_leave["refresh"] is False
    assert first_leave["mode"] == "best"

    walk = await router.try_handle(BrainContext(transcript="what if I walk?"))
    assert walk is not None
    walk_leave = [args for name, args in host.calls if name == "leave_by"][-1]
    assert walk_leave["mode"] == "walk"

    backup = await router.try_handle(
        BrainContext(transcript="actually the backup spot, and I need ten minutes spare")
    )
    assert backup is not None
    assert "Backup Cafe" in backup.spoken
    assert "25 min buffer" in backup.spoken
    assert backup.card is not None and backup.card.payload["spot"] == "Backup Cafe"
    assert backup.card.payload["spare_minutes"] == 10
    backup_leave = [args for name, args in host.calls if name == "leave_by"][-1]
    assert backup_leave["buffer_min"] == 25

    disruption = await router.try_handle(
        BrainContext(transcript="then there's a service disruption on the bus")
    )
    assert disruption is not None
    assert host.refreshed is True
    assert "Minor delays on the bus" in disruption.spoken
    assert "slack 4 min" in disruption.spoken or "14:50" in disruption.spoken
    assert disruption.card is not None and disruption.card.payload["disruptions"]


@pytest.mark.asyncio
async def test_map_plan_clarifies_missing_context_and_missing_data() -> None:
    missing = Tier0Router(mcp_host=MapGeoHost())
    res = await missing.try_handle(
        BrainContext(transcript="can I grab food before meeting them?")
    )
    assert res is not None
    assert "Which meeting" in res.spoken

    meetup = _meetup(backup_spot=None, pinned_food_spot=None, cost_note=None)
    host = MapGeoHost()
    router = Tier0Router(mcp_host=host, meetup_provider=lambda: meetup)
    started = await router.try_handle(BrainContext(transcript="can I grab food before meeting them?"))
    assert started is not None and "Near Cafe" in started.spoken
    no_backup = await router.try_handle(BrainContext(transcript="actually the backup spot"))
    assert no_backup is not None and "backup spot" in no_backup.spoken.lower()
    assert "Which place" in no_backup.spoken
    assert "don't have cost data" in started.spoken


@pytest.mark.asyncio
async def test_map_plan_snapshot_restores_after_restart(tmp_path) -> None:
    meetup = _meetup()
    first_host = MapGeoHost()
    router = Tier0Router(mcp_host=first_host, meetup_provider=lambda: meetup)
    started = await router.try_handle(BrainContext(transcript="can I grab food before meeting them?"))
    assert started is not None and "Pinned Cafe" in started.spoken
    saved = router.reply_snapshot()
    assert saved["map_plan"] is not None
    assert saved["map_plan"]["meetup"]["destination"] == "Station Square"

    from voxbox.brain.organizer import Organizer

    organizer = Organizer(tmp_path / "organizer.db")
    organizer.state_set("last_reply", {"saved_at": 1000.0, **saved})
    persisted = organizer.state_get("last_reply")
    organizer.close()
    assert persisted is not None and persisted["map_plan"]["spot"] == "Pinned Cafe"

    restored_host = MapGeoHost()
    restored = Tier0Router(mcp_host=restored_host, meetup_provider=lambda: meetup)
    restored.restore_reply_snapshot(persisted)
    followup = await restored.try_handle(BrainContext(transcript="what if I walk?"))
    assert followup is not None and "Walking route" in followup.spoken
    assert any(name == "route" and args.get("mode") == "walk" for name, args in restored_host.calls)
    leave = [args for name, args in restored_host.calls if name == "leave_by"][-1]
    assert leave["destination"] == "Station Square" and leave["mode"] == "walk"

    malformed = Tier0Router(mcp_host=MapGeoHost(), meetup_provider=lambda: meetup)
    malformed.restore_reply_snapshot({"map_plan": {"meetup": {"bad": 1}, "spot": "x", "mode": "walk"}})
    assert malformed.map_assistant.plan is None
