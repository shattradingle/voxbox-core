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
