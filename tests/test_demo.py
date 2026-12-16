"""Tests for the text-only intent parser and silent demo."""
from __future__ import annotations

import json
import subprocess
import sys

from voxbox_core import demo
from voxbox_core.silent import classify_text


def test_intent_parser_covers_core_commands():
    assert classify_text("what time is it") == {"intent": "time", "args": {}}
    assert classify_text("stop") == {"intent": "stop", "args": {}}
    assert classify_text("set a timer for 5 minutes") == {
        "intent": "timer_set", "args": {"seconds": 300, "label": ""}
    }
    assert classify_text("set a timer for 2 hours called tea") == {
        "intent": "timer_set", "args": {"seconds": 7200, "label": "tea"}
    }
    assert classify_text("how far from the library")["intent"] == "how_far"
    assert classify_text("route to the market") == {
        "intent": "route", "args": {"dest": "the market"}
    }
    assert classify_text("bus to the station") == {
        "intent": "transit", "args": {"dest": "the station"}
    }
    assert classify_text("write me a poem about rain") == {"intent": "general", "args": {}}
    assert classify_text("") == {"intent": "empty", "args": {}}


def test_async_demo_components_work_offline(tmp_path):
    import asyncio

    mem = demo.memory_demo(tmp_path)
    assert mem["clean"] == {"trust": "TRUST_AUTO", "quarantined": False}
    assert mem["poisoned"]["quarantined"] is True
    assert mem["added"] is True and mem["duplicate_rejected"] is True
    assert mem["provenance_len"] == 64

    safety = asyncio.run(demo.safety_demo(tmp_path))
    assert safety["destructive_blocked_without_token"] is True
    assert safety["audit_chain_valid"] is True
    assert safety["audit_entries"] >= 3

    protocol = asyncio.run(demo.bus_and_protocol_demo(tmp_path))
    assert protocol["drain_order"] == ["CardFrame", "TextFrame"]
    assert protocol["interrupted"] is True
    assert protocol["interrupt_remaining"] == ["InterruptionFrame"]
    assert protocol["idempotency_first_seen"] is False
    assert protocol["idempotency_replay_seen"] is True


def test_cli_json_and_text(capsys):
    assert demo.main(["--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["safety"]["audit_chain_valid"] is True
    assert data["protocol"]["idempotency_replay_seen"] is True
    assert demo.main([]) == 0
    text = capsys.readouterr().out
    assert "silent demo" in text
    assert "no microphone" in text
    assert "protocol" in text


def test_module_entrypoint_offline():
    proc = subprocess.run(
        [sys.executable, "-m", "voxbox_core.demo", "--json"],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(proc.stdout)["memory"]["clean"]["quarantined"] is False
