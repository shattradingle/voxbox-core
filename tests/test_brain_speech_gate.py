"""TDD tests for voxbox.brain.speech_gate: gateForSpeech(), secret redaction, DashBus CardFrame."""

from __future__ import annotations

import pytest

from voxbox.brain.speech_gate import (
    SECRET_RES,
    gateForSpeech,
    redact_secrets,
    strip_for_speech,
)
from voxbox.protocol.bus import DashBus
from voxbox.protocol.frames import CardFrame


def test_speech_gate_redacts_secrets() -> None:
    sk_tok = "sk-" + "proj-" + ("a" * 32)
    gh_tok = "gh" + "p_" + ("B" * 36)
    jwt_tok = (
        "eyJ"
        + "hbGciOiJIUzI1NiJ9."
        + "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        + "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    )
    bearer_tok = "Bearer " + ("Z" * 32)
    raw = (
        f"Here is your key {sk_tok} and GitHub {gh_tok}. "
        f"Also JWT {jwt_tok} and auth {bearer_tok}."
    )
    bus = DashBus()
    res = gateForSpeech(raw, dash_bus=bus)

    assert len(SECRET_RES) >= 5
    assert res.redacted_count >= 4
    for leak in (sk_tok, gh_tok, jwt_tok, "Z" * 20):
        assert leak not in res.spoken
        assert leak not in res.full_text
    assert "[redacted]" in res.spoken
    # If card was emitted, card must also never contain secrets
    if res.card is not None:
        assert sk_tok not in res.card.summary
        assert sk_tok not in str(res.card.payload)


def test_speech_gate_strips_markdown_urls_paths_and_caps_sentences() -> None:
    raw = (
        "<think>hidden internal reasoning</think>"
        "# Summary\n"
        "Check **this link** at [docs](https://example.org/guide) or https://example.org/raw.\n"
        "The config lives at /etc/voxbox/config.yaml and ~/notes/todo.md.\n"
        "```python\nprint('should not be read aloud')\n```\n"
        "First sentence is clear. Second sentence gives context. "
        "Third sentence wraps up nicely. Fourth sentence should be cut off. Fifth too."
    )
    bus = DashBus()
    sub = bus.subscribe()
    try:
        res = gateForSpeech(raw, max_sentences=3, dash_bus=bus, card_title="Full Answer")
        assert "hidden internal reasoning" not in res.spoken
        assert "https://" not in res.spoken
        assert "/etc/voxbox" not in res.spoken
        assert "```" not in res.spoken
        assert "**" not in res.spoken
        assert "Fourth sentence" not in res.spoken
        assert "Fifth too" not in res.spoken
        assert res.truncated is True
        assert isinstance(res.card, CardFrame)
        assert res.card.title == "Full Answer"
        assert "Fourth sentence" in res.card.payload["full_text"]
        assert len(bus.recent()) == 1
    finally:
        sub.close()


def test_redact_secrets_and_strip_preserves_decimals() -> None:
    cleaned = strip_for_speech("It is 3.5 miles away. Takes about 12.5 minutes.")
    assert "3.5" in cleaned
    assert "12.5" in cleaned
    out, count = redact_secrets("Plain sentence with no secrets.")
    assert out == "Plain sentence with no secrets."
    assert count == 0


@pytest.mark.asyncio
async def test_speech_gate_pushes_card_to_dashbus_subscriber() -> None:
    bus = DashBus()
    async with bus.subscribe() as sub:
        res = gateForSpeech(
            "One. Two. Three. Four.",
            max_sentences=2,
            dash_bus=bus,
            card_kind="detail",
            card_title="Extra",
        )
        assert res.card is not None
        received = await sub.get(timeout=1.0)
        assert received.id == res.card.id
        assert received.kind == "detail"


# ---------------------------------------------------------------------------
# Spoken personality + modifier integration
# ---------------------------------------------------------------------------


def test_speech_gate_applies_default_two_sentence_personality() -> None:
    res = gateForSpeech("Certainly! One. Two. Three. Four.")
    assert res.spoken == "One. Two."
    assert res.full_text.startswith("Certainly!")
    assert res.truncated is True


def test_speech_gate_modifier_shortens_and_how_adds_evidence() -> None:
    short = gateForSpeech("One. Two. Three.", user_text="short version please")
    assert short.spoken == "One."

    how = gateForSpeech(
        "It will rain later.",
        user_text="how do you know?",
        evidence="BBC Weather",
    )
    assert how.spoken.startswith("Based on BBC Weather")

    honest = gateForSpeech("It will rain later.", modifier="how do you know?")
    assert "don't have a fresh source" in honest.spoken


def test_speech_gate_does_not_repeat_user_question() -> None:
    res = gateForSpeech(
        "What's the weather? It's raining and about ten degrees.",
        user_text="What's the weather?",
    )
    assert res.spoken == "It's raining and about ten degrees."


def test_speech_gate_uses_persisted_style_prefs(tmp_path) -> None:
    from voxbox.brain.style import StylePrefs

    prefs = StylePrefs(path=tmp_path / "style.json")
    prefs.set_default_mode("short")
    res = gateForSpeech("One. Two. Three.", prefs=prefs)
    assert res.spoken == "One."
