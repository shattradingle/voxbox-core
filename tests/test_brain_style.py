"""TDD tests for spoken personality, modifiers, evidence honesty, and style prefs."""

from __future__ import annotations

from pathlib import Path

from voxbox.brain.style import (
    DEFAULT_PERSONALITY,
    DEFAULT_VERBOSITY,
    Modifier,
    StylePrefs,
    detect_modifier,
    drop_filler,
    lists_to_sentence,
    remove_question_repetition,
    sanitize_spoken,
    shape_spoken,
)


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in text.replace("?", ".").replace("!", ".").split(".") if part.strip()]


def test_default_personality_is_concise_british_and_markup_free() -> None:
    assert "British" in DEFAULT_PERSONALITY
    assert DEFAULT_VERBOSITY == 2
    shaped = shape_spoken("One. Two. Three. Four.")
    assert shaped == "One. Two."
    assert len(_sentences(shaped)) == 2


def test_sanitises_markdown_code_urls_paths_and_coordinates() -> None:
    raw = (
        "# Route\n"
        "Use **bus 42** from [the station](https://example.org/stop) via `route.py`.\n"
        "The log is at /var/log/voxbox/daemon.log and C:\\Temp\\voxbox.log.\n"
        "```python\nprint('never say this')\n```\n"
        "Meet at 51.5074, -0.1278."
    )
    out = sanitize_spoken(raw)
    for leaked in (
        "https://",
        "```",
        "**",
        "# Route",
        "/var/log/voxbox",
        "C:\\Temp",
        "route.py",
        "never say this",
        "51.5074",
        "-0.1278",
    ):
        assert leaked not in out
    assert "bus 42" in out
    assert "latitude" in out
    assert "longitude" in out
    assert "point" in out


def test_markdown_links_keep_label_and_drop_url() -> None:
    out = sanitize_spoken("Read [the docs](https://example.org/a?b=1) then https://raw.example/x.")
    assert "the docs" in out
    assert "https://" not in out
    assert "[" not in out


def test_filler_is_dropped() -> None:
    out = shape_spoken(
        "Certainly! Based on your current location, it's a five minute walk. I hope this helps."
    )
    lowered = out.lower()
    for filler in ("certainly", "based on your current location", "i hope this helps"):
        assert filler not in lowered
    assert "five minute walk" in lowered
    assert drop_filler("Of course! Sure thing, the door is open.").startswith("the door")


def test_question_is_not_repeated() -> None:
    out = remove_question_repetition(
        "What's the weather? It's raining and about ten degrees.", "What's the weather?"
    )
    assert out == "It's raining and about ten degrees."
    assert not remove_question_repetition(
        "You asked about the weather. It is raining.", "weather"
    ).lower().startswith("you asked")


def test_lists_become_one_short_sentence() -> None:
    out = lists_to_sentence("- Milk\n- Eggs\n- Bread")
    assert out == "Milk, Eggs, and Bread."
    assert len(_sentences(out)) == 1
    assert lists_to_sentence("1. Turn left\n2. Walk north") == "Turn left and Walk north."


def test_every_modifier_maps_to_expected_mode() -> None:
    cases = {
        "short version": "short",
        "explain properly": "explain",
        "tell me more": "explain",
        "more": "explain",
        "give me numbers": "numbers",
        "skip ahead": "short",
        "why?": "explain",
        "how do you know?": "how",
        "say that again": "repeat",
        "slower": "slow",
        "just tell me what to do": "step",
        "argue against that": "argue",
    }
    for phrase, mode in cases.items():
        found = detect_modifier(f"Could you {phrase}?")
        assert isinstance(found, Modifier)
        assert found.mode == mode
    assert detect_modifier("what is the time") is None


def test_short_and_explain_and_numbers_modes() -> None:
    assert shape_spoken("One. Two. Three.", mode="short") == "One."
    full = shape_spoken("One. Two. Three. Four.", mode="explain")
    assert _sentences(full) == ["One", "Two", "Three", "Four"]
    numeric = shape_spoken(
        "The price is 12.5 million. It rose 3.5 percent. We have 2 options.",
        mode="numbers",
    )
    assert "12.5" in numeric
    assert "3.5" in numeric
    assert "2 options" in numeric


def test_how_mode_is_honest_about_evidence() -> None:
    grounded = shape_spoken("It will rain.", mode="how", evidence=["BBC Weather", "Met Office"])
    assert grounded.startswith("Based on ")
    assert "BBC Weather" in grounded
    missing = shape_spoken("It will rain.", mode="how")
    assert "don't have a fresh source" in missing


def test_argue_and_step_modes() -> None:
    assert shape_spoken("", mode="argue") == "What should I argue against?"
    arguing = shape_spoken("The plan is too expensive.", mode="argue")
    assert "strongest case against it" in arguing
    assert "too expensive" in arguing
    step = shape_spoken("You should call the landlord. Then confirm by email.", mode="step")
    assert step.startswith("Do this:")
    assert "call the landlord" in step


def test_slower_mode_chunks_into_short_clauses() -> None:
    slow = shape_spoken(
        "Turn left at the lights, walk past the bank, and then take the second right.",
        mode="slow",
    )
    assert slow.count(".") >= 3
    assert ", and then" not in slow


def test_empty_input_is_safe() -> None:
    assert shape_spoken("") == ""
    assert shape_spoken("```\nprint(1)\n```") == ""


def test_style_prefs_persist_and_reverse(tmp_path: Path) -> None:
    path = tmp_path / "style.json"
    prefs = StylePrefs(path=path)
    assert prefs.default_mode() == "default"
    prefs.set_default_mode("short")
    prefs.set_pref("verbosity", 2)

    fresh = StylePrefs(path=path)
    assert fresh.default_mode() == "short"
    assert fresh.get_pref("verbosity") == 2
    assert fresh.inspect()["users"]["default"]["mode"] == "short"
    assert [entry["key"] for entry in fresh.history()] == ["mode", "verbosity"]

    assert fresh.reverse() == {"user": "default", "key": "verbosity", "value": 2}
    assert fresh.get_pref("verbosity") is None
    assert fresh.default_mode() == "short"
