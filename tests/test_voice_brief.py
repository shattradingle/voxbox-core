from voxbox.brain.brief import (
    MAX_READ_BACK_WORDS,
    compile_brief,
    detect_completion,
    is_confirmed,
    read_back,
    to_markdown,
)


def test_corrections_scratch_and_filler_removal():
    transcript = (
        "um so i want to build a tool that watches the queue. "
        "it should, like, retry jobs. "
        "scratch that last bit. "
        "actually make the second approach the main one. "
        "you know, it should run offline."
    )
    brief = compile_brief(transcript)
    assert brief.objective.startswith("i want to build a tool that watches the queue")
    assert "um" not in brief.objective.lower()
    assert not any("retry jobs" in item for item in brief.requirements)
    assert any("dropped:" in item and "retry jobs" in item for item in brief.corrections)
    assert any(item.startswith("primary: second approach") for item in brief.corrections)
    assert "use the second approach as the main one" in brief.requirements
    assert any("offline" in item for item in brief.constraints)
    assert brief.transcript is None


def test_ambiguous_names_and_numbers_get_confirm_flags():
    context = {"projects": ["voxbox"]}
    brief = compile_brief(
        "wire it into that thing and use 3 for the limit, then ping Zephyr",
        context,
    )
    flags = {flag["text"].lower() for flag in brief.confirm_flags}
    assert "that thing" in flags
    assert "3" in flags
    assert "zephyr" in flags
    # literal fragment preserved for the follow-up question, not guessed.
    assert "that thing" in brief.requirements[0]
    assert "3" in brief.requirements[0]

    known = compile_brief("ping Zephyr when done", {"projects": ["Zephyr"]})
    assert not any(flag["text"] == "Zephyr" for flag in known.confirm_flags)
    assert known.relevant_projects == ["Zephyr"]


def test_read_back_is_speakable_and_under_budget():
    transcript = " ".join(
        f"i need feature number {index} to work because the old one broke."
        for index in range(1, 12)
    )
    brief = compile_brief(transcript)
    spoken = read_back(brief)
    assert spoken.startswith("Goal:")
    assert len(spoken.split()) <= MAX_READ_BACK_WORDS
    assert read_back(compile_brief("")) == "Nothing to run yet."


def test_markdown_handoff_and_transcript_privacy():
    transcript = "build the queue watcher. make sure it logs drops."
    brief = compile_brief(transcript)
    markdown = to_markdown(brief)
    assert "## Objective" in markdown
    assert "## Requirements" in markdown
    assert "## Acceptance criteria" in markdown
    assert "logs drops" in markdown
    assert "## Transcript" not in markdown

    saved = compile_brief(transcript, save_transcript=True)
    assert saved.transcript == transcript
    assert "## Transcript (saved)" in to_markdown(saved)


def test_explicit_completion_phrases_and_confirmation_gate():
    assert detect_completion("yeah. run it") == "run it"
    assert detect_completion("save and run that prompt") is not None
    assert detect_completion("let's talk about the queue") is None

    plain = compile_brief("build the queue watcher")
    assert is_confirmed(plain, "yeah")
    assert is_confirmed(plain, "yeah. run it")
    assert not is_confirmed(plain, "no")

    ambiguous = compile_brief("use 3 and hook it into that thing")
    assert ambiguous.confirm_flags
    assert not is_confirmed(ambiguous, "yeah")
    assert is_confirmed(ambiguous, "yeah, run it")
