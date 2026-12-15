"""Walking-prompt compiler: rambling speech -> a structured, buildable brief.

Deterministic, dependency-free, privacy-first: the literal transcript is only
kept when ``save_transcript=True``. Ambiguous names and numbers are preserved
verbatim with a confirm flag instead of being guessed at.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from voxbox.brain.brief_signals import (
    _AFFIRM_RE,
    _RUN_RE,
    _SENTENCE_RE,
    classify,
    confirm_flags,
    context_list,
    dedupe,
    detect_completion,
    process_sentences,
    scope_for,
)

__all__ = [
    "MAX_READ_BACK_WORDS",
    "Brief",
    "compile_brief",
    "detect_completion",
    "is_confirmed",
    "read_back",
    "to_markdown",
]

MAX_READ_BACK_WORDS = 120


@dataclass
class Brief:
    objective: str = ""
    background: list[str] = field(default_factory=list)
    requirements: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    relevant_projects: list[str] = field(default_factory=list)
    existing_implementation: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    acceptance_criteria: list[str] = field(default_factory=list)
    parallel_assignments: list[dict[str, Any]] = field(default_factory=list)
    confirm_flags: list[dict[str, str]] = field(default_factory=list)
    corrections: list[str] = field(default_factory=list)
    completion: str | None = None
    transcript: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def compile_brief(
    transcript: str,
    context: dict[str, Any] | None = None,
    *,
    save_transcript: bool = False,
) -> Brief:
    """Compile a rambling transcript into a structured brief (pure function)."""
    context = dict(context or {})
    raw_sentences = [
        chunk.strip()
        for chunk in _SENTENCE_RE.split(str(transcript or ""))
        if chunk.strip()
    ]

    kept, corrections = process_sentences(raw_sentences)
    if not kept:
        return Brief(
            corrections=corrections,
            completion=detect_completion(transcript),
            transcript=str(transcript) if save_transcript else None,
        )

    objective, groups = classify(kept)
    projects = context_list(context, "projects")
    mentioned = [
        project
        for project in projects
        if re.search(rf"\b{re.escape(project)}\b", transcript or "", re.IGNORECASE)
    ]
    assignments = [
        {
            "id": f"agent-{index}",
            "task": text,
            "scope": scope_for(text),
            "depends_on": [],
        }
        for index, text in enumerate((groups["requirements"] or [objective])[:5], start=1)
    ]

    return Brief(
        objective=objective.strip(),
        background=dedupe(groups["background"]),
        requirements=dedupe(groups["requirements"]),
        constraints=dedupe(context_list(context, "constraints") + groups["constraints"]),
        relevant_projects=mentioned,
        existing_implementation=dedupe(
            context_list(context, "existing_implementation") + groups["existing"]
        ),
        open_questions=dedupe(groups["open_questions"]),
        acceptance_criteria=dedupe(groups["acceptance"]),
        parallel_assignments=assignments,
        confirm_flags=confirm_flags(kept, projects),
        corrections=corrections,
        completion=detect_completion(transcript),
        transcript=str(transcript) if save_transcript else None,
    )


def read_back(brief: Brief) -> str:
    """Speakable summary, guaranteed under ~120 words."""
    parts: list[str] = []
    if brief.objective:
        parts.append(f"Goal: {brief.objective.rstrip('.')}.")
    if brief.requirements:
        parts.append(
            "Need: " + "; ".join(item.rstrip(".") for item in brief.requirements[:3]) + "."
        )
    if brief.constraints:
        parts.append(
            "Constraints: "
            + "; ".join(item.rstrip(".") for item in brief.constraints[:2])
            + "."
        )
    if brief.open_questions:
        parts.append("Open: " + brief.open_questions[0].rstrip(".") + ".")
    if brief.confirm_flags:
        flagged = ", ".join(flag["text"] for flag in brief.confirm_flags[:2])
        parts.append(f"Confirm: {flagged}.")

    text = " ".join(parts) or "Nothing to run yet."
    while len(text.split()) > MAX_READ_BACK_WORDS and len(parts) > 1:
        parts.pop()
        text = " ".join(parts)
    words = text.split()
    if len(words) > MAX_READ_BACK_WORDS:
        text = " ".join(words[:MAX_READ_BACK_WORDS])
    return text


def is_confirmed(brief: Brief, reply: str) -> bool:
    """Explicit go-ahead? Ambiguous briefs need a run/save word, not just "yeah"."""
    text = str(reply or "").strip()
    if not text:
        return False
    if detect_completion(text):
        return True
    if brief.confirm_flags:
        return bool(_RUN_RE.search(text))
    return bool(_AFFIRM_RE.match(text))


def to_markdown(brief: Brief) -> str:
    lines = ["# Walking brief", "", "## Objective", brief.objective or "(unstated)"]

    def section(title: str, items: list[str], bullet: str = "- ") -> None:
        lines.extend(["", f"## {title}"])
        entries = [f"{bullet}{item}" for item in items] or ["- (none)"]
        lines.extend(entries)

    section("Background", brief.background)
    section("Requirements", brief.requirements)
    section("Constraints", brief.constraints)
    section("Relevant projects", brief.relevant_projects)
    section("Existing implementation", brief.existing_implementation)
    section("Open questions", brief.open_questions)
    section("Acceptance criteria", brief.acceptance_criteria)
    lines += ["", "## Suggested parallel agents"]
    lines += [
        f"- {item['id']} ({item['scope']}): {item['task']}"
        for item in brief.parallel_assignments
    ] or ["- (none)"]
    lines += ["", "## Confirm before building"]
    lines += [
        f"- {flag['text']} — {flag['reason']}" for flag in brief.confirm_flags
    ] or ["- (none)"]
    if brief.corrections:
        lines += ["", "## Corrections applied"]
        lines += [f"- {item}" for item in brief.corrections]
    if brief.completion:
        lines += ["", f"Completion phrase: {brief.completion}"]
    if brief.transcript is not None:
        lines += ["", "## Transcript (saved)", brief.transcript]
    return "\n".join(lines)
