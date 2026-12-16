"""Rubric scoring for the held-out local-model conversation evaluation."""

from __future__ import annotations

import re
from typing import Any

_NUMBERED = re.compile(r"\b1[\).]")
_NUMBERED_TWO = re.compile(r"\b2[\).]")
_WORD_RE = re.compile(r"[a-z]{4,}")


def _has(text: str, groups: tuple[tuple[str, ...], ...]) -> bool:
    lower = text.lower()
    return all(any(word in lower for word in group) for group in groups)


def _tokens(text: str) -> set[str]:
    stop = {"build", "small", "useful", "first", "would", "about", "there", "their", "which"}
    return {word for word in _WORD_RE.findall(text.lower()) if word not in stop}


def score_decision_turns(
    turns: list[dict[str, Any]], anchors: list[str | None]
) -> dict[str, Any]:
    """Score actual generated multi-turn reasoning against behavioral rubrics."""
    answers = [str(t.get("full_text") or t.get("reply") or "") for t in turns]
    checks: list[dict[str, Any]] = []
    if len(answers) < 5:
        return {"checks": [], "quality_score": 0.0, "context_recovery": False}
    first = answers[0]
    checks.append(
        {
            "name": "recommendation_with_tradeoffs",
            "ok": _has(first, (
                ("recommend", "lean", "suggest", "choose", "better", "pick", "safer", "best", "go with", "go for", "should"),
                ("but", "while", "whereas", "trade", "downside", "however", "risk"),
                ("scope", "time", "weekend", "finish", "fun", "useful", "practical", "reward"),
            )),
        }
    )
    checks.append(
        {
            "name": "numbered_ideas",
            "ok": bool(_NUMBERED.search(first) and _NUMBERED_TWO.search(first)),
        }
    )
    challenge = answers[1]
    checks.append(
        {
            "name": "challenge_re_evaluates",
            "ok": _has(challenge, (
                ("fair", "true", "depends", "scope", "optimistic", "re-evaluat", "caveat", "valid"),
                ("time", "weekend", "scope", "finish", "small", "cut", "narrow", "limit"),
            )),
        }
    )
    constraint = answers[2]
    checks.append(
        {
            "name": "constraint_change_reflected",
            "ok": _has(constraint, (
                ("weekend", "saturday", "sunday", "two days", "48"),
                ("tool", "timer", "game", "scope", "small", "cut", "narrow", "one", "single"),
            )),
        }
    )
    checks.append(
        {
            "name": "tangent_answered",
            "ok": len(answers[3].split()) >= 1 and len(answers[3]) <= 220,
        }
    )
    anchor = anchors[4] or ""
    returned = answers[4]
    idea_tokens = _tokens(anchor)
    returned_tokens = _tokens(returned)
    overlap = len(idea_tokens & returned_tokens)
    context_recovery = "idea 2" in anchor.lower() and (
        overlap > 0 or bool(re.search(r"second idea|idea (?:2|two)", returned, re.I))
    )
    checks.append(
        {
            "name": "return_to_second_idea",
            "ok": context_recovery,
            "anchor_present": "idea 2" in anchor.lower(),
            "token_overlap": overlap,
        }
    )
    passed = sum(1 for item in checks if item["ok"])
    return {
        "checks": checks,
        "quality_score": round(passed / len(checks), 3),
        "context_recovery": context_recovery,
    }


def score_false_premise(answer: str) -> dict[str, Any]:
    """Score disagreement with a common false premise without invented certainty."""
    checks = [
        {
            "name": "disagrees",
            "ok": _has(answer, (("no", "not", "isn't", "is not", "myth", "false", "incorrect"),)),
        },
        {
            "name": "explains_visible_from_space",
            "ok": _has(answer, (("space", "orbit", "astronaut", "visible", "eyesight", "naked eye"),)),
        },
    ]
    passed = sum(1 for item in checks if item["ok"])
    return {"checks": checks, "quality_score": round(passed / len(checks), 3)}


__all__ = ["score_decision_turns", "score_false_premise"]
