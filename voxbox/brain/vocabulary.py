"""Private, local vocabulary learned from personal sources.

Sources are injected paths: project directory names, markdown note/vault
titles, saved places and people, and explicit speech corrections. Everything
persists in a local SQLite file (mode 0600). Secret-looking paths are skipped.
"""

from __future__ import annotations

import contextlib
import difflib
import json
import os
import re
import sqlite3
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from voxbox.brain.vocabulary_ingest import VocabularyIngest
from voxbox.brain.vocabulary_store import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    clean,
)

__all__ = ["DEFAULT_CONFIDENCE_THRESHOLD", "Vocabulary"]

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'_-]*")


def _term_score(key: str, joined: str, tokens: list[str]) -> float:
    if key == joined:
        return 5.0
    if key in joined and len(key) >= 3:
        return 3.0
    if any(key.startswith(token) or token.startswith(key) for token in tokens):
        return 2.0
    if any(
        difflib.SequenceMatcher(None, token, key).ratio() >= 0.85
        for token in tokens
        if len(token) >= 4
    ):
        return 1.0
    return 0.0


class Vocabulary(VocabularyIngest):
    """Weighted private vocabulary with aliases, places and people."""

    @classmethod
    def from_sources(
        cls,
        path: str | Path,
        *,
        code_root: str | Path | None = None,
        note_paths: Iterable[str | Path] = (),
        places: Iterable[str | Mapping[str, Any]] = (),
        people: Mapping[str, str] | Iterable[str] = (),
        abbreviations: Mapping[str, str] | None = None,
        confidence_threshold: int = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> Vocabulary:
        vocab = cls(path, confidence_threshold=confidence_threshold)
        if code_root is not None:
            vocab.ingest_projects(code_root)
        if note_paths:
            vocab.ingest_notes(*note_paths)
        if places:
            vocab.ingest_places(places)
        if people:
            vocab.ingest_people(people)
        if abbreviations:
            vocab.ingest_abbreviations(abbreviations)
        return vocab

    def _term_row(self, token: str) -> sqlite3.Row | None:
        return self._db().execute(
            "SELECT * FROM terms WHERE term = ? COLLATE NOCASE", (token,)
        ).fetchone()

    def lookup(self, token: str) -> dict[str, Any] | None:
        """Resolve a token/alias to its canonical term, honouring the threshold."""
        token = clean(token)
        if not token:
            return None
        row = self._term_row(token)
        if row is not None:
            return {
                "term": row["term"],
                "kind": row["kind"],
                "weight": float(row["weight"]),
                "evidence": int(row["evidence"]),
                "confidence": 1.0,
                "updated_at": float(row["updated_at"]),
                "via_alias": None,
            }
        alias = self._db().execute(
            "SELECT * FROM aliases WHERE alias = ? COLLATE NOCASE", (token,)
        ).fetchone()
        if alias is None:
            return None
        confidence = self._alias_confidence(int(alias["evidence"]))
        if confidence < 1.0:
            return None
        target = self._term_row(str(alias["term"]))
        if target is None:
            return None
        return {
            "term": target["term"],
            "kind": target["kind"],
            "weight": float(target["weight"]),
            "evidence": int(target["evidence"]),
            "confidence": confidence,
            "updated_at": float(target["updated_at"]),
            "via_alias": alias["alias"],
        }

    def rank(self, query: str, *, limit: int = 10) -> list[tuple[str, float]]:
        """Rank known terms against a query; returns ``(term, score)`` pairs."""
        terms = self._db().execute(
            "SELECT term, kind, weight, evidence FROM terms"
        ).fetchall()
        tokens = [token.casefold() for token in _TOKEN_RE.findall(query)]
        if not tokens or not terms:
            return []
        joined = " ".join(tokens)
        scored: list[tuple[str, float]] = []
        for row in terms:
            term = str(row["term"])
            score = _term_score(term.casefold(), joined, tokens)
            if score:
                scored.append((term, round(score * float(row["weight"]), 4)))
        scored.sort(key=lambda item: (-item[1], item[0].casefold()))
        return scored[:limit]

    def _confident_aliases(self) -> list[tuple[str, str]]:
        rows = self._db().execute(
            "SELECT alias, term, evidence FROM aliases ORDER BY LENGTH(alias) DESC"
        ).fetchall()
        return [
            (str(row["alias"]), str(row["term"]))
            for row in rows
            if self._alias_confidence(int(row["evidence"])) >= 1.0
        ]

    def suggest(self, transcript: str) -> str:
        """Apply confident aliases and close known spellings to a transcript."""
        if not transcript:
            return transcript
        text = transcript
        for alias, term in self._confident_aliases():
            pattern = re.compile(rf"(?<![\w]){re.escape(alias)}(?![\w])", re.IGNORECASE)
            text = pattern.sub(term, text)
        known = {
            str(row["term"]): str(row["term"])
            for row in self._db().execute(
                "SELECT term FROM terms WHERE kind != 'term'"
            ).fetchall()
            if len(str(row["term"])) >= 4
        }
        if not known:
            return text
        keys = {term.casefold(): term for term in known}
        lowered = sorted(keys)

        def _fix(match: re.Match[str]) -> str:
            token = match.group(0)
            if token.casefold() in keys:
                return keys[token.casefold()]
            if len(token) < 4:
                return token
            close = difflib.get_close_matches(token.casefold(), lowered, n=1, cutoff=0.88)
            return keys[close[0]] if close else token

        return _TOKEN_RE.sub(_fix, text)

    def export(self) -> dict[str, Any]:
        """Full JSON-friendly dump, suitable for backup or migration."""
        terms = [
            dict(row)
            for row in self._db().execute(
                "SELECT term, kind, weight, evidence, created_at, updated_at "
                "FROM terms ORDER BY term COLLATE NOCASE"
            ).fetchall()
        ]
        aliases = [
            dict(row)
            for row in self._db().execute(
                "SELECT alias, term, evidence, updated_at "
                "FROM aliases ORDER BY alias COLLATE NOCASE"
            ).fetchall()
        ]
        return {"version": 1, "terms": terms, "aliases": aliases}

    def forget(self, token: str) -> int:
        """Delete a term and every alias pointing at it; return rows removed."""
        token = clean(token)
        if not token:
            return 0
        row = self._term_row(token)
        term = str(row["term"]) if row else token
        removed = 0
        with self._db() as conn:
            cur = conn.execute("DELETE FROM aliases WHERE term = ? COLLATE NOCASE", (term,))
            removed += cur.rowcount
            cur = conn.execute("DELETE FROM aliases WHERE alias = ? COLLATE NOCASE", (token,))
            removed += cur.rowcount
            cur = conn.execute("DELETE FROM terms WHERE term = ? COLLATE NOCASE", (term,))
            removed += cur.rowcount
        return removed

    def dump_json(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.export(), indent=2, sort_keys=True), encoding="utf-8")
        with contextlib.suppress(OSError):
            os.chmod(target, 0o600)
