"""Private vocabulary ingest: projects, notes, places, people and corrections."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from voxbox.brain.vocabulary_store import (
    VocabularyStore,
    clean,
    is_secret_name,
    safe_path,
    title_from_markdown,
)


class VocabularyIngest(VocabularyStore):
    """Learns weighted terms and aliases from injected local sources."""

    def ingest_projects(self, code_root: str | Path, *, weight: float = 1.0) -> int:
        root = Path(code_root)
        if not root.is_dir() or not safe_path(root):
            return 0
        added = 0
        for child in sorted(root.iterdir()):
            if not child.is_dir() or is_secret_name(child.name):
                continue
            added += int(self._add_term(child.name, "project", weight))
        return added

    def ingest_notes(self, *paths: str | Path, weight: float = 0.6) -> int:
        files: list[Path] = []
        for raw in paths:
            path = Path(raw)
            if not safe_path(path):
                continue
            if path.is_dir():
                files.extend(sorted(path.rglob("*.md")))
            elif path.is_file():
                files.append(path)
        added = 0
        for path in files:
            if not safe_path(path):
                continue
            title = title_from_markdown(path)
            if title:
                added += int(self._add_term(title, "note", weight))
        return added

    def ingest_places(
        self, places: Iterable[str | Mapping[str, Any]], *, weight: float = 1.5
    ) -> int:
        added = 0
        for item in places:
            if isinstance(item, Mapping):
                name = clean(str(item.get("name") or item.get("place") or ""))
                alias = clean(str(item.get("alias") or ""))
            else:
                name = clean(str(item))
                alias = ""
            if self._add_term(name, "place", weight):
                added += 1
            if alias:
                self._add_alias(alias, name, evidence=self.confidence_threshold)
        return added

    def ingest_people(
        self,
        people: Mapping[str, str] | Iterable[str],
        *,
        weight: float = 1.0,
    ) -> int:
        added = 0
        if isinstance(people, Mapping):
            pairs = [(str(k), str(v)) for k, v in people.items()]
        else:
            pairs = [(str(item), str(item)) for item in people]
        for alias, name in pairs:
            if self._add_term(name, "person", weight):
                added += 1
            if alias and alias.casefold() != name.casefold():
                self._add_alias(alias, name, evidence=self.confidence_threshold)
        return added

    def ingest_abbreviations(
        self, mapping: Mapping[str, str], *, weight: float = 1.0
    ) -> int:
        added = 0
        for alias, full in mapping.items():
            term = clean(str(full))
            if self._add_term(term, "abbrev", weight):
                added += 1
            self._add_alias(str(alias), term, evidence=self.confidence_threshold)
        return added

    def learn_correction(self, heard: str, meant: str) -> float:
        """Increment evidence for ``heard -> meant`` and return its confidence."""
        heard = clean(heard)
        meant = clean(meant)
        if not heard or not meant or heard.casefold() == meant.casefold():
            return 0.0
        self._add_alias(heard, meant)
        row = self._db().execute(
            "SELECT evidence FROM aliases WHERE alias = ? COLLATE NOCASE", (heard,)
        ).fetchone()
        evidence = int(row["evidence"]) if row else 1
        return min(1.0, evidence / float(self.confidence_threshold))

    def _alias_confidence(self, evidence: int) -> float:
        return min(1.0, evidence / float(self.confidence_threshold))
