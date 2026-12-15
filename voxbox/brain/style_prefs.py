"""Per-user spoken style preferences persisted as a small JSON file."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def default_prefs_path() -> Path:
    configured = os.environ.get("VOXBOX_STYLE_PREFS")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".config" / "voxbox" / "style.json"


@dataclass(slots=True)
class StylePrefs:
    """Small JSON-backed store for per-user spoken style preferences."""

    path: Path | None = None

    def __post_init__(self) -> None:
        self.path = Path(self.path).expanduser() if self.path else default_prefs_path()

    def _load_raw(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return {"users": {}, "history": []}
        if not isinstance(data, dict):
            return {"users": {}, "history": []}
        data.setdefault("users", {})
        data.setdefault("history", [])
        return data

    def _save_raw(self, data: Mapping[str, Any]) -> None:
        assert self.path is not None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)

    def get(self, user: str = "default") -> dict[str, Any]:
        raw = self._load_raw()
        users = raw.get("users", {})
        value = users.get(user, {})
        return dict(value) if isinstance(value, dict) else {}

    def get_pref(self, key: str, default: Any = None, *, user: str = "default") -> Any:
        prefs = self.get(user)
        return prefs.get(key, default)

    def set_pref(self, key: str, value: Any, *, user: str = "default") -> dict[str, Any]:
        raw = self._load_raw()
        users = raw.setdefault("users", {})
        prefs = users.setdefault(user, {})
        prefs[key] = value
        history = raw.setdefault("history", [])
        history.append({"user": user, "key": key, "value": value})
        if len(history) > 100:
            del history[:-100]
        self._save_raw(raw)
        return dict(prefs)

    def default_mode(self, *, user: str = "default") -> str:
        mode = self.get_pref("mode", "default", user=user)
        return mode if isinstance(mode, str) else "default"

    def set_default_mode(self, mode: str, *, user: str = "default") -> dict[str, Any]:
        return self.set_pref("mode", mode, user=user)

    def inspect(self) -> dict[str, Any]:
        return self._load_raw()

    def history(self, *, user: str | None = None) -> list[dict[str, Any]]:
        entries = self._load_raw().get("history", [])
        if not isinstance(entries, list):
            return []
        if user is None:
            return list(entries)
        return [e for e in entries if isinstance(e, dict) and e.get("user") == user]

    def reverse(self, *, user: str = "default") -> dict[str, Any] | None:
        """Pop the most recent preference change and return it."""
        raw = self._load_raw()
        history = raw.get("history", [])
        if not isinstance(history, list):
            return None
        for index in range(len(history) - 1, -1, -1):
            entry = history[index]
            if isinstance(entry, dict) and entry.get("user") == user:
                del history[index]
                users = raw.get("users", {})
                user_prefs = users.get(user, {})
                if isinstance(user_prefs, dict):
                    user_prefs.pop(str(entry.get("key")), None)
                self._save_raw(raw)
                return dict(entry)
        return None
