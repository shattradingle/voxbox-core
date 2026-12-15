"""Open, seed and close the private vocabulary used by live ASR."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

from voxbox.brain.speech_repair import repair_short_command
from voxbox.brain.vocabulary import Vocabulary
from voxbox.config import VocabularySettings, VoxboxSettings

logger = logging.getLogger(__name__)

_VOCAB_ERRORS = (sqlite3.Error, OSError, RuntimeError, ValueError)


def seed_vocabulary(vocab: Vocabulary, config: VocabularySettings) -> dict[str, int]:
    """Ingest configured local sources; return added counts per source kind."""
    counts = {"projects": 0, "notes": 0, "places": 0, "people": 0, "abbreviations": 0}
    if config.code_root is not None:
        root = Path(config.code_root).expanduser()
        if root.is_dir():
            counts["projects"] = vocab.ingest_projects(root)
    for raw in config.note_dirs:
        path = Path(raw).expanduser()
        if path.exists():
            counts["notes"] += vocab.ingest_notes(path)
    if config.places:
        counts["places"] = vocab.ingest_places(config.places)
    if config.people:
        counts["people"] = vocab.ingest_people(config.people)
    if config.abbreviations:
        counts["abbreviations"] = vocab.ingest_abbreviations(config.abbreviations)
    return counts


def open_vocabulary(settings: VoxboxSettings | VocabularySettings | None) -> Vocabulary | None:
    """Create the vocabulary store and seed it; return None when disabled or unavailable."""
    if settings is None:
        return None
    if isinstance(settings, VoxboxSettings):
        config = settings.vocabulary
        default_path = settings.data_dir / "vocabulary.db"
    else:
        config = settings
        default_path = Path.home() / ".local/share/voxbox/vocabulary.db"
    if not config.enabled:
        return None
    path = Path(config.db_path or default_path).expanduser()
    try:
        vocab = Vocabulary(path, confidence_threshold=config.confidence_threshold)
        seed_vocabulary(vocab, config)
        return vocab
    except _VOCAB_ERRORS as exc:
        logger.warning("Private vocabulary unavailable (%s): %s", path, exc)
        return None


def close_vocabulary(vocab: Vocabulary | None) -> None:
    if vocab is not None:
        vocab.close()


def correct_transcript(vocab: Vocabulary | None, transcript: str) -> str:
    """Apply confident vocabulary aliases, then repair short noisy list commands."""
    if not transcript:
        return transcript
    corrected = transcript
    if vocab is not None:
        try:
            corrected = vocab.suggest(transcript) or transcript
        except _VOCAB_ERRORS as exc:
            logger.debug("Vocabulary correction skipped: %s", exc)
    return repair_short_command(corrected)
