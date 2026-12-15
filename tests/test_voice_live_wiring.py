"""Live wiring tests: vocabulary into ASR and brief compiler into dictation."""

from __future__ import annotations

import asyncio
import os
import stat

from starlette.testclient import TestClient

from voxbox import daemon_turn
from voxbox.brain.brief import compile_brief
from voxbox.brain.brief_store import BriefStore
from voxbox.brain.vocabulary_live import open_vocabulary
from voxbox.config import VoxboxSettings, load_settings
from voxbox.daemon import VoxboxDaemon
from voxbox.daemon_types import BrainReply, TranscriptEvent


class _FinalSTT:
    def __init__(self, transcript: str) -> None:
        self.transcript = transcript

    async def transcribe_stream(self, _audio_pcm: bytes):
        yield TranscriptEvent(text=self.transcript, is_final=True)


def _make_code_root(tmp_path):
    code = tmp_path / "code"
    (code / "queue-kit").mkdir(parents=True)
    return code


def _vocab_settings(tmp_path, **overrides):
    values = {
        "data_dir": tmp_path / "data",
        "vocabulary": {
            "code_root": _make_code_root(tmp_path),
            "places": ["Library"],
            "abbreviations": {"vx": "voxbox"},
            **overrides,
        },
    }
    return VoxboxSettings(**values)


def test_config_file_loads_vocabulary_section(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith(("VOXBOX_", "ZERO_")):
            monkeypatch.delenv(key, raising=False)
    code = _make_code_root(tmp_path)
    cfg = tmp_path / "voxbox.yaml"
    cfg.write_text(
        f"data_dir: {tmp_path / 'data'}\n"
        f"vocabulary:\n  code_root: {code}\n  places: [Library]\n"
        "  abbreviations:\n    vx: voxbox\n",
        encoding="utf-8",
    )
    settings = load_settings(config_file=cfg)
    assert settings.vocabulary.code_root == code
    assert settings.vocabulary.places == ["Library"]
    assert settings.vocabulary.abbreviations == {"vx": "voxbox"}


def test_open_vocabulary_seeds_configured_sources(tmp_path):
    settings = _vocab_settings(tmp_path)
    vocab = open_vocabulary(settings)
    assert vocab is not None
    try:
        assert vocab.lookup("queue-kit")["kind"] == "project"
        assert vocab.lookup("Library")["kind"] == "place"
        assert vocab.lookup("vx")["term"] == "voxbox"
        assert vocab.suggest("open vx by the libary") == "open voxbox by the Library"
        mode = stat.S_IMODE((tmp_path / "data" / "vocabulary.db").stat().st_mode)
        assert mode == 0o600
    finally:
        vocab.close()


def test_live_asr_corrects_transcript_before_brain(tmp_path, monkeypatch):
    daemon = VoxboxDaemon.from_settings(_vocab_settings(tmp_path))
    seen: list[str] = []

    async def fake(text, _context):
        seen.append(text)
        return BrainReply(text="Done.")

    monkeypatch.setattr(daemon.components.brain, "respond", fake)
    with TestClient(daemon.create_app()) as client:
        daemon.components.stt = _FinalSTT("open vx by the libary")
        client.portal.call(
            daemon_turn._transcribe_and_dispatch, daemon, "s1", b"\x00\x00", 1.0
        )
        client.portal.call(daemon.wait_idle, 2.0)
    assert seen == ["open voxbox by the Library"]


def test_live_asr_echo_drops_corrected_playback(tmp_path, monkeypatch):
    daemon = VoxboxDaemon.from_settings(_vocab_settings(tmp_path))
    seen: list[str] = []

    async def fake(text, _context):
        seen.append(text)
        return BrainReply(text="Should not run.")

    monkeypatch.setattr(daemon.components.brain, "respond", fake)
    with TestClient(daemon.create_app()) as client:
        daemon.components.stt = _FinalSTT("open vx")
        daemon._last_spoken = "open voxbox"
        daemon._playback_active = True
        client.portal.call(
            daemon_turn._transcribe_and_dispatch, daemon, "s1", b"\x00\x00", 1.0
        )
        client.portal.call(asyncio.sleep, 0.05)
    assert seen == []


def test_vocabulary_voice_commands_learn_lookup_and_forget(tmp_path):
    daemon = VoxboxDaemon.from_settings(VoxboxSettings(data_dir=tmp_path))
    with TestClient(daemon.create_app()) as client:
        def local(text):
            return client.portal.call(daemon.desk.local, text)
        first = local("learn the word dshh means DSH")
        assert "2 more" in first
        local("learn the word dshh means DSH")
        third = local("learn the word dshh means DSH")
        assert "I'll use 'DSH'" in third
        assert local("what do you call dshh") == "'dshh' is your word: 'DSH'."
        assert daemon.desk.vocabulary.suggest("check dshh now") == "check DSH now"
        assert "Forgot" in local("forget the word DSH")
        assert daemon.desk.vocabulary.lookup("dshh") is None
        assert "vocabulary" in local("list my vocabulary")


def test_walk_dictation_brief_read_back_save_and_forget(tmp_path):
    daemon = VoxboxDaemon.from_settings(VoxboxSettings(data_dir=tmp_path))
    with TestClient(daemon.create_app()) as client:
        def local(text):
            return client.portal.call(daemon.desk.local, text)
        local("start walking dictation titled queue notes")
        local(
            "i want to build a queue watcher. it should retry jobs. "
            "make sure it logs drops."
        )
        spoken = local("read back the brief")
        assert spoken.startswith("Goal:")
        assert "retry jobs" in spoken
        # Transient read-back must not persist the literal transcript.
        assert daemon.desk.briefs.latest() is None
        saved = local("save the brief")
        assert "Saved brief" in saved
        latest = daemon.desk.briefs.latest()
        assert latest is not None
        assert latest["transcript"].startswith("i want to build a queue watcher")
        assert "## Objective" in latest["markdown"]
        assert daemon.desk.organizer.current_draft() is None
        assert local("read back the last brief") == latest["spoken"]
        assert "Forgot" in local("forget the last brief")
        assert daemon.desk.briefs.latest() is None


def test_plain_save_dictation_also_stores_brief(tmp_path):
    daemon = VoxboxDaemon.from_settings(VoxboxSettings(data_dir=tmp_path))
    with TestClient(daemon.create_app()) as client:
        def local(text):
            return client.portal.call(daemon.desk.local, text)
        local("start walking dictation")
        local("build the queue watcher. make sure it logs drops.")
        reply = local("save dictation")
        assert reply.startswith("Saved dictation")
        latest = daemon.desk.briefs.latest()
        assert latest is not None
        assert latest["transcript"] == "build the queue watcher. make sure it logs drops."
        assert local("read back the brief").startswith("Goal:")


def test_brief_store_persistence_privacy_and_forget(tmp_path):
    path = tmp_path / "briefs.db"
    brief = compile_brief("build the queue watcher", save_transcript=True)
    with BriefStore(path) as store:
        brief_id = store.save(brief, title="queue watcher")
        row = store.get(brief_id)
        assert row is not None
        assert row["title"] == "queue watcher"
        assert row["transcript"] == "build the queue watcher"
        assert row["spoken"].startswith("Goal:")
        assert len(store.list()) == 1
        assert store.forget(brief_id)
        assert store.get(brief_id) is None and store.latest() is None
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    reopened = BriefStore(path)
    assert reopened.latest() is None
    reopened.close()
    plain = compile_brief("build the queue watcher")
    assert plain.transcript is None
