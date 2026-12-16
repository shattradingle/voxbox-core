import json
import os
import stat

from voxbox.brain.vocabulary import Vocabulary


def _mode(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def _make_sources(root):
    code = root / "code"
    (code / "voxbox").mkdir(parents=True)
    (code / "dsh").mkdir()
    (code / "secret-stuff").mkdir()
    (code / "tokens").mkdir()
    (code / "tokenizer").mkdir()
    (code / ".hidden").mkdir()
    notes = root / "notes"
    notes.mkdir()
    (notes / "DSH Timetable.md").write_text("# DSH Timetable\n\nTerm dates.\n", encoding="utf-8")
    (notes / "plain.md").write_text("no heading here\n", encoding="utf-8")
    (notes / "secret.md").write_text("# Secret Token\n\n# API Key rotation\n", encoding="utf-8")
    (notes / "token.md").write_text("# Token Notes\n", encoding="utf-8")
    return code, notes


def test_project_and_markdown_ingestion_skips_secret_names(tmp_path):
    code, notes = _make_sources(tmp_path)
    db = tmp_path / "vocab.db"
    vocab = Vocabulary(db)
    assert vocab.ingest_projects(code) == 3
    assert vocab.ingest_notes(notes) == 2
    assert vocab.lookup("voxbox")["kind"] == "project"
    assert vocab.lookup("dsh")["kind"] == "project"
    assert vocab.lookup("DSH Timetable")["kind"] == "note"
    assert vocab.lookup("plain")["kind"] == "note"
    assert vocab.lookup("Secret Token") is None
    assert vocab.lookup("Token Notes") is None
    assert vocab.lookup("secret-stuff") is None
    assert vocab.lookup("tokens") is None
    assert vocab.lookup("tokenizer")["kind"] == "project"
    dumped = json.loads(json.dumps(vocab.export()))
    names = [item["term"].casefold() for item in dumped["terms"]]
    assert not any("secret" in name for name in names)
    assert "tokenizer" in names
    assert _mode(db) == 0o600
    vocab.close()


def test_weighting_places_and_ranking(tmp_path):
    db = tmp_path / "vocab.db"
    vocab = Vocabulary(db)
    vocab.ingest_places(["Library", {"name": "Kadampa Centre", "alias": "kadampa"}])
    library = vocab.lookup("Library")
    assert library["kind"] == "place"
    assert library["weight"] == 1.5
    assert vocab.lookup("kadampa")["term"] == "Kadampa Centre"
    assert vocab.rank("library")[0] == ("Library", 7.5)
    ranked = vocab.rank("where is the library")
    assert ranked[0][0] == "Library"
    assert vocab.rank("zzzz") == []
    vocab.close()


def test_people_and_abbreviations_are_trusted_aliases(tmp_path):
    db = tmp_path / "vocab.db"
    vocab = Vocabulary(db)
    vocab.ingest_people({"z": "Alex"})
    vocab.ingest_abbreviations({"vx": "voxbox"})
    assert vocab.lookup("z")["term"] == "Alex"
    info = vocab.lookup("vx")
    assert info["term"] == "voxbox" and info["confidence"] == 1.0
    assert vocab.suggest("open vx now") == "open voxbox now"
    vocab.close()


def test_correction_learning_needs_repeated_evidence(tmp_path):
    db = tmp_path / "vocab.db"
    vocab = Vocabulary(db, confidence_threshold=3)
    vocab._add_term("DSH", "abbrev", 1.0)
    assert vocab.learn_correction("dshh", "DSH") == 1 / 3
    assert vocab.suggest("i have dshh today") == "i have dshh today"
    assert vocab.lookup("dshh") is None
    assert vocab.learn_correction("dshh", "DSH") == 2 / 3
    assert vocab.suggest("i have dshh today") == "i have dshh today"
    assert vocab.learn_correction("dshh", "DSH") == 1.0
    assert vocab.lookup("dshh")["term"] == "DSH"
    assert vocab.suggest("i have dshh today") == "i have DSH today"
    rows = {row["alias"]: row for row in vocab.export()["aliases"]}
    assert rows["dshh"]["evidence"] == 3
    vocab.close()


def test_correction_less_than_threshold_stays_untrusted(tmp_path):
    db = tmp_path / "vocab.db"
    vocab = Vocabulary(db, confidence_threshold=5)
    vocab.learn_correction("libary", "library")
    assert vocab.lookup("libary") is None
    assert vocab.suggest("go to the libary") == "go to the libary"
    vocab.close()


def test_forget_and_delete_remove_term_and_aliases(tmp_path):
    db = tmp_path / "vocab.db"
    vocab = Vocabulary(db)
    vocab.ingest_places(["Kadampa Centre"])
    vocab.ingest_abbreviations({"kadampa": "Kadampa Centre"})
    assert vocab.lookup("kadampa") is not None
    removed = vocab.forget("Kadampa Centre")
    assert removed >= 1
    assert vocab.lookup("Kadampa Centre") is None
    assert vocab.lookup("kadampa") is None
    assert all(item["term"] != "Kadampa Centre" for item in vocab.export()["terms"])
    vocab.close()


def test_persistence_and_secure_json_export(tmp_path):
    db = tmp_path / "vocab.db"
    vocab = Vocabulary(db)
    vocab.ingest_places(["Library"])
    vocab.learn_correction("libary", "Library")
    payload = vocab.export()
    vocab.close()
    reopened = Vocabulary(db)
    assert reopened.lookup("Library")["kind"] == "place"
    assert reopened.export() == payload
    out = tmp_path / "dump.json"
    reopened.dump_json(out)
    assert _mode(out) == 0o600
    assert json.loads(out.read_text())["terms"] == payload["terms"]
    reopened.close()


def test_from_sources_builds_a_working_db(tmp_path):
    code, notes = _make_sources(tmp_path)
    db = tmp_path / "vocab.db"
    with Vocabulary.from_sources(
        db,
        code_root=code,
        note_paths=[notes],
        places=["Library"],
        people={"z": "Alex"},
        abbreviations={"vx": "voxbox"},
    ) as vocab:
        assert vocab.lookup("voxbox")["kind"] == "project"
        assert vocab.lookup("Library")["kind"] == "place"
        assert vocab.lookup("z")["term"] == "Alex"
        assert vocab.lookup("vx")["term"] == "voxbox"
        assert vocab.suggest("vx by the libary") == "voxbox by the Library"
    assert _mode(db) == 0o600
