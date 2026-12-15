import hashlib
import json
import sqlite3
import subprocess
from pathlib import Path

import pytest

from voxbox.brain.evidence import (
    build_evidence,
    build_snapshot,
    compare_snapshots,
    make_source,
)
from voxbox.brain.jobs import Jobs


class Worker:
    """Small local worker with the same optional evidence hook as ReviewWorker."""

    def __init__(self, results, evidence=()):
        self.results = results
        self._evidence = list(evidence)
        self.calls = 0

    async def __call__(self, _prompt):
        result = self.results[self.calls]
        self.calls += 1
        return result

    def evidence(self, _prompt):
        index = self.calls - 1
        return self._evidence[index] if 0 <= index < len(self._evidence) else {}


async def run_jobs(tmp_path, worker, texts):
    jobs = Jobs(tmp_path / "jobs.db", worker)
    for text in texts:
        jobs.handle(text)
    await jobs.idle()
    return jobs


def project_evidence(project: Path, files: list[str], text: str = ""):
    selections = [
        {"path": name, "line_start": 1, "line_end": 2, "text": text or name}
        for name in files
    ]
    return build_evidence(project, selections)


def test_evidence_paths_hashes_and_redaction(tmp_path):
    project = tmp_path / "demo"
    project.mkdir()
    file = project / "search.py"
    file.write_text("def search():\n    return 1\n")
    token = "sk-" + "a" * 24
    item = make_source(project, "search.py", 1, 2, f"api key {token}")

    source = item
    assert source["path"] == "search.py"
    assert (source["line_start"], source["line_end"]) == (1, 2)
    assert source["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
    assert token not in source["text"] and "[redacted]" in source["text"]

    evidence = build_evidence(
        project, [{"path": "search.py", "line_start": 1, "line_end": 2, "text": f"x {token}"}]
    )
    assert evidence["verified"] is True
    assert evidence["sources"][0]["path"] == "search.py"
    assert token not in json.dumps(evidence)


def test_snapshot_id_in_git_and_non_git_dirs(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "a.py").write_text("a\n")
    (plain / "b.py").write_text("b\n")
    sources = [
        make_source(plain, "a.py", 1, 1, "a"),
        make_source(plain, "b.py", 1, 1, "b"),
    ]
    snapshot = build_snapshot(plain, sources)
    assert snapshot["git_head"] == ""
    assert snapshot["id"].startswith(f"{plain.resolve()}@files-")
    assert set(snapshot["files"]) == {"a.py", "b.py"}

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("a\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "a.py"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "init",
        ],
        check=True,
    )
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    repo_snapshot = build_snapshot(repo, [make_source(repo, "a.py", 1, 1, "a")])
    assert repo_snapshot["git_head"] == head
    assert repo_snapshot["id"] == f"{repo.resolve()}@{head}"


@pytest.mark.asyncio
async def test_legacy_jobs_db_migrates_additively(tmp_path):
    path = tmp_path / "legacy.db"
    db = sqlite3.connect(path)
    db.execute("""CREATE TABLE jobs (
        id INTEGER PRIMARY KEY, request TEXT UNIQUE, prompt TEXT NOT NULL,
        status TEXT NOT NULL, result TEXT DEFAULT '', delivered INTEGER DEFAULT 0,
        unread INTEGER DEFAULT 1, updated INTEGER DEFAULT (unixepoch()))""")
    db.execute("INSERT INTO jobs(request,prompt,status,result) VALUES('old','old task','done','old')")
    db.commit()
    db.close()
    worker = Worker(["unused"])
    jobs = Jobs(path, worker)
    columns = {row[1] for row in jobs.db.execute("PRAGMA table_info(jobs)")}
    assert {
        "evidence_json",
        "snapshot",
        "snapshot_id",
        "verified",
        "proposal",
        "proposal_hash",
    } <= columns
    row = jobs.db.execute("SELECT status,result,verified FROM jobs WHERE id=1").fetchone()
    assert row == ("done", "old", 0)
    await jobs.close()


def test_compare_snapshots_reports_refs():
    older = {
        "id": "old",
        "project": "/demo",
        "files": {"a.py": "1" * 64, "b.py": "2" * 64},
    }
    newer = {
        "id": "new",
        "project": "/demo",
        "files": {"a.py": "3" * 64, "c.py": "4" * 64},
    }
    changes = compare_snapshots(
        older,
        newer,
        [{"path": "b.py", "line_start": 3, "line_end": 4}],
        [{"path": "c.py", "line_start": 5, "line_end": 6}],
    )
    assert changes["added"] == [{"path": "c.py", "ref": "c.py:5-6", "sha256": "4" * 64}]
    assert changes["removed"] == [{"path": "b.py", "ref": "b.py:3-4", "sha256": "2" * 64}]
    assert changes["changed"][0]["path"] == "a.py"
    assert changes["changed"][0]["ref"] == "a.py"


@pytest.mark.asyncio
async def test_saved_reloaded_evidence_verified_and_source_line(tmp_path):
    project = tmp_path / "demo"
    project.mkdir()
    (project / "search.py").write_text("def search():\n    return 1\n")
    evidence = project_evidence(project, ["search.py"])
    worker = Worker(["Index the prefix."], [evidence])
    path = tmp_path / "jobs.db"

    jobs = Jobs(path, worker)
    assert "queued" in jobs.handle("work on review demo search")
    await jobs.idle()
    assert "Sources:" in jobs.pending()[0][2]
    assert "search.py:1-2" in jobs.pending()[0][2]
    stored = jobs.db.execute(
        "SELECT evidence_json,snapshot_id,verified,status FROM jobs WHERE id=1"
    ).fetchone()
    assert stored[3] == "done" and stored[2] == 1
    assert json.loads(stored[0])["sources"][0]["path"] == "search.py"
    assert stored[1].startswith(str(project.resolve()))
    assert "Sources:" in jobs.handle("read job 1")
    await jobs.close()

    reloaded = Jobs(path, worker)
    row = reloaded.db.execute(
        "SELECT evidence_json,snapshot_id,verified FROM jobs WHERE id=1"
    ).fetchone()
    assert row[0] == stored[0] and row[1] == stored[1] and row[2] == 1
    assert "Sources:" in reloaded.handle("read job 1")
    await reloaded.close()


@pytest.mark.asyncio
async def test_verified_requires_sources_and_unverified_is_honest(tmp_path):
    worker = Worker(["No sources were readable."])
    jobs = await run_jobs(tmp_path, worker, ["work on review demo search"])
    row = jobs.db.execute("SELECT status,verified,evidence_json FROM jobs WHERE id=1").fetchone()
    assert row[0] == "done" and row[1] == 0 and row[2] == ""
    assert "Sources:" not in jobs.handle("read job 1")
    await jobs.close()


@pytest.mark.asyncio
async def test_compare_with_previous_revision_and_no_prior(tmp_path):
    project = tmp_path / "demo"
    project.mkdir()
    (project / "a.py").write_text("one\n")
    (project / "b.py").write_text("bee\n")
    first = project_evidence(project, ["a.py", "b.py"])
    (project / "a.py").write_text("two\n")
    (project / "b.py").unlink()
    (project / "c.py").write_text("sea\n")
    second = project_evidence(project, ["a.py", "c.py"])
    (project / "a.py").write_text("one\n")
    (project / "b.py").write_text("bee\n")
    (project / "c.py").unlink()
    worker = Worker(["First result.", "Second result."], [first, second])
    jobs = Jobs(tmp_path / "jobs.db", worker)
    jobs.handle("work on review demo first")
    await jobs.idle()
    (project / "a.py").write_text("two\n")
    (project / "b.py").unlink()
    (project / "c.py").write_text("sea\n")
    jobs.handle("work on review demo second")
    await jobs.idle()
    reply = jobs.handle("compare it with the previous version")
    assert "Against job 1" in reply
    assert "added: c.py:1-2" in reply
    assert "removed: b.py:1-2" in reply
    assert "changed: a.py:1-2" in reply
    assert "No earlier snapshot" not in reply
    await jobs.close()

    fresh = tmp_path / "fresh"
    fresh.mkdir()
    (fresh / "only.py").write_text("only\n")
    worker = Worker(["Only result."], [project_evidence(fresh, ["only.py"])])
    jobs = Jobs(tmp_path / "fresh.db", worker)
    jobs.handle("work on review fresh only")
    await jobs.idle()
    assert "No earlier snapshot" in jobs.handle("compare against yesterday")
    await jobs.close()


@pytest.mark.asyncio
async def test_proposal_requires_approval_and_does_not_run(tmp_path):
    proposal = "Proposed changes:\n--- a.py\n+++ b.py\n+new line\n"
    worker = Worker([proposal])
    jobs = await run_jobs(tmp_path, worker, ["work on review demo change a"])
    row = jobs.db.execute(
        "SELECT status,verified,proposal,proposal_hash FROM jobs WHERE id=1"
    ).fetchone()
    assert row[0] == "needs_approval" and row[1] == 0
    assert row[2] == proposal and len(row[3]) == 64
    assert jobs.pending() == []
    assert "needs approval" in jobs.handle("read job 1")
    assert proposal in jobs.handle("show the diff")

    assert "approved" in jobs.handle("approve that")
    row = jobs.db.execute("SELECT status,proposal_hash FROM jobs WHERE id=1").fetchone()
    assert row[0] == "approved"
    assert "approved" in jobs.handle("read job 1")
    assert jobs.pending() == []
    assert worker.calls == 1
    assert proposal in jobs.handle("show the diff")
    await jobs.close()


@pytest.mark.asyncio
async def test_reject_and_edit_invalidates_pending_approval(tmp_path):
    proposal = "Proposed changes:\n--- a.py\n+++ a.py\n-old\n+new\n"
    worker = Worker([proposal, "Review without a patch."])
    jobs = await run_jobs(tmp_path, worker, ["work on review demo change a"])
    original = jobs.db.execute("SELECT proposal_hash FROM jobs WHERE id=1").fetchone()[0]
    assert "rejected" in jobs.handle("reject that")
    assert jobs.db.execute("SELECT status FROM jobs WHERE id=1").fetchone()[0] == "rejected"
    assert "is rejected" in jobs.handle("approve that")
    assert "already rejected" in jobs.handle("reject job 1")
    await jobs.close()

    worker = Worker([proposal, "Review without a patch."])
    (tmp_path / "second").mkdir()
    jobs = await run_jobs(tmp_path / "second", worker, ["work on review demo change a"])
    assert "Updated" in jobs.handle("add to job 1 add tests")
    await jobs.idle()
    row = jobs.db.execute(
        "SELECT status,proposal,proposal_hash FROM jobs WHERE id=1"
    ).fetchone()
    assert row[0] == "done" and row[1] == "" and row[2] == ""
    assert original not in {row[2]}
    assert "No proposal is waiting" in jobs.handle("approve that")
    await jobs.close()


@pytest.mark.asyncio
async def test_approval_hash_binding_is_exact(tmp_path):
    proposal = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n"
    worker = Worker([proposal])
    jobs = await run_jobs(tmp_path, worker, ["work on review demo change a"])
    jobs.db.execute("UPDATE jobs SET proposal='tampered diff' WHERE id=1")
    assert "no longer matches" in jobs.handle("approve that")
    assert jobs.db.execute("SELECT status FROM jobs WHERE id=1").fetchone()[0] == "needs_approval"
    await jobs.close()
