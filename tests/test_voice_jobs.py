import asyncio

import pytest

from voxbox.brain.jobs import Jobs, ReviewWorker


@pytest.mark.asyncio
async def test_recovery_dedup_amend_and_delivery(tmp_path):
    started = asyncio.Event()

    async def slow(prompt):
        started.set()
        await asyncio.sleep(60)
        return prompt

    path = tmp_path / "work.db"
    jobs = Jobs(path, slow)
    assert jobs.handle("what time is it") is None
    assert "queued" in jobs.handle("work on check search", "id1").lower()
    assert "already" in jobs.handle("work on check search", "id1").lower()
    await started.wait()
    assert "running" in jobs.handle("what's running")
    assert jobs.handle("stop talking") is None
    await jobs.close()
    prompts = []

    async def run(prompt):
        prompts.append(prompt)
        return "Index the prefix."

    jobs = Jobs(path, run)
    assert "updated" in jobs.handle("add to that job compare versions").lower()
    await jobs.idle()
    assert prompts == ["check search\ncompare versions"]
    [(number, status, result)] = jobs.pending()
    assert status == "done" and result == "Index the prefix."
    jobs.delivered(number)
    assert jobs.pending() == []
    assert "Index" in jobs.handle("what did i miss?")
    assert "already" in jobs.handle("work on check search", "id1").lower()
    await jobs.close()


@pytest.mark.asyncio
async def test_cancel_and_failed_work(tmp_path):
    async def fail(_prompt):
        raise TimeoutError

    jobs = Jobs(tmp_path / "db", fail)
    jobs.handle("run a prompt test")
    assert "cancelled" in jobs.handle("cancel job 1")
    jobs.handle("work on second")
    await jobs.idle()
    assert jobs.pending()[0][1] == "failed"
    assert "queued" in jobs.handle("retry job 2")
    await jobs.close()


def test_review_context_is_scoped(tmp_path):
    repo = tmp_path / "demo"
    repo.mkdir()
    (repo / "search.py").write_text("def search(): return 1")
    (repo / ".env").write_text("PRIVATE")
    (repo / "other.py").symlink_to(repo / ".env")
    worker = ReviewWorker(tmp_path)
    data = worker.context("review demo project search")
    assert "def search" in data and "PRIVATE" not in data
    assert worker.context("explain rain") == ""


@pytest.mark.asyncio
async def test_spoken_job_and_unambiguous_cancel(tmp_path):
    async def run(prompt):
        return prompt

    jobs = Jobs(tmp_path / "db", run)
    try:
        assert "queued" in jobs.handle("prompt: outline a study plan")
        assert "queued" in jobs.handle("compare buses and walking in the background")
        assert "which" in jobs.handle("cancel the job").lower()
        assert "cancelled" in jobs.handle("cancel job two")
        assert jobs.handle("add to that job, include examples") is not None
    finally:
        await jobs.close()
