from voxbox.brain.threads import Threads


def test_subjects_stay_isolated_and_stack_restores(tmp_path):
    store = Threads(tmp_path / "threads.db")
    performance = store.create(
        "Performance piece", kind="project", goal="stage the piece"
    )
    tax = store.create("Tax form", kind="ask", goal="file the form")

    store.append_message(performance["id"], "user", "rework the ending")
    store.append_message(tax["id"], "user", "dig out my utr")

    store.push_active(performance["id"])
    store.push_active(tax["id"])
    assert store.get_active()["id"] == tax["id"]
    assert [m["text"] for m in store.messages(performance["id"])] == ["rework the ending"]
    assert [m["text"] for m in store.messages(tax["id"])] == ["dig out my utr"]

    # "the other one" points at the subject we left, not the current one.
    assert store.resolve_reference("the other one") == performance["id"]

    restored = store.pop_active()
    assert restored["id"] == performance["id"]
    assert store.get_active()["id"] == performance["id"]
    assert store.resolve_reference("back to the performance thing") == performance["id"]
    store.close()


def test_reference_resolution_uses_stored_pointers(tmp_path):
    store = Threads(tmp_path / "threads.db")
    trip = store.create("Trip to Leeds", kind="place")
    inbox = store.create("Inbox cleanup", kind="work")

    store.push_active(trip["id"])
    store.push_active(inbox["id"])
    assert store.resolve_reference("that") == inbox["id"]

    store.set_pointer("that", trip["id"])
    assert store.resolve_reference("that") == trip["id"]
    assert store.resolve_reference("this") == trip["id"]
    assert store.resolve_reference("back to the inbox cleanup") == inbox["id"]
    assert store.resolve_reference("back to the nonexistent") is None
    store.close()


def test_ephemeral_threads_expire_but_durable_projects_survive(tmp_path):
    clock = [1_000_000.0]
    store = Threads(tmp_path / "threads.db", now_fn=lambda: clock[0], ttl_seconds=60)

    temp = store.create("Where am i", kind="place", retention="ephemeral")
    project = store.create("VoxBox threads", kind="project", goal="ship threads")
    pinned = store.create(
        "Old durable project",
        kind="project",
        expires_at=clock[0] - 5,
    )
    assert temp["expires_at"] == clock[0] + 60
    store.push_active(temp["id"])

    clock[0] += 120
    assert store.expire_due() == [temp["id"]]
    assert store.get(temp["id"])["status"] == "expired"
    assert store.get_active() is None
    for thread in (project, pinned):
        assert store.get(thread["id"])["status"] == "active"
    assert {thread["id"] for thread in store.list()} == {project["id"], pinned["id"]}
    store.close()


def test_export_markdown_carries_goal_state_evidence_and_pending(tmp_path):
    store = Threads(tmp_path / "threads.db")
    thread = store.create(
        "Patch the queue",
        kind="work",
        goal="make the queue stop dropping jobs",
        state="repro found in worker.py",
        decisions=["use a lock, not a retry"],
        unresolved_questions=["does the daemon restart cleanly?"],
        relevant_files=["voxbox/brain/threads.py"],
        evidence=["error log line 42", "repro: q.py --drop"],
        next_action="write the failing test",
        last_result="jobs vanish after ~40s",
    )
    store.append_message(thread["id"], "user", "it keeps dropping jobs")
    store.append_message(thread["id"], "assistant", "found the repro")

    markdown = store.export_markdown(thread["id"])
    assert "# Patch the queue" in markdown
    assert "repro found in worker.py" in markdown
    assert "- use a lock, not a retry" in markdown
    assert "does the daemon restart cleanly?" in markdown
    assert "voxbox/brain/threads.py" in markdown
    assert "error log line 42" in markdown
    assert "- user: it keeps dropping jobs" in markdown
    assert "Pending decisions: 1. Open questions: 1." in markdown
    assert "write the failing test" in markdown
    store.close()


def test_raw_audio_dropped_by_default_and_only_for_saved_dictation(tmp_path):
    store = Threads(tmp_path / "default.db")
    thread = store.create("Dictation", kind="ask", retention="dictation")
    result = store.append_message(thread["id"], "user", "hello", raw_audio=b"\x00raw")
    assert result["raw_audio_kept"] is False
    assert store.messages(thread["id"])[0]["raw_audio"] is None
    store.close()

    opt_in = Threads(tmp_path / "optin.db", retain_raw_audio=True)
    saved = opt_in.create("Saved dictation", retention="dictation")
    assert (
        opt_in.append_message(saved["id"], "user", "hi", raw_audio=b"raw")[
            "raw_audio_kept"
        ]
        is True
    )
    assert opt_in.messages(saved["id"])[0]["raw_audio"] == b"raw"

    chat = opt_in.create("Chat", retention="durable")
    assert (
        opt_in.append_message(chat["id"], "user", "hi", raw_audio=b"raw")[
            "raw_audio_kept"
        ]
        is False
    )
    opt_in.close()


def test_messages_bounded_archive_hides_thread(tmp_path):
    store = Threads(tmp_path / "threads.db", max_messages=3)
    thread = store.create("Chat")
    for index in range(5):
        store.append_message(thread["id"], "user", f"m{index}")
    assert [m["text"] for m in store.messages(thread["id"])] == ["m2", "m3", "m4"]
    assert store.transcript_summary(thread["id"]).count("- user:") == 3

    store.push_active(thread["id"])
    store.archive(thread["id"])
    assert store.list() == []
    assert store.get_active() is None
    store.close()


def test_merge_and_split_keep_transcript(tmp_path):
    store = Threads(tmp_path / "threads.db")
    alpha = store.create("Alpha", kind="work", goal="goal a", decisions=["keep a"])
    beta = store.create(
        "Beta", kind="project", goal="goal b", unresolved_questions=["q b"]
    )
    store.append_message(alpha["id"], "user", "alpha note")
    store.append_message(beta["id"], "user", "beta note")

    merged = store.merge(alpha["id"], beta["id"])
    assert merged["goal"] == "goal b"
    assert "keep a" in merged["decisions"]
    assert "q b" in merged["unresolved_questions"]
    assert store.get(alpha["id"])["status"] == "merged"
    assert [m["text"] for m in store.messages(beta["id"])] == [
        "alpha note",
        "beta note",
    ]

    original = store.create("Original", kind="work")
    store.append_message(original["id"], "user", "one")
    message_id = store.messages(original["id"])[-1]["id"]
    fork = store.split(original["id"], "Fork", message_ids=[message_id])
    assert fork["title"] == "Fork"
    assert [m["text"] for m in store.messages(fork["id"])] == ["one"]
    assert store.messages(original["id"]) == []
    store.close()
