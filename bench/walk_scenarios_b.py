"""Silent virtual walk phases: clock faults, signal loss, offline delivery, restart."""

from __future__ import annotations

import asyncio
import datetime as dt


async def phase_clock_and_llm(walk) -> None:
    desk = walk.daemon.desk
    assert desk is not None
    # Clock jump + rollback: delivered timer is never replayed.
    await walk.ask("set a timer for 2 minutes for coffee")
    timer_before = walk._timer_rows()
    walk.check("timer_created_for_clock_test", len(timer_before) == 1, str(len(timer_before)))
    walk._orig_now_fn = desk.organizer._now_fn
    base = dt.datetime.now()
    desk.organizer._now_fn = lambda: base + dt.timedelta(minutes=3)
    coffee_event = f"timer:{timer_before[-1]['id']}:1"
    baseline = len(walk.sock.frames)
    coffee_frame, _ = await walk.sock.wait_frame(
        lambda f: f.get("type") == "job_result" and f.get("event_id") == coffee_event,
        start=baseline,
        timeout=4.0,
    )
    walk.check("clock_jump_fires_timer_once", "coffee timer is done" in str(coffee_frame.get("text")).lower(), str(coffee_frame))
    await walk.ack_result(coffee_event)
    await walk.wait_until(lambda: walk._timer_rows()[-1]["delivered_seq"] >= 1)
    baseline = len(walk.sock.frames)
    desk.organizer._now_fn = lambda: base - dt.timedelta(minutes=5)
    await asyncio.sleep(0.65)
    replay = [f for f in walk.sock.frames[baseline:] if f.get("event_id") == coffee_event]
    walk.check("clock_rollback_does_not_replay_timer", replay == [], str(replay))
    desk.organizer._now_fn = walk._orig_now_fn
    walk._orig_now_fn = None

    # Network fault in the LLM tier + recovery; local commands still work.
    walk.tier1.fail_next = True
    dropped_llm = await walk.ask("what is the capital of japan")
    walk.check("llm_network_fault_falls_back", "couldn't reach the assistant" in dropped_llm.reply.lower(), dropped_llm.reply)
    local_ok = await walk.ask("what date is it")
    walk.check("local_commands_survive_llm_fault", bool(local_ok.reply) and local_ok.ok, local_ok.reply)
    recovered = await walk.ask("what is the capital of france")
    walk.check("llm_recovers_after_fault", "paris" in recovered.reply.lower(), recovered.reply)

    # Map timeout then retry succeeds.
    walk.geo.fail_next = "how_far"
    map_fail = await walk.ask("how far to the station")
    walk.check("map_timeout_reported", "maps didn't respond" in map_fail.reply.lower(), map_fail.reply)
    map_ok = await walk.ask("how far to the station")
    walk.check("map_retry_succeeds", "10 minutes" in map_ok.reply, map_ok.reply)


async def phase_retry_and_mid_reply(walk) -> None:
    desk = walk.daemon.desk
    assert desk is not None
    # Failed background job can be retried and delivered once.
    walk.worker.fail_next = True
    flaky = await walk.ask("work on check the flaky job")
    match = None
    for token in flaky.reply.split():
        if token.isdigit():
            match = int(token)
            break
    flaky_id = match or 2
    walk.check("flaky_job_queued", f"job {flaky_id} queued" in flaky.reply.lower(), flaky.reply)
    failed_frame, _ = await walk.wait_job_result(f"job:{flaky_id}")
    walk.check("failed_job_result_reported", failed_frame.get("status") == "failed", str(failed_frame))
    await walk.ack_result(f"job:{flaky_id}")
    retry_baseline = len(walk.sock.frames)
    retry = await walk.ask(f"retry job {flaky_id}")
    walk.check("failed_job_requeued", "queued again" in retry.reply.lower(), retry.reply)
    retried, _ = await walk.wait_job_result(f"job:{flaky_id}", start=retry_baseline)
    walk.check("retried_job_done", retried.get("status") == "done" and "Simulated result" in str(retried.get("text")), str(retried))
    await walk.ack_result(f"job:{flaky_id}")
    await walk.wait_until(lambda: not desk.jobs.pending())

    # Mid-reply signal loss cancels the active turn; no stale speech after reconnect.
    baseline = len(walk.sock.frames)
    await walk.sock.send(
        {"type": "text", "text": "what is the capital of japan", "client_msg_id": "walk-slow"}
    )
    await walk.sock.wait_type(
        "outbox_ack",
        start=baseline,
        timeout=3.0,
        predicate=lambda f: f.get("client_msg_id") == "walk-slow",
    )
    await walk.disconnect(abrupt=True)
    await asyncio.sleep(0.4)
    await walk.connect()
    desk = walk.daemon.desk
    await walk.enable_location()
    await asyncio.sleep(0.4)
    stale_replies = [
        f for f in walk.sock.frames
        if f.get("type") in {"say", "reply_delta"}
        and ("tokyo" in str(f.get("text", "")).lower() or "capital" in str(f.get("text", "")).lower())
    ]
    walk.check("mid_reply_signal_loss_no_stale_say", stale_replies == [], str(stale_replies))
    walk.check("mid_reply_signal_loss_turn_cancelled", walk.daemon._active_turn_task is None or walk.daemon._active_turn_task.done())


async def phase_offline_reminder(walk) -> None:
    desk = walk.daemon.desk
    assert desk is not None
    # Reminder that expires while offline is delivered exactly once on reconnect.
    stretch = await walk.ask("remind me in 2 seconds to stretch")
    walk.check("offline_reminder_created", "stretch" in stretch.reply.lower(), stretch.reply)
    await walk.disconnect(abrupt=True)
    await asyncio.sleep(2.3)
    await walk.connect()
    desk = walk.daemon.desk
    await walk.enable_location()
    due_frame, _ = await walk.sock.wait_frame(
        lambda f: f.get("type") == "job_result"
        and str(f.get("event_id", "")).startswith("reminder:"),
        timeout=4.0,
    )
    due_id = str(due_frame.get("event_id", ""))
    walk.check("offline_reminder_delivered_once", "stretch" in str(due_frame.get("text")).lower(), str(due_frame))
    await walk.ack_result(due_id)
    await walk.wait_until(lambda: due_id not in desk.sent)
    await walk.disconnect()
    await walk.connect()
    desk = walk.daemon.desk
    await asyncio.sleep(0.65)
    due_dupes = [
        f for f in walk.sock.frames
        if f.get("type") == "job_result" and f.get("event_id") == due_id
    ]
    walk.check("offline_reminder_not_redelivered", due_dupes == [], str(due_dupes))


async def phase_duplicate_and_offline_job(walk) -> int:
    desk = walk.daemon.desk
    assert desk is not None
    # Duplicate client_msg_id is idempotent within a session.
    before_timers = len(walk._timer_rows())
    created = await walk.ask("set a timer for 5 minutes for tea", client_msg_id="walk-dedupe-a")
    walk.check("timer_for_dedupe_created", created.ok, created.reply)
    after_create = len(walk._timer_rows())
    dup = await walk.duplicate("set a timer for 5 minutes for tea", "walk-dedupe-a")
    walk.check("duplicate_same_session_ack", dup.get("status") == "duplicate" and dup.get("duplicate") is True, str(dup))
    walk.check("duplicate_same_session_no_extra_timer", len(walk._timer_rows()) == after_create, f"{before_timers}->{after_create}")

    # Signal loss with a running job, then reconnect and acknowledge once.
    dest_before_loss = desk.trips.destination
    label_before_loss = desk.trips.label
    job2 = await walk.ask("work on summarize the walk", client_msg_id="walk-job2")
    match2 = next((int(t) for t in job2.reply.split() if t.isdigit()), 3)
    walk.check("job2_queued_before_loss", f"job {match2} queued" in job2.reply.lower(), job2.reply)
    await walk.disconnect(abrupt=True)
    await walk.wait_until(lambda: any(n == match2 for n, _s, _r in desk.jobs.pending()), timeout=3.0)
    walk.check("job2_finishes_while_offline", any(n == match2 for n, _s, _r in desk.jobs.pending()))
    await walk.connect()
    desk = walk.daemon.desk
    await walk.enable_location()
    walk.check(
        "reconnect_restores_device_trust",
        desk.device.connected and desk.device.headphones_trusted and desk.session is not None,
    )
    walk.check(
        "reconnect_keeps_trip_context",
        desk.trips.destination == dest_before_loss
        and desk.trips.label == label_before_loss
        and desk.trips.active_journey() is not None,
        f"dest={desk.trips.destination} label={desk.trips.label}",
    )
    delivered2, _ = await walk.wait_job_result(f"job:{match2}")
    walk.check("offline_job_delivered_after_reconnect", delivered2.get("status") == "done", str(delivered2))
    await walk.ack_result(f"job:{match2}")
    await walk.wait_until(lambda: not desk.jobs.pending())
    await walk.disconnect()
    await walk.connect()
    desk = walk.daemon.desk
    await walk.enable_location()
    await asyncio.sleep(0.65)
    duplicates = [
        f for f in walk.sock.frames
        if f.get("type") == "job_result" and f.get("event_id") == f"job:{match2}"
    ]
    walk.check("offline_job_not_redelivered_after_ack", duplicates == [], str(duplicates))
    walk.geo.calls.clear()
    bus2 = await walk.ask("by bus?")
    walk.check(
        "trip_followup_works_after_reconnect",
        any(c[0] == "transit" for c in walk.geo.calls) and "8 minutes" in bus2.reply,
        str(walk.geo.calls),
    )
    before_jobs = walk._job_count()
    dup_job = await walk.duplicate("work on summarize the walk", "walk-job2")
    walk.check("duplicate_after_reconnect", dup_job.get("status") == "duplicate", str(dup_job))
    walk.check("job_count_unchanged_by_dupe_ack", walk._job_count() == before_jobs)
    return match2


async def phase_restart(walk, match2: int) -> None:
    desk = walk.daemon.desk
    assert desk is not None
    last_reply_before_stop = desk.router.tier0.reply_snapshot()["spoken"]
    history_before = desk.history_snapshot(6)
    active_trip_destination = desk.trips.destination
    active_trip_label = desk.trips.label
    active_trip_place = dict(desk.trips.place or {})
    await walk.disconnect()
    await walk.stop_daemon()

    # Process restart: durable outbox dedupe, history, trip, last reply.
    await walk.start_daemon()
    await walk.connect()
    assert walk.daemon is not None and walk.daemon.desk is not None
    desk = walk.daemon.desk
    walk.check("restart_restores_last_reply", desk.router.tier0.reply_snapshot()["spoken"] == last_reply_before_stop)
    walk.check(
        "restart_restores_trip_context",
        desk.trips.destination == active_trip_destination
        and desk.trips.label == active_trip_label
        and (desk.trips.place or {}) == active_trip_place
        and desk.trips.active_journey() is not None,
        f"dest={desk.trips.destination} label={desk.trips.label}",
    )
    old_ack = await walk.duplicate("work on summarize the walk", "walk-job2")
    walk.check("restart_dedupes_old_client_msg_id", old_ack.get("status") == "duplicate", str(old_ack))
    old_timer_ack = await walk.duplicate("set a timer for 5 minutes for tea", "walk-dedupe-a")
    walk.check("restart_dedupes_timer_msg_id", old_timer_ack.get("status") == "duplicate", str(old_timer_ack))
    await asyncio.sleep(0.65)
    replay_jobs = [
        f for f in walk.sock.frames
        if f.get("type") == "job_result" and f.get("event_id") == f"job:{match2}"
    ]
    walk.check("restart_no_job_redelivery", replay_jobs == [], str(replay_jobs))
    walk.geo.calls.clear()
    bus3 = await walk.ask("by bus?")
    walk.check(
        "restart_restores_trip_for_followup",
        any(c[0] == "transit" and c[1]["destination"] == active_trip_destination for c in walk.geo.calls)
        and "8 minutes" in bus3.reply,
        str(walk.geo.calls),
    )
    reminders = await walk.ask("list reminders")
    walk.check("restart_keeps_reminder", "call the library" in reminders.reply, reminders.reply)
    ctx = await walk.ask("what were we talking about")
    walk.check(
        "restart_keeps_thread_history",
        bool(ctx.reply) and any(
            word in ctx.reply.lower() for word in ("talk", "bus", "library", "remind")
        ),
        ctx.reply,
    )
    walk.check(
        "history_was_nonempty_before_restart",
        bool(history_before),
        str(len(history_before)),
    )
    await walk.disconnect()
