"""Silent virtual walk phases: handshake, corrections, branches, call gate, delivery."""

from __future__ import annotations

import asyncio
import datetime as dt
import time

from voxbox.brain.inbox_model import NotificationEvent


async def phase_handshake_and_jobs(walk) -> None:
    desk = walk.daemon.desk
    assert desk is not None
    await walk.send_control({"type": "location_mode", "enabled": True})
    await walk.send_loc(51.5074, -0.1278)
    await walk.wait_until(lambda: desk.trips.fix is not None)
    walk.check(
        "handshake_route_and_geo",
        desk.device.connected and desk.device.headphones_trusted and desk.trips.fix is not None,
    )

    # Concurrent background job while routing and correcting.
    job1 = await walk.ask("work on compare the two museum routes")
    walk.check("job1_queued", "Job 1 queued" in job1.reply, job1.reply)
    await asyncio.wait_for(walk.worker.museum_started.wait(), 3.0)
    museum = await walk.ask("how far to the museum")
    walk.check(
        "concurrent_route_while_job_runs",
        museum.ok and "14 minutes" in museum.reply and "9 minutes" in museum.reply,
        museum.reply,
    )
    walk.check(
        "job_still_running_during_route",
        desk.jobs.running == 1,
        f"running={desk.jobs.running}",
    )
    rem = await walk.ask("remind me at 5 pm to call the library")
    walk.check("reminder_created", "call the library" in rem.reply, rem.reply)
    fixed = await walk.ask("actually six pm")
    walk.check("reminder_time_corrected", "6:00 PM" in fixed.reply and "call the library" in fixed.reply, fixed.reply)
    earlier = await walk.ask("five minutes earlier")
    walk.check("reminder_shift_corrected", "5:55 PM" in earlier.reply, earlier.reply)
    friday = await walk.ask("no, friday")
    walk.check("reminder_date_corrected", "Fri" in friday.reply and "5:55 PM" in friday.reply, friday.reply)
    rows = walk._reminder_rows()
    reminder_ok = False
    if len(rows) == 1:
        due = dt.datetime.fromtimestamp(float(rows[0]["due_at"]))
        reminder_ok = (
            rows[0]["body"] == "call the library"
            and due.weekday() == 4
            and due.hour == 17
            and due.minute == 55
        )
    walk.check("reminder_single_row_and_due_preserved", reminder_ok, str(len(rows)))
    history = await walk.ask("correction history")
    walk.check("correction_history_mentions_reminder", "reminder" in history.reply.lower(), history.reply)


async def phase_branch_choices(walk) -> None:
    desk = walk.daemon.desk
    assert desk is not None
    # Ambiguous destination -> corrected branch -> hours -> transit.
    amb = await walk.ask("how far to the library")
    walk.check("ambiguous_destination_asked", "multiple matches" in amb.reply.lower() and "which one" in amb.reply.lower(), amb.reply)
    walk.check("ambiguous_candidates_saved", len(desk.trips.candidates) == 2)
    walk.geo.calls.clear()
    soho = await walk.ask("actually the one in soho")
    walk.check(
        "branch_choice_routed_to_coords",
        any(c[0] == "how_far" and c[1]["destination"] == "51.515,-0.131" for c in walk.geo.calls),
        str(walk.geo.calls),
    )
    walk.check("branch_reply_selected", "6 minutes" in soho.reply, soho.reply)
    walk.check(
        "branch_metadata_preserved_after_route",
        (desk.trips.place or {}).get("branch") == "Soho" and desk.trips.place.get("opening_hours") is not None,
        str(desk.trips.place),
    )
    hours = await walk.ask("is it open")
    walk.check(
        "hours_uses_pinned_branch",
        any(c[0] == "place_hours" and c[1]["destination"] == "51.515,-0.131" for c in walk.geo.calls)
        and "open now" in hours.reply.lower(),
        hours.reply,
    )
    walk.geo.calls.clear()
    bus = await walk.ask("by bus?")
    walk.check(
        "transit_followup_uses_pinned_branch",
        any(c[0] == "transit" and c[1]["destination"] == "51.515,-0.131" for c in walk.geo.calls)
        and "8 minutes" in bus.reply,
        str(walk.geo.calls),
    )
    repeat = await walk.ask("what did you just do")
    walk.check("repeat_returns_last_reply", "8 minutes" in repeat.reply, repeat.reply)
    resume = await walk.ask("what were we talking about")
    walk.check("resume_uses_recent_context", "talk" in resume.reply.lower() or "last" in resume.reply.lower(), resume.reply)

    # Switching to the other branch still works after the first choice.
    walk.geo.calls.clear()
    other = await walk.ask("actually the other one")
    walk.check(
        "branch_other_switch_routes",
        any(
            c[0] == "how_far" and c[1]["destination"] == "51.529,-0.125"
            for c in walk.geo.calls
        )
        and "5 minutes" in other.reply,
        str(walk.geo.calls),
    )
    walk.check(
        "branch_other_switch_place",
        (desk.trips.place or {}).get("branch") == "Market Street",
        str(desk.trips.place),
    )
    walk.geo.calls.clear()
    back = await walk.ask("the one in soho")
    walk.check(
        "branch_hint_switch_back_routes",
        any(
            c[0] == "how_far" and c[1]["destination"] == "51.515,-0.131"
            for c in walk.geo.calls
        )
        and "6 minutes" in back.reply,
        str(walk.geo.calls),
    )
    walk.check(
        "branch_hint_switch_back_place",
        (desk.trips.place or {}).get("branch") == "Soho",
        str(desk.trips.place),
    )


async def phase_call_gate(walk) -> None:
    desk = walk.daemon.desk
    assert desk is not None
    # Incoming call and Bluetooth route loss block only proactive speech.
    await walk.send_control({"type": "call", "active": True})
    await walk.wait_until(lambda: desk.device.in_call)
    await walk.disconnect(abrupt=True)
    await walk.wait_until(lambda: desk.session is None)
    await walk.connect(in_call=True)
    desk = walk.daemon.desk
    await walk.enable_location()
    walk.check(
        "incoming_call_survives_reconnect_hello",
        desk.device.in_call and desk.device.connected,
    )
    event = NotificationEvent(
        kind="navigation",
        title="Trip",
        body="You may be late.",
        urgency=0.9,
        importance=0.9,
        confidence=0.95,
        actionability=0.8,
        material_change=True,
        dedupe_key="walk-call-gate",
        source="navigation",
        evidence="walk",
    )
    noon = dt.datetime(2026, 12, 15, 12, 0)
    walk.check(
        "incoming_call_blocks_heads_up",
        desk.heads_up_allowed(event, now=1000.0, local_now=noon, live_speaking_enabled=True).reason == "in_call",
    )
    time_answer = await walk.ask("what time is it")
    walk.check("local_command_works_during_call", bool(time_answer.reply) and time_answer.ok, time_answer.reply)
    await walk.send_control({"type": "call", "active": False})
    await walk.wait_until(lambda: not desk.device.in_call)
    await walk.send_control({"type": "route", "route": "speaker"})
    await walk.wait_until(lambda: desk.device.route == "speaker")
    walk.check(
        "speaker_route_blocks_heads_up",
        desk.heads_up_allowed(event, now=1000.0, local_now=noon, live_speaking_enabled=True).reason == "headphones_untrusted",
    )
    shadow = desk.heads_up_allowed(event, now=1000.0, local_now=noon)
    walk.check("heads_up_remains_shadow_by_default", shadow.reason == "shadow_only" and desk.HEADS_UP_LIVE is False)
    await walk.send_control({"type": "route", "route": "headphones"})
    await walk.wait_until(lambda: desk.device.headphones_trusted)
    walk.check(
        "headphones_restored_allows_when_live",
        desk.heads_up_allowed(event, now=1000.0, local_now=noon, live_speaking_enabled=True).allowed,
    )
    quiet = dt.datetime(2026, 12, 15, 23, 0)
    walk.check(
        "quiet_hours_block_heads_up",
        desk.heads_up_allowed(event, now=1000.0, local_now=quiet, live_speaking_enabled=True).reason == "quiet_hours",
    )


async def phase_release_job(walk) -> None:
    desk = walk.daemon.desk
    assert desk is not None
    # Release job 1 and verify silent exactly-once delivery.
    baseline = len(walk.sock.frames)
    walk.worker.release_museum.set()
    job_frame, _ = await walk.wait_job_result("job:1")
    walk.check("job1_result_delivered", "Route review" in str(job_frame.get("text")), str(job_frame))
    await walk.ack_result("job:1")
    await walk.wait_until(lambda: not desk.jobs.pending())
    await asyncio.sleep(0.15)
    says = [
        f for f in walk.sock.frames[baseline:]
        if f.get("type") == "say"
    ]
    walk.check("job_result_is_silent_no_say", says == [], str(says))

    # World model reflects the still-running/finished work and deadline.
    now_line = await walk.ask("what should i do now")
    walk.check(
        "world_model_personalized",
        any(word in now_line.reply.lower() for word in ("deadline", "agent", "next")),
        now_line.reply,
    )


async def phase_active_journey(walk) -> None:
    desk = walk.daemon.desk
    assert desk is not None
    # Active journey + stale GPS + disruption + hours alert.
    future = (dt.datetime.now() + dt.timedelta(minutes=60)).strftime("%H:%M")
    make_it = await walk.ask("will i make it")
    walk.check("leave_by_asks_arrival", "time" in make_it.reply.lower(), make_it.reply)
    walk.geo.calls.clear()
    leave = await walk.ask(f"by {future}")
    walk.check(
        "leave_by_routes_active_journey",
        any(c[0] == "leave_by" and c[1]["arrive_by"] == future for c in walk.geo.calls),
        str(walk.geo.calls),
    )
    walk.check("leave_by_sets_active_journey", desk.trips.active_journey() is not None, leave.reply)
    desk.trips.fix = ("51.5074,-0.1278", (time.time() - 60) * 1000, 10)
    host = walk.daemon.components.mcp_host
    stale_alert = await desk._poll_active(host, "51.5074,-0.1278")
    walk.check("stale_gps_skips_recompute", stale_alert is None)
    await walk.send_loc(51.5074, -0.1278)
    await walk.wait_until(lambda: desk.trips.fresh_fix(30000) is not None)
    walk.geo.disrupted = True
    walk.geo.closing_soon = True
    walk.geo.calls.clear()
    alert = await desk._poll_active(host, "51.5074,-0.1278")
    walk.check(
        "fresh_gps_recompute_alerts_disruption",
        alert is not None and "Bus 68" in alert,
        str(alert),
    )
    alert_id = next(iter(desk.alerts), "")
    if alert_id:
        trip_frame, _ = await walk.wait_job_result(alert_id)
        walk.check("trip_alert_delivered_once", "Bus 68" in str(trip_frame.get("text")))
        await walk.ack_result(alert_id)
        await walk.wait_until(lambda: alert_id not in desk.alerts)
    walk.check(
        "disruption_not_repeated",
        await desk._poll_active(host, "51.5074,-0.1278") is None,
    )
