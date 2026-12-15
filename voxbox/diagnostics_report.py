"""Failure reports and latency summaries built from stored traces."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from voxbox.diagnostics_util import (
    CHAIN_STAGES,
    STAGES,
    _as_ms,
    _iso,
    _percentile,
    _round,
)


class DiagnosticsReports:
    """Human- and machine-readable reports over recorded turns."""

    def failure_report(self, turn_id: str, fmt: str = "dict") -> Any:
        """Minimal reproducible failure report (no secrets, no raw audio)."""
        record = self.get(turn_id)
        if record is None:
            raise KeyError(f"unknown turn_id: {turn_id}")
        timings = record["timings"]
        report: dict[str, Any] = {
            "turn_id": record["turn_id"],
            "session_id": record["session_id"],
            "started_at": record["started_at"],
            "started_at_iso": _iso(record["started_at"]),
            "heard": {
                "transcript": record["transcript"],
                "stt_confidence": record["stt_confidence"],
            },
            "intent": record["normalized_intent"],
            "context_refs": record["context_retrieved"],
            "tool_calls": record["tool_attempts"],
            "timings_ms": timings,
            "timing_table": [
                {"stage": stage, "ms": round(timings[stage], 2)}
                for stage in STAGES
                if stage in timings
            ],
            "total_ms": timings.get("total_ms"),
            "outcome": record["outcome"],
            "error": record["error"],
            "failure_reason": record["failure_reason"],
            "spoke_text": record["spoke_text"],
            "tier": record["tier"],
            "flagged": record["flagged"],
            "flag_note": record["flag_note"],
            "fixed_note": record["fixed_note"],
        }
        if fmt == "dict":
            return report
        if fmt == "json":
            return json.dumps(report, indent=2, sort_keys=True)
        if fmt == "markdown":
            return _report_markdown(report)
        raise ValueError(f"unsupported report format: {fmt!r}")

    def latency_summary(self, window_n: int = 50) -> dict[str, Any]:
        """p50/p95 per stage and full chain over the newest ``window_n`` turns."""
        records = self.recent(window_n)
        stage_values: dict[str, list[float]] = {name: [] for name in STAGES}
        chain_values: list[float] = []
        tiers: Counter[str] = Counter()
        outcomes: Counter[str] = Counter()
        for record in records:
            timings = record["timings"]
            for name in STAGES:
                value = _as_ms(timings.get(name))
                if value is not None:
                    stage_values[name].append(value)
            total = _as_ms(timings.get("total_ms"))
            if total is None:
                chain = [_as_ms(timings.get(name)) for name in CHAIN_STAGES]
                present = [value for value in chain if value is not None]
                total = sum(present) if present else None
            if total is not None:
                chain_values.append(total)
            tiers[record["tier"] or "unknown"] += 1
            outcomes[record["outcome"] or "unknown"] += 1

        stages: dict[str, dict[str, Any]] = {}
        for name in STAGES:
            values = stage_values[name]
            stages[name] = {
                "count": len(values),
                "p50": _round(_percentile(values, 0.50)),
                "p95": _round(_percentile(values, 0.95)),
            }
        slowest_stage = None
        slowest_p95: float | None = None
        for name in CHAIN_STAGES:
            p95 = stages[name]["p95"]
            if p95 is not None and (slowest_p95 is None or p95 > slowest_p95):
                slowest_stage, slowest_p95 = name, p95
        return {
            "window": len(records),
            "stages": stages,
            "full_chain": {
                "count": len(chain_values),
                "p50": _round(_percentile(chain_values, 0.50)),
                "p95": _round(_percentile(chain_values, 0.95)),
            },
            "by_tier": dict(tiers),
            "by_outcome": dict(outcomes),
            "slowest_stage": slowest_stage,
            "slowest_p95": slowest_p95,
        }


def _report_markdown(report: dict[str, Any]) -> str:
    confidence = report["heard"]["stt_confidence"]
    lines = [
        f"# Failure report: {report['turn_id']}",
        "",
        f"- when: {report['started_at_iso'] or report['started_at']}",
        f"- session: {report['session_id'] or '(none)'}",
        f"- tier: {report['tier']}",
        f"- outcome: {report['outcome']}",
        f"- flagged: {report['flagged']}",
        "",
        "## What was heard",
        f"- transcript: {report['heard']['transcript'] or '(empty)'}",
        f"- stt_confidence: {confidence if confidence is not None else '(unknown)'}",
        f"- intent: {report['intent'] or '(none)'}",
        f"- context: {report['context_refs'] or '(none)'}",
        "",
        "## Tool calls",
    ]
    if report["tool_calls"]:
        lines.extend(["| tool | outcome | args | error |", "| --- | --- | --- | --- |"])
        for call in report["tool_calls"]:
            args = json.dumps(call.get("args", {}), sort_keys=True)
            lines.append(
                f"| {call.get('name', '')} | {call.get('outcome', '')} | "
                f"`{args}` | {call.get('error', '')} |"
            )
    else:
        lines.append("- none")
    lines.extend(["", "## Timings (ms)", "| stage | ms |", "| --- | --- |"])
    for row in report["timing_table"]:
        lines.append(f"| {row['stage']} | {row['ms']} |")
    if not report["timing_table"]:
        lines.append("| (none recorded) | - |")
    lines.extend(
        [
            "",
            "## Error",
            f"- failure_reason: {report['failure_reason'] or '(none)'}",
            f"```\n{report['error'] or '(no error captured)'}\n```",
            "",
            "## Spoke",
            report["spoke_text"] or "(nothing spoken)",
        ]
    )
    if report["fixed_note"]:
        lines.extend(["", "## Fix note", report["fixed_note"]])
    return "\n".join(lines) + "\n"
