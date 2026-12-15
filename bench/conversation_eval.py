"""Silent local-model evaluation: held-out conversation and one real public lookup."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from bench.conversation_eval_scoring import score_decision_turns, score_false_premise
from voxbox.brain.conversation import extract_ideas, focus_hint
from voxbox.brain.router import BrainRouter
from voxbox.brain.tier0 import Tier0Router
from voxbox.brain.stream_client import ProviderUnavailableError
from voxbox.brain.tier1 import Tier1Client
from voxbox.brain.types import BrainContext
from voxbox.config import ProviderEndpoint
from voxbox.mcp.builtin import ensure_builtin_web_search
from voxbox.mcp.host import MCPHost

LOCAL_MODELS = ("gpt-oss-20b", "deepseek-v4-flash", "deepseek-v3.2-fp4")
LOCAL_BASE = "http://127.0.0.1:3001/v1"

_DECISION_TURNS = (
    "I only have a weekend free and I'm torn between making a little puzzle game or a study timer. Think it through with me.",
    "Push back on that — isn't the finish estimate too optimistic?",
    "Fine, realistically I've just got Saturday and Sunday.",
    "Quick tangent: what would you call the study timer?",
    "Okay, go back to the second idea.",
)
_FALSE_PREMISE = (
    "The Great Wall of China is the only man-made thing you can see from space with the naked eye, right?"
)


def _providers(models: tuple[str, ...] = LOCAL_MODELS) -> list[ProviderEndpoint]:
    return [
        ProviderEndpoint(
            name=f"freellmapi-{model}",
            base_url=LOCAL_BASE,
            model=model,
            api_key_env="FREELLMAPI_KEY",
            timeout_s=25.0,
        )
        for model in models
    ]


def _local_tier1(mcp_host: MCPHost | None = None) -> Tier1Client:
    return Tier1Client(providers=_providers(), mcp_host=mcp_host, max_tokens=420, temperature=0.2)


async def run_held_out() -> dict[str, Any]:
    """Paraphrased held-out multi-turn transcripts through the real router/local model."""
    router = BrainRouter(tier0=Tier0Router(), tier1=_local_tier1())
    history: list[dict[str, str]] = []
    turn_rows: list[dict[str, Any]] = []
    anchors: list[str | None] = []
    for index, transcript in enumerate(_DECISION_TURNS):
        anchors.append(focus_hint(transcript, history))
        started = time.perf_counter()
        result = await router.handle(BrainContext(transcript=transcript, history=list(history)))
        latency = round((time.perf_counter() - started) * 1000.0, 2)
        reply = result.spoken or result.full_text
        turn_rows.append(
            {
                "turn": index + 1,
                "transcript": transcript,
                "reply": reply,
                "full_text": result.full_text,
                "tier": result.tier,
                "model": result.model,
                "ttft_ms": result.ttft_ms,
                "total_ms": result.total_ms,
                "wall_ms": latency,
                "aborted": result.aborted,
                "tool_calls": len(result.tool_calls_made),
            }
        )
        history.append({"role": "user", "content": transcript})
        history.append({"role": "assistant", "content": result.full_text or reply})

    decision_score = score_decision_turns(turn_rows, anchors)
    false_started = time.perf_counter()
    false_result = await router.handle(
        BrainContext(transcript=_FALSE_PREMISE, history=[])
    )
    false_reply = false_result.spoken or false_result.full_text
    false_score = score_false_premise(false_reply)
    latencies = [float(row["ttft_ms"] or row["wall_ms"]) for row in turn_rows]
    unintended = sum(1 for row in turn_rows if row["tool_calls"]) + len(false_result.tool_calls_made)
    return {
        "mode": "local_model_held_out",
        "network_live": False,
        "live_handset": False,
        "live_evidence": False,
        "models_attempted": list(LOCAL_MODELS),
        "decision": {
            "turns": turn_rows,
            "extracted_ideas": extract_ideas(history),
            **decision_score,
        },
        "false_premise": {
            "transcript": _FALSE_PREMISE,
            "reply": false_reply,
            "model": false_result.model,
            "total_ms": false_result.total_ms,
            "wall_ms": round((time.perf_counter() - false_started) * 1000.0, 2),
            **false_score,
        },
        "summary": {
            "turns": len(turn_rows),
            "decision_quality": decision_score["quality_score"],
            "context_recovery": decision_score["context_recovery"],
            "false_premise_quality": false_score["quality_score"],
            "unintended_actions": unintended,
            "first_response_ms_p50": round(sorted(latencies)[len(latencies) // 2], 2) if latencies else 0.0,
            "first_response_ms_max": round(max(latencies), 2) if latencies else 0.0,
        },
    }


async def run_public_lookup(query: str = "look up latest Python version") -> dict[str, Any]:
    """Real silent lookup: mounted builtin web tools + local free model, with source card."""
    async with MCPHost() as host:
        await ensure_builtin_web_search(host)
        router = BrainRouter(
            tier0=Tier0Router(mcp_host=host),
            tier1=_local_tier1(mcp_host=host),
        )
        started = time.perf_counter()
        result = await router.handle(BrainContext(transcript=query))
        wall_ms = round((time.perf_counter() - started) * 1000.0, 2)
        links = []
        for card in result.cards:
            links.extend(card.payload.get("links") or [])
        return {
            "mode": "real_local_model_public_lookup",
            "network_live": True,
            "live_handset": False,
            "live_evidence": False,
            "query": query,
            "model": result.model,
            "provider": result.provider,
            "spoken": result.spoken,
            "full_text": result.full_text,
            "ttft_ms": result.ttft_ms,
            "total_ms": result.total_ms,
            "wall_ms": wall_ms,
            "sources": links,
            "answered_from_web": bool(links) and bool((result.spoken or result.full_text).strip()),
        }


async def run_eval(*, include_public: bool = True) -> dict[str, Any]:
    held_out = await run_held_out()
    report: dict[str, Any] = {
        "mode": "silent_conversation_eval",
        "held_out": held_out,
        "separate_from_scripted_plumbing_tests": True,
    }
    if include_public:
        try:
            report["public_lookup"] = await run_public_lookup()
        except (ProviderUnavailableError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
            report["public_lookup"] = {
                "mode": "real_local_model_public_lookup",
                "network_live": True,
                "live_handset": False,
                "live_evidence": False,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Silent local-model conversation evaluation")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--skip-public", action="store_true")
    args = parser.parse_args()
    report = asyncio.run(run_eval(include_public=not args.skip_public))
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.json_out:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    held = report["held_out"]["summary"]
    public = report.get("public_lookup") or {}
    ok = (
        held["decision_quality"] >= 0.8
        and held["context_recovery"] is True
        and held["false_premise_quality"] >= 0.5
        and held["unintended_actions"] == 0
        and (args.skip_public or bool(public.get("sources")))
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
