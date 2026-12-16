"""Complexity + sticky lane classifier and unified 3-tier brain orchestrator."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

from voxbox.brain import conversation, language
from voxbox.brain.tier0 import Tier0Router, _HOW_FAR_RE
from voxbox.brain.tier1 import Tier1Client
from voxbox.brain.tier2 import Tier2Agent
from voxbox.brain.types import BrainContext, BrainResult, MemorySearcher
from voxbox.brain.web_evidence import (
    gather_web_evidence,
    search_outage_reply,
    web_evidence_card,
)
from voxbox.protocol.frames import CardFrame

_DEEP_VERB_RE = re.compile(
    r"\b(?:research|compare|analy[sz]e|debug|investigate|architect|refactor|summarize\s+all|"
    r"step\s+by\s+step|pros\s+and\s+cons|write\s+a\s+(?:script|program|report)|"
    r"deep\s+dive|multi[- ]step|audit|benchmark)\b",
    re.IGNORECASE,
)
_COMPOUND_RE = re.compile(r"\b(?:and\s+then|after\s+that|also\s+check|and\s+compare)\b", re.IGNORECASE)
_FOLLOWUP_RE = re.compile(
    r"^(?:what\s+about|and\s+also|also\b|try\s+again|use\s+|now\s+|can\s+you\s+also|how\s+about|compare\s+that)",
    re.IGNORECASE,
)
_TIER0_QUICK_RE = re.compile(
    r"^(?:stop|cancel|shut\s+up|quiet|never\s*mind|nvm|abort|repeat(?:\s+that)?|"
    r"say\s+that\s+again|wdym|details|more\s+details|what(?:'s|\s+is)?\s+(?:the\s+)?(?:time|date|day)|"
    r"set\s+(?:a\s+)?(?:timer|alarm)|list\s+(?:my\s+)?(?:timers?|alarms?)|"
    r"cancel\s+(?:my\s+|the\s+)?(?:timer|alarm)|"
    r"where\s+am\s+i|mute|unmute|status|ping)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class RouteDecision:
    tier: Literal[0, 1, 2]
    reason: str
    sticky: bool = False


class BrainRouter:
    """Routes turns across Tier 0 (0ms), Tier 1 (fast stream), and Tier 2 (deep agent)."""

    def __init__(
        self,
        *,
        tier0: Tier0Router | None = None,
        tier1: Tier1Client | None = None,
        tier2: Tier2Agent | None = None,
        memory: MemorySearcher | None = None,
        sticky_window_s: float = 60.0,
        deep_word_threshold: int = 30,
        web_timeout_s: float = 6.0,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.tier0 = tier0 or Tier0Router()
        self.tier1 = tier1
        self.tier2 = tier2
        self.memory = memory
        self.sticky_window_s = sticky_window_s
        self.deep_word_threshold = deep_word_threshold
        self.web_timeout_s = web_timeout_s
        self._clock = clock_fn or time.monotonic
        self._last_lane: Literal[0, 1, 2] = 1
        self._last_lane_ts: float = 0.0

    def mark_lane(self, tier: Literal[0, 1, 2]) -> None:
        self._last_lane = tier
        self._last_lane_ts = float(self._clock())

    def _is_sticky_tier2(self, text: str) -> bool:
        if self._last_lane != 2:
            return False
        elapsed = float(self._clock()) - self._last_lane_ts
        if elapsed > self.sticky_window_s:
            return False
        words = text.split()
        return bool(_FOLLOWUP_RE.match(text)) or len(words) <= 12

    def classify(self, ctx: BrainContext) -> RouteDecision:
        text = ctx.transcript.strip()
        if not ctx.pending_confirmation:
            rec = language.recognize(text)
            if (
                rec.kind in {"how_far", "nearest", "route", "transit", "control", "correction"}
                or _TIER0_QUICK_RE.match(text)
                or _HOW_FAR_RE.match(text)
            ):
                return RouteDecision(tier=0, reason="deterministic_intent", sticky=False)

        if not ctx.pending_confirmation:
            search_reason = conversation.search_reason(text, ctx.history)
            if search_reason is not None:
                return RouteDecision(tier=1, reason=f"web_{search_reason}", sticky=False)

        words = text.split()
        if _DEEP_VERB_RE.search(text) or _COMPOUND_RE.search(text) or len(words) >= self.deep_word_threshold:
            return RouteDecision(tier=2, reason="complex_or_multistep", sticky=False)

        if self._is_sticky_tier2(text):
            return RouteDecision(tier=2, reason="sticky_deep_followup", sticky=True)

        return RouteDecision(tier=1, reason="fast_conversational", sticky=False)

    def _attach_memory(self, ctx: BrainContext) -> BrainContext:
        if self.memory is None or ctx.memory_snippets:
            return ctx
        hits = self.memory.search(ctx.transcript, limit=6)
        snippets: list[str] = []
        for item in hits:
            text = str(item.get("text") or item.get("content") or item.get("summary") or "").strip()
            if text:
                snippets.append(text)
        if not snippets:
            return ctx
        return replace(ctx, memory_snippets=snippets)

    async def _gather_evidence(self, ctx: BrainContext) -> dict[str, Any]:
        host = getattr(self.tier1, "mcp_host", None) or getattr(self.tier2, "mcp_host", None)
        query = conversation.search_query(ctx.transcript, ctx.history)
        return await gather_web_evidence(
            host,
            query,
            timeout_s=self.web_timeout_s,
            abort_signal=ctx.abort_signal,
        )

    def _search_failure(self, evidence: dict[str, Any], start: float) -> BrainResult:
        message = search_outage_reply(evidence)
        return BrainResult(
            tier=1,
            spoken=message,
            full_text=message,
            provider="local",
            model="web-evidence-guard",
            total_ms=round((time.perf_counter() - start) * 1000.0, 2),
            intent="web_unavailable",
        )

    def _attach_web_card(self, result: BrainResult, evidence: dict[str, Any]) -> None:
        card = web_evidence_card(evidence)
        result.cards.append(
            CardFrame(
                id=f"web-{int(time.time() * 1000)}",
                kind=str(card.get("kind", "web_evidence")),
                title=str(card.get("title", "Web sources")),
                summary=str(card.get("summary", "")),
                payload=dict(card.get("payload", {})),
            )
        )

    async def _prepare_web(
        self, ctx: BrainContext, enriched: BrainContext, start: float
    ) -> tuple[BrainContext, dict[str, Any] | None, BrainResult | None]:
        if not conversation.needs_web_search(ctx.transcript, ctx.history):
            return enriched, None, None
        evidence = await self._gather_evidence(enriched)
        if ctx.abort_signal is not None and ctx.abort_signal.is_set():
            return enriched, None, BrainResult(tier=1, spoken="", full_text="", aborted=True)
        if not evidence.get("ok"):
            return enriched, None, self._search_failure(evidence, start)
        return replace(enriched, web_evidence=evidence), evidence, None

    async def _execute_route(
        self,
        decision: RouteDecision,
        enriched: BrainContext,
        *,
        on_delta: Callable[[str], Any] | None,
        on_filler: Callable[[str], Any] | None,
    ) -> BrainResult:
        if decision.tier == 2 and self.tier2 is not None:
            result = await self.tier2.run(enriched, on_filler=on_filler, on_delta=on_delta)
            self.mark_lane(2)
            return result
        if self.tier1 is not None:
            result = await self.tier1.complete(enriched, on_delta=on_delta)
            self.mark_lane(1)
            return result
        if self.tier2 is not None:
            result = await self.tier2.run(enriched, on_filler=on_filler, on_delta=on_delta)
            self.mark_lane(2)
            return result
        raise RuntimeError("BrainRouter requires at least tier1 or tier2 configured")

    async def handle(
        self,
        ctx: BrainContext,
        *,
        on_delta: Callable[[str], Any] | None = None,
        on_filler: Callable[[str], Any] | None = None,
    ) -> BrainResult:
        """Route and execute a turn end-to-end across Tier 0, Tier 1, or Tier 2."""
        if not ctx.pending_confirmation:
            t0_res = await self.tier0.try_handle(ctx)
            if t0_res is not None:
                return t0_res.to_brain_result()

        decision = self.classify(ctx)
        enriched = self._attach_memory(ctx)
        hint = conversation.focus_hint(ctx.transcript, ctx.history)
        if hint:
            enriched = replace(enriched, conversation_hint=hint)
        start = time.perf_counter()
        enriched, evidence, failure = await self._prepare_web(ctx, enriched, start)
        if failure is not None:
            return failure
        result = await self._execute_route(
            decision, enriched, on_delta=on_delta, on_filler=on_filler
        )
        if evidence is not None and not result.aborted:
            self._attach_web_card(result, evidence)
        if result.spoken:
            self.tier0.remember_reply(spoken=result.spoken, full_text=result.full_text)
        return result
