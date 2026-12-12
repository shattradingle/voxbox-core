"""Nightly 3-phase Dreaming consolidation (Light / REM / Deep) with quarantine and decay."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from voxbox.memory.files import MemoryFileStore, normalize_paragraph
from voxbox.memory.scanner import TRUST_AUTO, InjectionScanner
from voxbox.memory.store import FactRecord, MemoryStore
from voxbox.memory.vec_worker import HashEmbedder


@dataclass(frozen=True, slots=True)
class DreamConfig:
    """Tuning parameters for the 3-phase Dreaming consolidation cycle."""

    half_life_days: float = 30.0
    light_min_salience: float = 0.25
    promote_min_salience: float = 0.50
    cluster_similarity_threshold: float = 0.75
    life_now_min_weight: float = 0.10
    max_facts_per_run: int = 500
    lookback_days: float | None = None


@dataclass(frozen=True, slots=True)
class DreamReport:
    """Structured summary of a 3-phase Dreaming consolidation run."""

    light_examined: int
    light_kept: int
    skipped_untrusted: int
    skipped_system: int
    skipped_low_salience: int
    rem_clusters: int
    rem_candidates: int
    rem_merged_duplicates: int
    deep_promoted: int
    deep_skipped_duplicates: int
    promoted_paragraphs: tuple[str, ...]
    life_now_decayed: int
    wal_bytes_after: int
    phases_run: tuple[str, ...] = ("light", "rem", "deep")


@dataclass(slots=True)
class _LightItem:
    fact: FactRecord
    salience: float
    vec: np.ndarray


@dataclass(slots=True)
class _RemCandidate:
    canonical_text: str
    salience: float
    fact_ids: list[int]


class DreamingEngine:
    """Nightly 3-phase memory consolidator: Light (triage/decay) -> REM (cluster) -> Deep (promote)."""

    def __init__(
        self,
        store: MemoryStore,
        file_store: MemoryFileStore,
        *,
        scanner: InjectionScanner | None = None,
        config: DreamConfig | None = None,
    ) -> None:
        self.store = store
        self.file_store = file_store
        self.scanner = scanner or store.scanner
        self.config = config or DreamConfig()
        self._cluster_embedder = HashEmbedder(dim=256)

    def _phase_light(
        self, facts: list[FactRecord], now_ts: float
    ) -> tuple[list[_LightItem], int, int, int]:
        """Phase 1 (Light): Quarantine/system sweep and exponential salience decay."""
        kept: list[_LightItem] = []
        skipped_untrusted = 0
        skipped_system = 0
        skipped_low_salience = 0

        for fact in facts:
            rescan = self.scanner.scan(fact.text, source=fact.source)
            if (
                fact.quarantined
                or fact.trust != TRUST_AUTO
                or rescan.quarantined
                or rescan.trust != TRUST_AUTO
            ):
                skipped_untrusted += 1
                continue

            if fact.origin_class == "system" or rescan.origin_class == "system":
                skipped_system += 1
                continue

            age_days = max(0.0, (now_ts - fact.updated_ts) / 86400.0)
            decay = math.exp(
                -math.log(2.0) * age_days / max(self.config.half_life_days, 1e-6)
            )
            access_boost = min(0.20, 0.04 * fact.access_count)
            salience = (fact.importance + access_boost) * decay

            if salience < self.config.light_min_salience:
                skipped_low_salience += 1
                continue

            kept.append(
                _LightItem(
                    fact=fact,
                    salience=salience,
                    vec=self._cluster_embedder.embed(fact.text),
                )
            )

        return kept, skipped_untrusted, skipped_system, skipped_low_salience

    def _phase_rem(self, light_items: list[_LightItem]) -> tuple[list[_RemCandidate], int]:
        """Phase 2 (REM): Cluster near-duplicate items and synthesize canonical candidates."""
        ordered = sorted(
            light_items,
            key=lambda item: (item.salience, item.fact.updated_ts),
            reverse=True,
        )
        clusters: list[list[_LightItem]] = []
        cluster_reps: list[tuple[np.ndarray, str]] = []

        for item in ordered:
            norm_item = normalize_paragraph(item.fact.text)
            matched_idx: int | None = None
            for idx, (rep_vec, rep_norm) in enumerate(cluster_reps):
                if norm_item == rep_norm:
                    matched_idx = idx
                    break
                sim = float(np.dot(item.vec, rep_vec))
                if sim >= self.config.cluster_similarity_threshold:
                    matched_idx = idx
                    break
            if matched_idx is not None:
                clusters[matched_idx].append(item)
            else:
                clusters.append([item])
                cluster_reps.append((item.vec, norm_item))

        candidates: list[_RemCandidate] = []
        merged_duplicates = 0
        for group in clusters:
            merged_duplicates += len(group) - 1
            rep = group[0]
            canonical_text = rep.fact.text.strip()
            # Defense-in-depth scan before passing to Deep phase
            check = self.scanner.scan(canonical_text, source=rep.fact.source)
            if check.quarantined or check.trust != TRUST_AUTO or check.origin_class == "system":
                continue
            corroboration_boost = 0.08 * (len(group) - 1)
            salience = min(1.0, rep.salience + corroboration_boost)
            candidates.append(
                _RemCandidate(
                    canonical_text=canonical_text,
                    salience=salience,
                    fact_ids=[m.fact.id for m in group],
                )
            )

        return candidates, merged_duplicates

    def _phase_deep(
        self, candidates: list[_RemCandidate], now_ts: float
    ) -> tuple[int, int, list[str], int]:
        """Phase 3 (Deep): Append-only promotion to MEMORY.md + LIFE_NOW.md bucket decay."""
        promoted_count = 0
        skipped_duplicates = 0
        promoted_paragraphs: list[str] = []
        ids_to_mark: list[int] = []

        for cand in candidates:
            if cand.salience < self.config.promote_min_salience:
                continue
            added, _ = self.file_store.append_paragraph("MEMORY.md", cand.canonical_text)
            ids_to_mark.extend(cand.fact_ids)
            if added:
                promoted_count += 1
                promoted_paragraphs.append(cand.canonical_text)
            else:
                skipped_duplicates += 1

        if ids_to_mark:
            self.store.mark_facts_promoted(ids_to_mark, promoted_ts=now_ts)

        life_now_decayed = self.file_store.decay_life_now(
            now_ts=now_ts,
            min_weight=self.config.life_now_min_weight,
        )
        return promoted_count, skipped_duplicates, promoted_paragraphs, life_now_decayed

    def run(self, *, now_ts: float | None = None) -> DreamReport:
        """Execute all three Dreaming phases (Light -> REM -> Deep) and checkpoint WAL."""
        started = time.time()
        now = now_ts if now_ts is not None else started
        since_ts = (
            now - self.config.lookback_days * 86400.0
            if self.config.lookback_days is not None
            else None
        )

        facts = self.store.list_unpromoted_facts(
            limit=self.config.max_facts_per_run,
            since_ts=since_ts,
        )
        light_kept, skipped_untrusted, skipped_system, skipped_low_salience = (
            self._phase_light(facts, now)
        )
        rem_candidates, rem_merged_duplicates = self._phase_rem(light_kept)
        deep_promoted, deep_skipped_duplicates, promoted_paragraphs, life_now_decayed = (
            self._phase_deep(rem_candidates, now)
        )

        finished = time.time()
        self.store.record_dream_run(
            {
                "started_ts": started,
                "finished_ts": finished,
                "light_examined": len(facts),
                "rem_clusters": len(rem_candidates),
                "deep_promoted": deep_promoted,
                "skipped_untrusted": skipped_untrusted,
                "skipped_system": skipped_system,
                "skipped_duplicates": deep_skipped_duplicates,
            }
        )
        ckpt = self.store.checkpoint()

        return DreamReport(
            light_examined=len(facts),
            light_kept=len(light_kept),
            skipped_untrusted=skipped_untrusted,
            skipped_system=skipped_system,
            skipped_low_salience=skipped_low_salience,
            rem_clusters=len(rem_candidates),
            rem_candidates=len(rem_candidates),
            rem_merged_duplicates=rem_merged_duplicates,
            deep_promoted=deep_promoted,
            deep_skipped_duplicates=deep_skipped_duplicates,
            promoted_paragraphs=tuple(promoted_paragraphs),
            life_now_decayed=life_now_decayed,
            wal_bytes_after=ckpt.wal_bytes_after,
            phases_run=("light", "rem", "deep"),
        )


class DreamingConsolidator(DreamingEngine):
    """Convenience facade accepting markdown_dir directly and providing async run_cycle()."""

    def __init__(
        self,
        store: MemoryStore,
        *,
        markdown_dir: Path | str | None = None,
        file_store: MemoryFileStore | None = None,
        scanner: InjectionScanner | None = None,
        config: DreamConfig | None = None,
    ) -> None:
        if file_store is None:
            if markdown_dir is None:
                raise ValueError("Either markdown_dir or file_store must be provided")
            file_store = MemoryFileStore(markdown_dir)
        super().__init__(store=store, file_store=file_store, scanner=scanner, config=config)

    async def run_cycle(self, *, now_ts: float | None = None) -> DreamReport:
        return await asyncio.to_thread(self.run, now_ts=now_ts)
