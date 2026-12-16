"""FTS5 candidate retrieval and hybrid RRF (k=60) + temporal decay + MMR ranking."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

import numpy as np

from voxbox.memory.embedders import HashEmbedder
from voxbox.memory.models import (
    DEFAULT_HALF_LIFE_DAYS,
    DEFAULT_MMR_LAMBDA,
    DEFAULT_RRF_K,
    FactRecord,
    MemoryHit,
    row_to_fact,
)
from voxbox.memory.vec_worker import VecHit

_FTS_WORD_RE = re.compile(r"[A-Za-z0-9_]+")

_FTS_SQL_CLEAN = """
SELECT f.id
FROM facts_fts
JOIN facts f ON f.id = facts_fts.rowid
WHERE facts_fts MATCH ? AND f.quarantined = 0
ORDER BY bm25(facts_fts) ASC
LIMIT ?
"""

_FTS_SQL_ALL = """
SELECT f.id
FROM facts_fts
JOIN facts f ON f.id = facts_fts.rowid
WHERE facts_fts MATCH ?
ORDER BY bm25(facts_fts) ASC
LIMIT ?
"""

_FACTS_BY_IDS_CLEAN = """
SELECT * FROM facts
WHERE id IN (SELECT value FROM json_each(?)) AND quarantined = 0
"""

_FACTS_BY_IDS_ALL = """
SELECT * FROM facts
WHERE id IN (SELECT value FROM json_each(?))
"""


@dataclass(frozen=True, slots=True)
class SearchOptions:
    """Validated keyword options for MemoryStore.search / asearch."""

    include_quarantined: bool = False
    vec_timeout_s: float | None = None
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS
    mmr_lambda: float = DEFAULT_MMR_LAMBDA
    rrf_k: int = DEFAULT_RRF_K
    debug_vec_delay_s: float = 0.0

    @classmethod
    def from_kwargs(cls, kwargs: dict[str, Any]) -> SearchOptions:
        valid = {
            "include_quarantined",
            "vec_timeout_s",
            "half_life_days",
            "mmr_lambda",
            "rrf_k",
            "_debug_vec_delay_s",
        }
        unknown = set(kwargs) - valid
        if unknown:
            raise TypeError(f"Unexpected search options: {sorted(unknown)}")
        return cls(
            include_quarantined=bool(kwargs.get("include_quarantined", False)),
            vec_timeout_s=kwargs.get("vec_timeout_s"),
            half_life_days=float(kwargs.get("half_life_days", DEFAULT_HALF_LIFE_DAYS)),
            mmr_lambda=float(kwargs.get("mmr_lambda", DEFAULT_MMR_LAMBDA)),
            rrf_k=int(kwargs.get("rrf_k", DEFAULT_RRF_K)),
            debug_vec_delay_s=float(kwargs.get("_debug_vec_delay_s", 0.0)),
        )


def sanitize_fts_query(query: str) -> str:
    """Convert arbitrary user text into a safe FTS5 OR-quoted token expression."""
    tokens = _FTS_WORD_RE.findall(query)
    if not tokens:
        return ""
    deduped: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            deduped.append(f'"{low}"')
        if len(deduped) >= 16:
            break
    return " OR ".join(deduped)


def fetch_fts_candidates(
    conn: sqlite3.Connection,
    query: str,
    candidate_k: int,
    *,
    include_quarantined: bool,
) -> list[int]:
    """Run parameterized FTS5 BM25 retrieval without dynamic SQL interpolation."""
    fts_q = sanitize_fts_query(query)
    if not fts_q:
        return []
    sql = _FTS_SQL_ALL if include_quarantined else _FTS_SQL_CLEAN
    try:
        rows = conn.execute(sql, (fts_q, candidate_k)).fetchall()
    except sqlite3.OperationalError:
        return []
    return [int(r[0]) for r in rows]


def fetch_facts_by_ids(
    conn: sqlite3.Connection,
    fact_ids: list[int],
    *,
    include_quarantined: bool,
) -> dict[int, FactRecord]:
    """Fetch facts matching fact_ids using parameterized json_each(?)."""
    if not fact_ids:
        return {}
    sql = _FACTS_BY_IDS_ALL if include_quarantined else _FACTS_BY_IDS_CLEAN
    rows = conn.execute(sql, (json.dumps(fact_ids),)).fetchall()
    return {int(r["id"]): row_to_fact(r) for r in rows}


def _apply_mmr(
    candidates: list[dict[str, Any]],
    limit: int,
    mmr_lambda: float,
    sim_embedder: HashEmbedder,
) -> list[dict[str, Any]]:
    if len(candidates) <= 1 or limit <= 0:
        return candidates[:limit]

    max_score = max(c["score"] for c in candidates) or 1.0
    vecs = [sim_embedder.embed(c["text"]) for c in candidates]
    selected: list[int] = []
    remaining = list(range(len(candidates)))

    while remaining and len(selected) < limit:
        best_idx = remaining[0]
        best_mmr = -math.inf
        for idx in remaining:
            rel = candidates[idx]["score"] / max_score
            redundancy = (
                max(float(np.dot(vecs[idx], vecs[s])) for s in selected) if selected else 0.0
            )
            mmr = mmr_lambda * rel - (1.0 - mmr_lambda) * max(0.0, redundancy)
            if mmr > best_mmr:
                best_mmr = mmr
                best_idx = idx
        selected.append(best_idx)
        remaining.remove(best_idx)

    return [candidates[i] for i in selected]


def fuse_and_rank(
    facts_by_id: dict[int, FactRecord],
    fts_ids: list[int],
    vec_hits: list[VecHit],
    *,
    now_ts: float,
    limit: int,
    options: SearchOptions,
    vec_fallback: bool,
    sim_embedder: HashEmbedder,
) -> list[MemoryHit]:
    """Merge FTS5 + vec ranks with RRF (k=60), apply exponential decay, and diversify via MMR."""
    fts_ranks = {fid: rank for rank, fid in enumerate(fts_ids, start=1)}
    vec_ranks = {vh.fact_id: rank for rank, vh in enumerate(vec_hits, start=1)}

    scored: list[dict[str, Any]] = []
    half_life = max(options.half_life_days, 1e-6)
    for fid, fact in facts_by_id.items():
        f_rank = fts_ranks.get(fid)
        v_rank = vec_ranks.get(fid)
        rrf = (1.0 / (options.rrf_k + f_rank) if f_rank is not None else 0.0) + (
            1.0 / (options.rrf_k + v_rank) if v_rank is not None else 0.0
        )
        age_days = max(0.0, (now_ts - fact.updated_ts) / 86400.0)
        decay = math.exp(-math.log(2.0) * age_days / half_life)
        scored.append(
            {
                "fact": fact,
                "text": fact.text,
                "score": rrf * decay,
                "rrf_score": rrf,
                "decay_factor": decay,
                "fts_rank": f_rank,
                "vec_rank": v_rank,
            }
        )

    scored.sort(key=lambda item: item["score"], reverse=True)
    selected = _apply_mmr(scored, limit=limit, mmr_lambda=options.mmr_lambda, sim_embedder=sim_embedder)
    return [
        MemoryHit(
            fact_id=item["fact"].id,
            text=item["fact"].text,
            score=item["score"],
            rrf_score=item["rrf_score"],
            decay_factor=item["decay_factor"],
            source=item["fact"].source,
            trust=item["fact"].trust,
            category=item["fact"].category,
            created_ts=item["fact"].created_ts,
            updated_ts=item["fact"].updated_ts,
            fts_rank=item["fts_rank"],
            vec_rank=item["vec_rank"],
            vec_fallback=vec_fallback,
        )
        for item in selected
    ]
