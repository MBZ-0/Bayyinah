from __future__ import annotations

from app.config import Settings
from app.types import CandidateScore


def reciprocal_rank_fusion(
    lexical_hits: list[CandidateScore],
    dense_hits: list[CandidateScore],
    settings: Settings,
) -> list[CandidateScore]:
    pool: dict[str, CandidateScore] = {}
    for hit in lexical_hits:
        key = hit.verse.id
        pool[key] = CandidateScore(
            verse=hit.verse,
            bm25_rank=hit.bm25_rank,
            bm25_score=hit.bm25_score,
            dense_rank=None,
            dense_score=None,
            rrf_score=0.0,
        )
    for hit in dense_hits:
        key = hit.verse.id
        current = pool.get(key)
        if current is None:
            pool[key] = CandidateScore(
                verse=hit.verse,
                bm25_rank=None,
                bm25_score=None,
                dense_rank=hit.dense_rank,
                dense_score=hit.dense_score,
                rrf_score=0.0,
            )
            continue
        current.dense_rank = hit.dense_rank
        current.dense_score = hit.dense_score

    for candidate in pool.values():
        if candidate.bm25_rank is not None:
            candidate.rrf_score += settings.lexical_weight / (settings.rrf_k + candidate.bm25_rank)
        if candidate.dense_rank is not None:
            candidate.rrf_score += settings.dense_weight / (settings.rrf_k + candidate.dense_rank)

    fused = sorted(pool.values(), key=lambda c: c.rrf_score, reverse=True)
    return fused[: settings.fused_top_k]
