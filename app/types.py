from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class VerseRecord:
    id: str
    surah: int
    ayah: int
    surah_name_ar: str
    surah_name_en: str
    arabic_text: str
    english_text: str
    translator: str


@dataclass(slots=True)
class CandidateScore:
    verse: VerseRecord
    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None
    rrf_score: float = 0.0
    reranker_score: float | None = None
    coverage_score: float = 0.0
    overlap_terms: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RetrievalTrace:
    query: str
    language: str
    query_terms: list[str]
    expanded_terms: list[str]
    lexical_top: list[dict]
    dense_top: list[dict]
    fused_top: list[dict]
    reranked_top: list[dict]
    refusal_checks: dict[str, float | str | bool]


@dataclass(slots=True)
class PipelineResult:
    language: str
    mode: str
    query_terms: list[str]
    expanded_terms: list[str]
    final_candidates: list[CandidateScore]
    retrieved_ids: set[str]
    grounded: bool
    refusal_reason: str | None
    refusal_checks: dict[str, float | str | bool]
    trace: RetrievalTrace | None = None
