from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


DEFAULT_DISCLAIMER = (
    "Qur'an-only informational response. Not a fatwa and not a binding religious ruling."
)


class AskRequest(BaseModel):
    question: str = Field(min_length=5, max_length=500)
    mode: Literal["strict", "lenient"] | None = None
    debug: bool = False


class Citation(BaseModel):
    reference: str
    surah: int
    ayah: int
    surah_name_en: str
    surah_name_ar: str
    arabic: str
    english: str
    excerpt: str
    overlap_tokens: list[str] = Field(default_factory=list)
    score: float
    bm25_score: float | None = None
    dense_score: float | None = None
    reranker_score: float | None = None
    rrf_score: float | None = None


class AskResponse(BaseModel):
    grounded: bool
    answer: str
    refusal_reason: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    disclaimer: str = DEFAULT_DISCLAIMER
    mode: Literal["strict", "lenient"] = "strict"
    limitations: list[str] = Field(default_factory=list)
    debug: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    status: str
    verses_loaded: int
    bootstrap_error: str | None = None
    embedding_backend: str | None = None
    reranker_backend: str | None = None
