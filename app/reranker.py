from __future__ import annotations

import math

from app.config import Settings
from app.text_utils import coverage_ratio, tokenize_query
from app.types import CandidateScore


class VerseReranker:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.backend_name = "heuristic-fallback"
        self._model = None
        if settings.use_cross_encoder:
            self._try_load_cross_encoder(settings.reranker_model_name)

    @property
    def has_cross_encoder(self) -> bool:
        return self._model is not None

    def rerank(
        self,
        query: str,
        query_terms: list[str],
        language: str,
        candidates: list[CandidateScore],
    ) -> list[CandidateScore]:
        if not candidates:
            return []

        if not query_terms:
            query_terms = tokenize_query(query, language=language)

        if self._model is not None:
            pairs = [(query, self._candidate_text(c, language)) for c in candidates]
            raw_scores = self._model.predict(pairs)
            scores = [self._sigmoid(float(s)) for s in raw_scores]
            for candidate, score in zip(candidates, scores):
                candidate.reranker_score = float(round(score, 6))
                coverage, overlaps = coverage_ratio(
                    query_terms=query_terms,
                    verse_text=self._candidate_text(candidate, language),
                    language=language,
                )
                candidate.coverage_score = float(round(coverage, 6))
                candidate.overlap_terms = overlaps
        else:
            self._heuristic_scores(query_terms=query_terms, language=language, candidates=candidates)

        ranked = sorted(
            candidates,
            key=lambda c: (
                c.reranker_score if c.reranker_score is not None else 0.0,
                c.rrf_score,
            ),
            reverse=True,
        )
        return ranked[: self.settings.rerank_top_k]

    def _heuristic_scores(
        self,
        query_terms: list[str],
        language: str,
        candidates: list[CandidateScore],
    ) -> None:
        max_rrf = max((candidate.rrf_score for candidate in candidates), default=1.0) or 1.0
        for candidate in candidates:
            text = self._candidate_text(candidate, language)
            coverage, overlaps = coverage_ratio(query_terms=query_terms, verse_text=text, language=language)
            candidate.coverage_score = float(round(coverage, 6))
            candidate.overlap_terms = overlaps
            dense_component = ((candidate.dense_score or 0.0) + 1.0) / 2.0
            rrf_component = candidate.rrf_score / max_rrf
            score = (0.55 * coverage) + (0.3 * dense_component) + (0.15 * rrf_component)
            candidate.reranker_score = float(round(score, 6))

    def _candidate_text(self, candidate: CandidateScore, language: str) -> str:
        if language == "ar":
            return f"{candidate.verse.arabic_text}\n{candidate.verse.english_text}"
        return candidate.verse.english_text

    def _try_load_cross_encoder(self, model_name: str) -> None:
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(model_name)
            self.backend_name = model_name
        except Exception:  # noqa: BLE001
            self._model = None
            self.backend_name = "heuristic-fallback"

    @staticmethod
    def _sigmoid(value: float) -> float:
        return 1.0 / (1.0 + math.exp(-value))
