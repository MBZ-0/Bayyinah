from __future__ import annotations

from app.config import Settings
from app.dense_retrieval import DenseRetriever
from app.fusion import reciprocal_rank_fusion
from app.lexical_retrieval import LexicalRetriever
from app.reranker import VerseReranker
from app.text_utils import detect_query_language, expand_query_terms, tokenize_query
from app.types import CandidateScore, PipelineResult, RetrievalTrace


class HybridRetrievalPipeline:
    def __init__(
        self,
        settings: Settings,
        lexical_retriever: LexicalRetriever,
        dense_retriever: DenseRetriever,
        reranker: VerseReranker,
    ):
        self.settings = settings
        self.lexical_retriever = lexical_retriever
        self.dense_retriever = dense_retriever
        self.reranker = reranker

    def prepare(self, force_rebuild: bool = False) -> None:
        self.dense_retriever.ensure_index(force_rebuild=force_rebuild)

    def run(self, question: str, mode: str | None = None, debug: bool = False) -> PipelineResult:
        clean_question = " ".join(question.split())
        language = detect_query_language(clean_question)
        query_terms = tokenize_query(clean_question, language=language)
        expanded_terms = expand_query_terms(clean_question, query_terms, language=language)
        effective_mode = self._effective_mode(mode)

        if not query_terms and language != "ar":
            return PipelineResult(
                language=language,
                mode=effective_mode,
                query_terms=query_terms,
                expanded_terms=expanded_terms,
                final_candidates=[],
                retrieved_ids=set(),
                grounded=False,
                refusal_reason="The question is too vague for Qur'an-grounded retrieval.",
                refusal_checks={"reason": "no_query_terms"},
                trace=None,
            )

        lexical_hits = self.lexical_retriever.retrieve(expanded_terms=expanded_terms)
        dense_hits = self.dense_retriever.retrieve(
            query=clean_question,
            language=language,
            limit=self.settings.dense_top_k,
        )
        fused = reciprocal_rank_fusion(lexical_hits=lexical_hits, dense_hits=dense_hits, settings=self.settings)
        reranked = self.reranker.rerank(
            query=clean_question,
            query_terms=expanded_terms if expanded_terms else query_terms,
            language=language,
            candidates=fused,
        )
        grounded, refusal_reason, checks = self._refusal_gate(
            mode=effective_mode,
            reranked=reranked,
            query_terms=expanded_terms if expanded_terms else query_terms,
        )
        retrieved_ids = {candidate.verse.id for candidate in reranked}

        trace = None
        if debug or self.settings.developer_mode:
            trace = RetrievalTrace(
                query=clean_question,
                language=language,
                query_terms=query_terms,
                expanded_terms=expanded_terms,
                lexical_top=[self._debug_candidate(c) for c in lexical_hits[:50]],
                dense_top=[self._debug_candidate(c) for c in dense_hits[:50]],
                fused_top=[self._debug_candidate(c) for c in fused[:50]],
                reranked_top=[self._debug_candidate(c) for c in reranked],
                refusal_checks=checks,
            )

        return PipelineResult(
            language=language,
            mode=effective_mode,
            query_terms=query_terms,
            expanded_terms=expanded_terms,
            final_candidates=reranked,
            retrieved_ids=retrieved_ids,
            grounded=grounded,
            refusal_reason=refusal_reason,
            refusal_checks=checks,
            trace=trace,
        )

    def _refusal_gate(
        self,
        mode: str,
        reranked: list[CandidateScore],
        query_terms: list[str],
    ) -> tuple[bool, str | None, dict[str, float | str | bool]]:
        if not reranked:
            return (
                False,
                "I can't answer from the Qur'an dataset because no relevant verses were retrieved.",
                {"trigger": "empty_retrieval"},
            )

        top = reranked[0]
        top_score = float(top.reranker_score or 0.0)
        top_coverage = float(top.coverage_score or 0.0)
        second_score = float(reranked[1].reranker_score or 0.0) if len(reranked) > 1 else 0.0
        margin = top_score - second_score
        both_methods = bool(top.bm25_rank is not None and top.dense_rank is not None)
        high_support = sum(1 for c in reranked[:5] if float(c.reranker_score or 0.0) >= (top_score - 0.05))
        direct_term_hit = bool(top.overlap_terms)
        checks: dict[str, float | str | bool] = {
            "mode": mode,
            "top_score": round(top_score, 6),
            "second_score": round(second_score, 6),
            "margin": round(margin, 6),
            "top_coverage": round(top_coverage, 6),
            "both_methods_top1": both_methods,
            "high_support_count_top5": high_support,
            "direct_term_hit_top1": direct_term_hit,
            "query_terms_count": len(query_terms),
        }

        if mode == "lenient":
            passes = (
                top_score >= self.settings.lenient_top_score_threshold
                and top_coverage >= self.settings.lenient_coverage_threshold
                and margin >= self.settings.lenient_margin_threshold
            )
            checks["threshold_top"] = self.settings.lenient_top_score_threshold
            checks["threshold_margin"] = self.settings.lenient_margin_threshold
            checks["threshold_coverage"] = self.settings.lenient_coverage_threshold
            checks["passed"] = passes
            if passes:
                return True, None, checks
            return (
                False,
                "I can't answer from the Qur'an dataset with enough confidence in lenient mode.",
                checks,
            )

        passes = (
            top_score >= self.settings.strict_top_score_threshold
            and margin >= self.settings.strict_margin_threshold
            and top_coverage >= self.settings.strict_coverage_threshold
            and (both_methods or high_support >= 2 or direct_term_hit)
        )
        checks["threshold_top"] = self.settings.strict_top_score_threshold
        checks["threshold_margin"] = self.settings.strict_margin_threshold
        checks["threshold_coverage"] = self.settings.strict_coverage_threshold
        checks["passed"] = passes
        if passes:
            return True, None, checks
        return (
            False,
            "I can't answer from the Qur'an dataset because evidence is weak or ambiguous under strict grounding.",
            checks,
        )

    def _effective_mode(self, requested: str | None) -> str:
        mode = (requested or self.settings.default_mode).strip().lower()
        return "lenient" if mode == "lenient" else "strict"

    @staticmethod
    def _debug_candidate(candidate: CandidateScore) -> dict[str, float | str | int | list[str] | None]:
        return {
            "id": candidate.verse.id,
            "bm25_rank": candidate.bm25_rank,
            "bm25_score": candidate.bm25_score,
            "dense_rank": candidate.dense_rank,
            "dense_score": candidate.dense_score,
            "rrf_score": round(candidate.rrf_score, 6),
            "reranker_score": candidate.reranker_score,
            "coverage_score": candidate.coverage_score,
            "overlap_terms": candidate.overlap_terms,
        }
