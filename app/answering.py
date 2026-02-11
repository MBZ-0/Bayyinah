from __future__ import annotations

from app.config import Settings
from app.models import AskResponse, Citation
from app.quran_data import QuranRepository
from app.retrieval_pipeline import HybridRetrievalPipeline
from app.text_utils import build_excerpt
from app.verification import verify_citations


class QuranAnswerService:
    def __init__(self, repo: QuranRepository, settings: Settings, pipeline: HybridRetrievalPipeline):
        self.repo = repo
        self.settings = settings
        self.pipeline = pipeline

    def ask(self, question: str, mode: str | None = None, debug: bool = False) -> AskResponse:
        pipeline_result = self.pipeline.run(question=question, mode=mode, debug=debug)
        top_candidates = pipeline_result.final_candidates[: self.settings.max_citations]
        citations = [self._to_citation(candidate, pipeline_result.query_terms, pipeline_result.language) for candidate in top_candidates]
        limitations = self._limitations_for_mode(pipeline_result.mode)

        if not pipeline_result.grounded:
            answer = self._compose_refusal_answer(
                refusal_reason=pipeline_result.refusal_reason
                or "I can't answer from the Qur'an dataset with sufficient confidence.",
                citations=citations,
            )
            response = AskResponse(
                grounded=False,
                answer=answer,
                refusal_reason=pipeline_result.refusal_reason,
                citations=citations[: min(2, len(citations))],
                mode=pipeline_result.mode,
                limitations=limitations,
                debug=self._build_debug_payload(pipeline_result),
            )
            return response

        answer = self._compose_grounded_answer(citations=citations, mode=pipeline_result.mode)
        verified, errors = verify_citations(
            answer_text=answer,
            citations=citations,
            retrieved_ids=pipeline_result.retrieved_ids,
        )
        if not verified:
            safe_reason = (
                "Citation verification failed after generation. Refusing to avoid unsupported references."
            )
            return AskResponse(
                grounded=False,
                answer=self._compose_refusal_answer(refusal_reason=safe_reason, citations=citations[:2]),
                refusal_reason=safe_reason + " " + "; ".join(errors),
                citations=citations[:2],
                mode=pipeline_result.mode,
                limitations=limitations,
                debug=self._build_debug_payload(pipeline_result, verifier_errors=errors),
            )

        return AskResponse(
            grounded=True,
            answer=answer,
            citations=citations,
            mode=pipeline_result.mode,
            limitations=limitations,
            debug=self._build_debug_payload(pipeline_result),
        )

    @staticmethod
    def _to_citation(candidate, query_terms: list[str], language: str) -> Citation:
        verse = candidate.verse
        excerpt = build_excerpt(
            text=verse.english_text,
            query_terms=query_terms,
            language="en" if language != "ar" else "ar",
        )
        final_score = float(candidate.reranker_score or candidate.rrf_score)
        return Citation(
            reference=verse.id,
            surah=verse.surah,
            ayah=verse.ayah,
            surah_name_en=verse.surah_name_en,
            surah_name_ar=verse.surah_name_ar,
            arabic=verse.arabic_text,
            english=verse.english_text,
            excerpt=excerpt,
            overlap_tokens=list(candidate.overlap_terms),
            score=round(final_score, 6),
            bm25_score=candidate.bm25_score,
            dense_score=candidate.dense_score,
            reranker_score=candidate.reranker_score,
            rrf_score=round(candidate.rrf_score, 6),
        )

    @staticmethod
    def _compose_grounded_answer(citations: list[Citation], mode: str) -> str:
        top = citations[0]
        lines = [
            "Answer:",
            (
                f"The verse {top.reference} ({top.surah_name_en}) directly addresses this topic with: "
                f"\"{top.excerpt}\""
            ),
        ]
        if len(citations) > 1:
            follow_refs = ", ".join(c.reference for c in citations[1:4])
            lines.append(f"Additional supporting verses: {follow_refs}.")
        if mode == "lenient":
            lines.append(
                "This is thematic related guidance (lenient mode), not a definitive legal ruling."
            )

        lines.extend(
            [
                "",
                "Citations:",
                *[f"- {c.reference}" for c in citations],
                "",
                "Evidence:",
                *[
                    f"- {c.reference} | AR: {c.arabic} | EN: {c.excerpt}"
                    for c in citations
                ],
                "",
                "Limitations:",
                "- Qur'an-only textual grounding; no hadith or fiqh synthesis in this response.",
                "- This is informational and not a binding fatwa.",
            ]
        )
        return "\n".join(lines)

    @staticmethod
    def _compose_refusal_answer(refusal_reason: str, citations: list[Citation]) -> str:
        lines = [
            "Answer:",
            "I can't answer from the Qur'an dataset.",
            "",
            "Why Refused:",
            f"- {refusal_reason}",
            "",
            "Citations:",
        ]
        if citations:
            lines.extend(f"- {citation.reference} (low-confidence context only)" for citation in citations)
        else:
            lines.append("- None")
        lines.extend(
            [
                "",
                "Evidence:",
            ]
        )
        if citations:
            lines.extend(f"- {c.reference} | AR: {c.arabic} | EN: {c.excerpt}" for c in citations)
        else:
            lines.append("- No sufficiently relevant verses were retrieved.")
        lines.extend(
            [
                "",
                "Limitations:",
                "- Retrieval confidence did not meet grounding thresholds.",
                "- Qur'an-only grounding prevents speculative answers.",
            ]
        )
        return "\n".join(lines)

    @staticmethod
    def _limitations_for_mode(mode: str) -> list[str]:
        limits = [
            "Qur'an-only textual grounding.",
            "Not a fatwa and not a binding legal ruling.",
        ]
        if mode == "lenient":
            limits.append("Lenient mode may return related guidance when direct wording is absent.")
        return limits

    @staticmethod
    def _build_debug_payload(pipeline_result, verifier_errors: list[str] | None = None) -> dict | None:
        if pipeline_result.trace is None:
            return None
        payload = {
            "query": pipeline_result.trace.query,
            "language": pipeline_result.trace.language,
            "query_terms": pipeline_result.trace.query_terms,
            "expanded_terms": pipeline_result.trace.expanded_terms,
            "lexical_top": pipeline_result.trace.lexical_top,
            "dense_top": pipeline_result.trace.dense_top,
            "fused_top": pipeline_result.trace.fused_top,
            "reranked_top": pipeline_result.trace.reranked_top,
            "refusal_checks": pipeline_result.trace.refusal_checks,
        }
        if verifier_errors:
            payload["verifier_errors"] = verifier_errors
        return payload
