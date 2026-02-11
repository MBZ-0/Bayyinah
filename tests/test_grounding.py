from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from app.answering import QuranAnswerService
from app.config import Settings
from app.dense_retrieval import DenseRetriever
from app.lexical_retrieval import LexicalRetriever
from app.quran_data import QuranRepository
from app.reranker import VerseReranker
from app.retrieval_pipeline import HybridRetrievalPipeline
from app.verification import verify_citations


def build_stack(base_dir: Path) -> tuple[QuranAnswerService, HybridRetrievalPipeline]:
    fixture_path = Path("tests/fixtures/sample_verses.json")
    records = json.loads(fixture_path.read_text(encoding="utf-8"))
    base_dir.mkdir(parents=True, exist_ok=True)
    db_path = base_dir / "quran-test.db"
    repo = QuranRepository(db_path)
    repo.rebuild_from_records(records)

    settings = Settings(
        data_dir=base_dir,
        db_path=db_path,
        index_dir=base_dir / "indexes",
        lexical_top_k=80,
        dense_top_k=80,
        fused_top_k=40,
        rerank_top_k=10,
        max_citations=5,
        rrf_k=60,
        lexical_weight=1.0,
        dense_weight=1.0,
        strict_top_score_threshold=0.2,
        strict_margin_threshold=0.0,
        strict_coverage_threshold=0.08,
        lenient_top_score_threshold=0.15,
        lenient_margin_threshold=0.0,
        lenient_coverage_threshold=0.05,
        embedding_model_name="intfloat/multilingual-e5-large",
        reranker_model_name="BAAI/bge-reranker-v2-m3",
        include_arabic_dense=False,
        use_cross_encoder=False,
        auto_build_indexes=True,
        default_mode="strict",
        developer_mode=False,
        translator="Saheeh International",
        auto_bootstrap_remote=False,
        app_title="Test",
    )
    lexical = LexicalRetriever(repo=repo, settings=settings)
    dense = DenseRetriever(repo=repo, settings=settings)
    reranker = VerseReranker(settings=settings)
    pipeline = HybridRetrievalPipeline(
        settings=settings,
        lexical_retriever=lexical,
        dense_retriever=dense,
        reranker=reranker,
    )
    pipeline.prepare(force_rebuild=True)
    service = QuranAnswerService(repo=repo, settings=settings, pipeline=pipeline)
    return service, pipeline


def _make_test_dir() -> Path:
    path = Path("tests/.tmp") / str(uuid4())
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_backbiting_retrieves_49_12_top10() -> None:
    service, pipeline = build_stack(_make_test_dir())
    result = service.ask("What does the Qur'an say about backbiting?", mode="strict", debug=True)
    assert result.grounded is True
    assert any(c.reference == "49:12" for c in result.citations)

    trace_result = pipeline.run("What does the Qur'an say about backbiting?", mode="strict", debug=True)
    assert trace_result.trace is not None
    reranked_ids = [row["id"] for row in trace_result.trace.reranked_top[:10]]
    assert "49:12" in reranked_ids


def test_out_of_scope_rakah_refuses_in_strict_mode() -> None:
    service, _ = build_stack(_make_test_dir())
    result = service.ask("How many rak'ah are in Fajr according to the Qur'an?", mode="strict")
    assert result.grounded is False
    assert result.refusal_reason is not None


def test_citation_verifier_detects_hallucinated_reference() -> None:
    service, pipeline = build_stack(_make_test_dir())
    result = service.ask("What does the Qur'an say about justice?", mode="strict")
    assert result.grounded is True

    retrieved = pipeline.run("What does the Qur'an say about justice?", mode="strict", debug=False).retrieved_ids
    ok, errors = verify_citations(
        answer_text=result.answer + "\nAnd also 99:99",
        citations=result.citations,
        retrieved_ids=retrieved,
    )
    assert ok is False
    assert any("99:99" in error for error in errors)
