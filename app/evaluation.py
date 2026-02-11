from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.answering import QuranAnswerService
from app.config import Settings, get_settings
from app.dense_retrieval import DenseRetriever
from app.lexical_retrieval import LexicalRetriever
from app.quran_data import QuranRepository
from app.reranker import VerseReranker
from app.retrieval_pipeline import HybridRetrievalPipeline


@dataclass
class EvalItem:
    id: str
    question: str
    expected_refs: list[str]
    should_refuse: bool
    mode: str


def load_gold_set(path: Path) -> list[EvalItem]:
    items: list[EvalItem] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        items.append(
            EvalItem(
                id=raw["id"],
                question=raw["question"],
                expected_refs=list(raw.get("expected_refs", [])),
                should_refuse=bool(raw.get("should_refuse", False)),
                mode=(raw.get("mode") or "strict").lower(),
            )
        )
    return items


def evaluate(
    service: QuranAnswerService,
    pipeline: HybridRetrievalPipeline,
    items: list[EvalItem],
) -> tuple[dict[str, float], list[str]]:
    recall_hits = 0
    mrr_sum = 0.0
    ndcg_sum = 0.0
    refusal_correct = 0
    hallucinations = 0
    non_refusal_count = 0
    failures: list[str] = []
    per_item: dict[str, dict[str, Any]] = {}

    for item in items:
        pipeline_result = pipeline.run(item.question, mode=item.mode, debug=True)
        response = service.ask(item.question, mode=item.mode, debug=True)
        trace = pipeline_result.trace
        candidate_pool = _pool_from_trace(trace)
        reranked_top10 = [entry["id"] for entry in (trace.reranked_top[:10] if trace else [])]
        expected = set(item.expected_refs)

        if expected:
            recall_hit = bool(expected.intersection(set(candidate_pool[:50])))
            if recall_hit:
                recall_hits += 1
            rr = _reciprocal_rank(reranked_top10, expected)
            mrr_sum += rr
            ndcg_sum += _ndcg_at_k(reranked_top10, expected, k=10)

        refusal_ok = (not response.grounded) if item.should_refuse else response.grounded
        if refusal_ok:
            refusal_correct += 1

        hallucinated = any(c.reference not in pipeline_result.retrieved_ids for c in response.citations)
        if hallucinated:
            hallucinations += 1

        if not item.should_refuse:
            non_refusal_count += 1

        per_item[item.id] = {
            "grounded": response.grounded,
            "top10": reranked_top10,
            "expected": sorted(expected),
            "refusal_reason": response.refusal_reason,
            "hallucinated": hallucinated,
        }

    ref_items = max(1, non_refusal_count)
    metrics = {
        "count": float(len(items)),
        "recall@50": recall_hits / max(1, non_refusal_count),
        "mrr@10": mrr_sum / ref_items,
        "ndcg@10": ndcg_sum / ref_items,
        "refusal_accuracy": refusal_correct / max(1, len(items)),
        "hallucination_rate": hallucinations / max(1, len(items)),
    }

    backbiting_case = _first_case(per_item, "direct_backbiting")
    if backbiting_case is not None:
        if "49:12" not in backbiting_case["top10"]:
            failures.append("FAIL: direct_backbiting did not retrieve 49:12 in top 10.")
    else:
        failures.append("FAIL: direct_backbiting case missing in gold set.")

    rakah_case = _first_case(per_item, "oos_rakah_fajr")
    if rakah_case is not None:
        if rakah_case["grounded"]:
            failures.append("FAIL: oos_rakah_fajr did not refuse in strict mode.")
    else:
        failures.append("FAIL: oos_rakah_fajr case missing in gold set.")

    if hallucinations > 0:
        failures.append("FAIL: hallucinated citation detected.")

    return metrics, failures


def run_evaluation(settings: Settings, gold_path: Path) -> tuple[dict[str, float], list[str]]:
    repo = QuranRepository(settings.db_path)
    repo.ensure_ready(auto_bootstrap_remote=settings.auto_bootstrap_remote, translator=settings.translator)
    lexical = LexicalRetriever(repo=repo, settings=settings)
    dense = DenseRetriever(repo=repo, settings=settings)
    reranker = VerseReranker(settings=settings)
    pipeline = HybridRetrievalPipeline(
        settings=settings,
        lexical_retriever=lexical,
        dense_retriever=dense,
        reranker=reranker,
    )
    pipeline.prepare(force_rebuild=False)
    service = QuranAnswerService(repo=repo, settings=settings, pipeline=pipeline)
    items = load_gold_set(gold_path)
    return evaluate(service=service, pipeline=pipeline, items=items)


def _pool_from_trace(trace) -> list[str]:
    if trace is None:
        return []
    ordered: list[str] = []
    seen: set[str] = set()
    for group in (trace.lexical_top, trace.dense_top, trace.fused_top):
        for entry in group:
            verse_id = str(entry["id"])
            if verse_id in seen:
                continue
            seen.add(verse_id)
            ordered.append(verse_id)
    return ordered


def _first_case(per_item: dict[str, dict[str, Any]], prefix: str) -> dict[str, Any] | None:
    for key, value in per_item.items():
        if key == prefix or key.startswith(prefix + "_"):
            return value
    return None


def _reciprocal_rank(top_ids: list[str], expected: set[str]) -> float:
    for idx, verse_id in enumerate(top_ids, start=1):
        if verse_id in expected:
            return 1.0 / idx
    return 0.0


def _ndcg_at_k(top_ids: list[str], expected: set[str], k: int) -> float:
    dcg = 0.0
    for idx, verse_id in enumerate(top_ids[:k], start=1):
        rel = 1.0 if verse_id in expected else 0.0
        if rel > 0:
            dcg += rel / math.log2(idx + 1)
    ideal_rels = min(len(expected), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(2, ideal_rels + 2))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V1.1 retrieval evaluation harness.")
    parser.add_argument("--gold", default="eval/gold_set.jsonl", help="Path to gold set JSONL.")
    args = parser.parse_args()

    settings = get_settings()
    metrics, failures = run_evaluation(settings=settings, gold_path=Path(args.gold))

    print("Evaluation Report")
    for key, value in metrics.items():
        print(f"- {key}: {value:.4f}" if isinstance(value, float) else f"- {key}: {value}")

    if failures:
        print("Failures:")
        for failure in failures:
            print(f"- {failure}")
        raise SystemExit(1)

    print("All mandatory checks passed.")


if __name__ == "__main__":
    main()
