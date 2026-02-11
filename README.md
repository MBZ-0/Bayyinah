# Qur'an-Only Grounded Q&A (V1.1)

V1.1 upgrades retrieval from lexical-only to a hybrid pipeline for higher accuracy while preserving strict safety constraints:

- Qur'an-only grounding (local dataset only)
- Explicit `surah:ayah` citations for supported claims
- Evidence display with Arabic + English excerpts
- Refusal when evidence is weak, ambiguous, or out-of-scope
- Strict citation verification (no hallucinated references)

## Core Behavioral Guarantees

- The app answers only from retrieved verses in the local Qur'an corpus.
- Every cited verse must exist in the retrieved set for that request.
- If grounding confidence fails, the app returns: `I can't answer from the Qur'an dataset`.
- The app is not a fatwa engine; responses are informational and textual.

## V1.1 Retrieval Architecture

### Stage A: Lexical Candidate Generation

- SQLite FTS5 BM25 over `english_text`, `arabic_text`, `surah_name_en`
- Curated synonym expansion for religious terms:
  - backbiting/gossip/slander
  - usury/interest/riba
  - zina/fornication/adultery
  - forgiveness/repentance/hypocrisy
  - and related terms

### Stage B: Dense Semantic Retrieval

- Dense embeddings cached on disk
- Primary model configured as: `intfloat/multilingual-e5-large`
- Primary embedding field: Saheeh International `english_text`
- Optional Arabic dense indexing (`INCLUDE_ARABIC_DENSE=true`)
- Local vector index: exact cosine over cached embedding matrix

### Stage C: Fusion

- Reciprocal Rank Fusion (RRF) across lexical + dense candidate sets
- Keeps high recall when relevant ayat appear in only one retriever

### Stage D: Reranking

- Preferred reranker: `BAAI/bge-reranker-v2-m3` (multilingual cross-encoder)
- Fallback heuristic reranker if model unavailable locally
- Reranks fused candidates down to final top list

If transformer dependencies are unavailable at runtime, V1.1 falls back to deterministic hashing embeddings + heuristic reranking so the app stays operational offline. Accuracy is lower in fallback mode.

### Stage E: Grounding Gate / Refusal

- Confidence thresholds:
  - top score
  - top-1 vs top-2 margin
  - topical coverage
- Modes:
  - `strict`: high confidence required
  - `lenient`: related guidance allowed, clearly labeled

## Module Layout

- `app/ingestion.py` - corpus ingestion/normalization
- `app/quran_data.py` - local storage and lexical search
- `app/lexical_retrieval.py` - stage A
- `app/dense_retrieval.py` - stage B
- `app/fusion.py` - stage C
- `app/reranker.py` - stage D
- `app/retrieval_pipeline.py` - stage orchestration + refusal gate + debug trace
- `app/verification.py` - strict citation verification
- `app/answering.py` - grounded response generation
- `app/evaluation.py` - evaluation harness and metrics

## Dataset Schema (Auditable)

Each ayah is stored as one row:

- `id` (`surah:ayah`, e.g., `2:275`)
- `surah`
- `ayah`
- `arabic_text`
- `english_text` (Saheeh International)
- `translator`

## Quick Start

1. Install deps:

```bash
pip install -r requirements.txt
```

2. Build corpus DB (if not already present):

```bash
python scripts/bootstrap_data.py
```

3. Build dense index cache:

```bash
python scripts/build_index.py
```

4. Run API + UI:

```bash
uvicorn app.main:app --reload
```

5. Open:
- `http://127.0.0.1:8000/`

## API Contract (Preserved + Extended)

### `POST /api/ask`

Request:

```json
{
  "question": "What does the Qur'an say about backbiting?",
  "mode": "strict",
  "debug": false
}
```

Response still includes:

- `grounded`
- `answer`
- `refusal_reason`
- `citations` (Arabic + English evidence)
- `disclaimer`

V1.1 adds:

- `mode`
- `limitations`
- `debug` (when enabled)

## Debuggability

In developer debug mode (`debug=true` or `DEVELOPER_MODE=true`) response includes:

- Lexical top candidates + BM25 scores
- Dense top candidates + cosine scores
- Fused top list + RRF scores
- Reranked final list + reranker scores
- Refusal gate checks and threshold outcomes

## Evaluation Harness

Gold set: `eval/gold_set.jsonl` (~100 questions).

Metrics:

- `Recall@50`
- `MRR@10`
- `nDCG@10`
- Refusal accuracy
- Hallucination rate

Run:

```bash
python scripts/run_evaluation.py
```

Mandatory failures (non-zero exit):

- `direct_backbiting` does not include `49:12` in top-10
- `oos_rakah_fajr` is not refused in strict mode
- any hallucinated citation is detected

## Tests

```bash
pytest -q
```

## Calibrating Refusal Thresholds

Threshold env vars:

- `STRICT_TOP_SCORE_THRESHOLD`
- `STRICT_MARGIN_THRESHOLD`
- `STRICT_COVERAGE_THRESHOLD`
- `LENIENT_TOP_SCORE_THRESHOLD`
- `LENIENT_MARGIN_THRESHOLD`
- `LENIENT_COVERAGE_THRESHOLD`

Tune these against `eval/gold_set.jsonl` to balance precision vs refusal rate.

## Known Limitations

- Translation-heavy retrieval can miss nuanced tafsir-level distinctions.
- Arabic query quality is strongest when multilingual dense models are available locally.
- Lenient mode is intentionally cautious but still lower confidence than strict mode.
- This system is Qur'an-only and does not incorporate hadith/legal schools.
