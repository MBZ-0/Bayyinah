from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.answering import QuranAnswerService
from app.config import get_settings
from app.dense_retrieval import DenseRetriever
from app.lexical_retrieval import LexicalRetriever
from app.models import AskRequest, AskResponse, HealthResponse
from app.quran_data import QuranDataError, QuranRepository
from app.reranker import VerseReranker
from app.retrieval_pipeline import HybridRetrievalPipeline

settings = get_settings()
repo = QuranRepository(settings.db_path)
lexical_retriever = LexicalRetriever(repo=repo, settings=settings)
dense_retriever = DenseRetriever(repo=repo, settings=settings)
reranker = VerseReranker(settings=settings)
pipeline = HybridRetrievalPipeline(
    settings=settings,
    lexical_retriever=lexical_retriever,
    dense_retriever=dense_retriever,
    reranker=reranker,
)
answer_service = QuranAnswerService(repo=repo, settings=settings, pipeline=pipeline)
bootstrap_error: str | None = None

app = FastAPI(title=settings.app_title, version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.on_event("startup")
def startup_event() -> None:
    global bootstrap_error
    try:
        repo.ensure_ready(
            auto_bootstrap_remote=settings.auto_bootstrap_remote,
            translator=settings.translator,
        )
        if settings.auto_build_indexes:
            pipeline.prepare(force_rebuild=False)
        bootstrap_error = None
    except (QuranDataError, RuntimeError) as exc:
        bootstrap_error = str(exc)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if bootstrap_error is None else "degraded",
        verses_loaded=repo.count_verses(),
        bootstrap_error=bootstrap_error,
        embedding_backend=dense_retriever.embedder_name,
        reranker_backend=reranker.backend_name,
    )


@app.post("/api/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    if bootstrap_error is not None:
        raise HTTPException(status_code=503, detail=bootstrap_error)
    return answer_service.ask(payload.question, mode=payload.mode, debug=payload.debug)
