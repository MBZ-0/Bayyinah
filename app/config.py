from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    db_path: Path
    index_dir: Path
    lexical_top_k: int
    dense_top_k: int
    fused_top_k: int
    rerank_top_k: int
    max_citations: int
    rrf_k: int
    lexical_weight: float
    dense_weight: float
    strict_top_score_threshold: float
    strict_margin_threshold: float
    strict_coverage_threshold: float
    lenient_top_score_threshold: float
    lenient_margin_threshold: float
    lenient_coverage_threshold: float
    embedding_model_name: str
    reranker_model_name: str
    include_arabic_dense: bool
    use_cross_encoder: bool
    auto_build_indexes: bool
    default_mode: str
    developer_mode: bool
    translator: str
    auto_bootstrap_remote: bool
    app_title: str


def get_settings() -> Settings:
    data_dir = Path(os.getenv("QURAN_DATA_DIR", "data")).resolve()
    index_dir = Path(os.getenv("QURAN_INDEX_DIR", str(data_dir / "indexes"))).resolve()
    return Settings(
        data_dir=data_dir,
        db_path=Path(os.getenv("QURAN_DB_PATH", str(data_dir / "quran.db"))).resolve(),
        index_dir=index_dir,
        lexical_top_k=int(os.getenv("LEXICAL_TOP_K", "150")),
        dense_top_k=int(os.getenv("DENSE_TOP_K", "150")),
        fused_top_k=int(os.getenv("FUSED_TOP_K", "80")),
        rerank_top_k=int(os.getenv("RERANK_TOP_K", "10")),
        max_citations=int(os.getenv("MAX_CITATIONS", "5")),
        rrf_k=int(os.getenv("RRF_K", "60")),
        lexical_weight=float(os.getenv("LEXICAL_WEIGHT", "1.0")),
        dense_weight=float(os.getenv("DENSE_WEIGHT", "1.0")),
        strict_top_score_threshold=float(os.getenv("STRICT_TOP_SCORE_THRESHOLD", "0.38")),
        strict_margin_threshold=float(os.getenv("STRICT_MARGIN_THRESHOLD", "0.0")),
        strict_coverage_threshold=float(os.getenv("STRICT_COVERAGE_THRESHOLD", "0.15")),
        lenient_top_score_threshold=float(os.getenv("LENIENT_TOP_SCORE_THRESHOLD", "0.42")),
        lenient_margin_threshold=float(os.getenv("LENIENT_MARGIN_THRESHOLD", "0.0")),
        lenient_coverage_threshold=float(os.getenv("LENIENT_COVERAGE_THRESHOLD", "0.08")),
        embedding_model_name=os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-large"),
        reranker_model_name=os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"),
        include_arabic_dense=_bool_env("INCLUDE_ARABIC_DENSE", False),
        use_cross_encoder=_bool_env("USE_CROSS_ENCODER", True),
        auto_build_indexes=_bool_env("AUTO_BUILD_INDEXES", True),
        default_mode=os.getenv("DEFAULT_GROUNDING_MODE", "strict").strip().lower(),
        developer_mode=_bool_env("DEVELOPER_MODE", False),
        translator=os.getenv("QURAN_TRANSLATOR", "Saheeh International"),
        auto_bootstrap_remote=_bool_env("AUTO_BOOTSTRAP_REMOTE", True),
        app_title=os.getenv("APP_TITLE", "Qur'an-Only Grounded Q&A"),
    )
