from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Protocol

from app.config import Settings
from app.quran_data import QuranRepository
from app.text_utils import AR_TOKEN_RE, EN_TOKEN_RE, normalize_en_token
from app.types import CandidateScore, VerseRecord

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - exercised in constrained envs
    np = None

HAS_NUMPY = np is not None


class Embedder(Protocol):
    name: str

    def encode_passages(self, texts: list[str]) -> Any:
        ...

    def encode_queries(self, texts: list[str]) -> Any:
        ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        if not HAS_NUMPY:
            raise RuntimeError("SentenceTransformer backend requires numpy.")
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self._is_e5 = "e5" in model_name.lower()
        self.model = SentenceTransformer(model_name)

    def encode_passages(self, texts: list[str]):
        prepared = [f"passage: {t}" if self._is_e5 else t for t in texts]
        vecs = self.model.encode(
            prepared,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_queries(self, texts: list[str]):
        prepared = [f"query: {t}" if self._is_e5 else t for t in texts]
        vecs = self.model.encode(
            prepared,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=16,
        )
        return np.asarray(vecs, dtype=np.float32)


class HashingEmbedder:
    """Deterministic offline fallback when transformer models are unavailable."""

    def __init__(self, dim: int = 1024):
        self.name = f"hashing-fallback-{dim}"
        self.dim = dim

    def encode_passages(self, texts: list[str]):
        return self._encode(texts)

    def encode_queries(self, texts: list[str]):
        return self._encode(texts)

    def _encode(self, texts: list[str]):
        if HAS_NUMPY:
            matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        else:
            matrix = [[0.0] * self.dim for _ in texts]

        for row_idx, text in enumerate(texts):
            en_tokens = [normalize_en_token(t) for t in EN_TOKEN_RE.findall(text.lower())]
            ar_tokens = AR_TOKEN_RE.findall(text)
            tokens = [t for t in en_tokens + ar_tokens if t]
            if not tokens:
                continue
            for token in tokens:
                digest = hashlib.sha1(token.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "big") % self.dim
                sign = 1.0 if (digest[4] % 2 == 0) else -1.0
                if HAS_NUMPY:
                    matrix[row_idx, idx] += sign
                else:
                    matrix[row_idx][idx] += sign
            if HAS_NUMPY:
                norm = float(np.linalg.norm(matrix[row_idx]))
                if norm > 0:
                    matrix[row_idx] /= norm
            else:
                matrix[row_idx] = _normalize_list_vector(matrix[row_idx])
        return matrix


class DenseRetriever:
    def __init__(self, repo: QuranRepository, settings: Settings):
        self.repo = repo
        self.settings = settings
        self.index_dir = settings.index_dir / "dense"
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.ids_path = self.index_dir / "verse_ids.json"
        self.meta_path = self.index_dir / "meta.json"
        self.en_npy_path = self.index_dir / "english_embeddings.npy"
        self.ar_npy_path = self.index_dir / "arabic_embeddings.npy"
        self.en_json_path = self.index_dir / "english_embeddings.json"
        self.ar_json_path = self.index_dir / "arabic_embeddings.json"

        self._embedder = self._build_embedder()
        self._verse_ids: list[str] = []
        self._en_matrix = None
        self._ar_matrix = None
        self._ready = False

    @property
    def embedder_name(self) -> str:
        return self._embedder.name

    @property
    def is_transformer_backend(self) -> bool:
        return isinstance(self._embedder, SentenceTransformerEmbedder)

    def ensure_index(self, force_rebuild: bool = False) -> None:
        verses = self.repo.get_all_verses()
        if not verses:
            raise RuntimeError("Cannot build dense index: verse corpus is empty.")
        fingerprint = self._fingerprint(verses)
        if (
            not force_rebuild
            and self._index_matches(fingerprint)
            and self.ids_path.exists()
            and (self.en_npy_path.exists() or self.en_json_path.exists())
        ):
            self._load_cached_index()
            return

        self._build_index(verses, fingerprint=fingerprint)
        self._load_cached_index()

    def retrieve(self, query: str, language: str, limit: int) -> list[CandidateScore]:
        if not self._ready:
            self.ensure_index(force_rebuild=False)

        matrix = self._select_matrix(language)
        if matrix is None:
            return []
        q = self._embedder.encode_queries([query])
        qvec = q[0] if HAS_NUMPY else q[0]
        qvec = _normalize_vector(qvec)
        if _vector_size(qvec) == 0:
            return []

        sims = _similarities(matrix, qvec)
        top_n = min(limit, len(sims))
        if top_n <= 0:
            return []
        indices = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)[:top_n]
        ids = [self._verse_ids[i] for i in indices]
        verse_map = self.repo.get_verses_by_ids(ids)

        hits: list[CandidateScore] = []
        for rank, idx in enumerate(indices, start=1):
            verse_id = self._verse_ids[idx]
            verse = verse_map.get(verse_id)
            if verse is None:
                continue
            hits.append(
                CandidateScore(
                    verse=verse,
                    dense_rank=rank,
                    dense_score=float(round(float(sims[idx]), 6)),
                )
            )
        return hits

    def _build_embedder(self) -> Embedder:
        if not HAS_NUMPY:
            return HashingEmbedder()
        try:
            return SentenceTransformerEmbedder(self.settings.embedding_model_name)
        except Exception:  # noqa: BLE001
            return HashingEmbedder()

    def _index_matches(self, fingerprint: str) -> bool:
        if not self.meta_path.exists():
            return False
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return False
        return (
            meta.get("fingerprint") == fingerprint
            and meta.get("embedder_name") == self._embedder.name
            and bool(meta.get("include_arabic_dense")) == self.settings.include_arabic_dense
        )

    def _load_cached_index(self) -> None:
        self._verse_ids = json.loads(self.ids_path.read_text(encoding="utf-8"))
        if HAS_NUMPY and self.en_npy_path.exists():
            self._en_matrix = np.load(self.en_npy_path)
        else:
            self._en_matrix = json.loads(self.en_json_path.read_text(encoding="utf-8"))

        if self.settings.include_arabic_dense:
            if HAS_NUMPY and self.ar_npy_path.exists():
                self._ar_matrix = np.load(self.ar_npy_path)
            elif self.ar_json_path.exists():
                self._ar_matrix = json.loads(self.ar_json_path.read_text(encoding="utf-8"))
        else:
            self._ar_matrix = None
        self._ready = True

    def _build_index(self, verses: list[VerseRecord], fingerprint: str) -> None:
        english_texts = [verse.english_text for verse in verses]
        english_embeddings = self._embedder.encode_passages(english_texts)
        english_embeddings = _normalize_matrix(english_embeddings)
        _save_matrix(
            matrix=english_embeddings,
            npy_path=self.en_npy_path,
            json_path=self.en_json_path,
        )

        if self.settings.include_arabic_dense:
            arabic_texts = [verse.arabic_text for verse in verses]
            arabic_embeddings = self._embedder.encode_passages(arabic_texts)
            arabic_embeddings = _normalize_matrix(arabic_embeddings)
            _save_matrix(
                matrix=arabic_embeddings,
                npy_path=self.ar_npy_path,
                json_path=self.ar_json_path,
            )
        else:
            self.ar_npy_path.unlink(missing_ok=True)
            self.ar_json_path.unlink(missing_ok=True)

        ids = [verse.id for verse in verses]
        self.ids_path.write_text(json.dumps(ids), encoding="utf-8")
        meta = {
            "fingerprint": fingerprint,
            "embedder_name": self._embedder.name,
            "include_arabic_dense": self.settings.include_arabic_dense,
            "count": len(verses),
            "dimension": _matrix_dim(english_embeddings),
            "numpy_backend": HAS_NUMPY,
        }
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def _select_matrix(self, language: str):
        if language == "ar" and self.settings.include_arabic_dense and self._ar_matrix is not None:
            return self._ar_matrix
        return self._en_matrix

    @staticmethod
    def _fingerprint(verses: list[VerseRecord]) -> str:
        hasher = hashlib.sha256()
        for verse in verses:
            hasher.update(verse.id.encode("utf-8"))
            hasher.update(b"|")
            hasher.update(verse.english_text.encode("utf-8"))
            hasher.update(b"|")
            hasher.update(verse.arabic_text.encode("utf-8"))
            hasher.update(b"\n")
        return hasher.hexdigest()


def _matrix_dim(matrix) -> int:
    if HAS_NUMPY and isinstance(matrix, np.ndarray):
        return int(matrix.shape[1]) if matrix.ndim == 2 else 0
    if matrix and isinstance(matrix, list):
        return len(matrix[0])
    return 0


def _save_matrix(matrix, npy_path: Path, json_path: Path) -> None:
    if HAS_NUMPY and isinstance(matrix, np.ndarray):
        np.save(npy_path, matrix.astype(np.float32))
        json_path.unlink(missing_ok=True)
        return
    npy_path.unlink(missing_ok=True)
    json_path.write_text(json.dumps(matrix), encoding="utf-8")


def _normalize_matrix(matrix):
    if HAS_NUMPY and isinstance(matrix, np.ndarray):
        if matrix.size == 0:
            return matrix
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms
    return [_normalize_list_vector(row) for row in matrix]


def _normalize_vector(vector):
    if HAS_NUMPY and isinstance(vector, np.ndarray):
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            return vector
        return vector / norm
    return _normalize_list_vector(vector)


def _normalize_list_vector(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def _similarities(matrix, qvec) -> list[float]:
    if HAS_NUMPY and isinstance(matrix, np.ndarray):
        return [float(v) for v in (matrix @ qvec).tolist()]
    return [_dot(row, qvec) for row in matrix]


def _dot(a: list[float], b: list[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def _vector_size(vector) -> int:
    if HAS_NUMPY and isinstance(vector, np.ndarray):
        return int(vector.shape[0])
    return len(vector)
