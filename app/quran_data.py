from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from app.ingestion import IngestionError, download_and_merge_records, load_seed_records
from app.types import VerseRecord


class QuranDataError(RuntimeError):
    pass


class QuranRepository:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def ensure_ready(self, auto_bootstrap_remote: bool, translator: str) -> None:
        if self._has_full_corpus():
            return

        seed_path = self.db_path.parent / "quran_seed.json"
        if seed_path.exists():
            records = load_seed_records(seed_path)
            self.rebuild_from_records(records)
            return

        if auto_bootstrap_remote:
            try:
                records = download_and_merge_records(translator=translator)
            except IngestionError as exc:
                raise QuranDataError(str(exc)) from exc
            self.rebuild_from_records(records)
            return

        raise QuranDataError(
            "Qur'an dataset not found. Add data/quran_seed.json or enable AUTO_BOOTSTRAP_REMOTE."
        )

    def count_verses(self) -> int:
        if not self.db_path.exists():
            return 0
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT COUNT(*) FROM verses").fetchone()
            return int(row[0]) if row else 0

    def get_all_verses(self) -> list[VerseRecord]:
        if not self.db_path.exists():
            return []
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, surah, ayah, surah_name_ar, surah_name_en, arabic_text, english_text, translator
                FROM verses
                ORDER BY surah, ayah
                """
            ).fetchall()
        return [self._row_to_verse(row) for row in rows]

    def get_verses_by_ids(self, verse_ids: list[str]) -> dict[str, VerseRecord]:
        if not self.db_path.exists() or not verse_ids:
            return {}
        placeholders = ",".join("?" for _ in verse_ids)
        sql = f"""
            SELECT id, surah, ayah, surah_name_ar, surah_name_en, arabic_text, english_text, translator
            FROM verses
            WHERE id IN ({placeholders})
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(sql, tuple(verse_ids)).fetchall()
        return {row["id"]: self._row_to_verse(row) for row in rows}

    def search_fts(self, terms: list[str], limit: int) -> list[dict[str, Any]]:
        clean_terms = [t for t in terms if t and len(t) >= 2]
        if not clean_terms or not self.db_path.exists():
            return []

        escaped_terms = [self._escape_fts_term(term) for term in clean_terms]
        escaped_terms = [term for term in escaped_terms if len(term) >= 2]
        if not escaped_terms:
            return []

        # Conservative OR expansion to maximize recall for fusion/reranking stages.
        match_expr = " OR ".join(f"{term}*" for term in escaped_terms[:30])
        sql = """
            SELECT
              v.id,
              v.surah,
              v.ayah,
              v.surah_name_ar,
              v.surah_name_en,
              v.arabic_text,
              v.english_text,
              v.translator,
              bm25(verses_fts, 8.0, 3.0, 1.0) AS bm25_score
            FROM verses_fts
            JOIN verses v ON v.id = verses_fts.id
            WHERE verses_fts MATCH ?
            ORDER BY bm25_score
            LIMIT ?
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(sql, (match_expr, limit)).fetchall()
            if rows:
                return [dict(row) for row in rows]

            fallback = conn.execute(
                """
                SELECT
                  id, surah, ayah, surah_name_ar, surah_name_en, arabic_text, english_text, translator,
                  0.0 AS bm25_score
                FROM verses
                WHERE lower(english_text) LIKE ?
                   OR arabic_text LIKE ?
                LIMIT ?
                """,
                (f"%{clean_terms[0].lower()}%", f"%{clean_terms[0]}%", limit),
            ).fetchall()
            return [dict(row) for row in fallback]

    def rebuild_from_records(self, records: list[dict[str, Any]]) -> None:
        if not records:
            raise QuranDataError("No verse records were provided to build the corpus.")
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript(
                """
                DROP TABLE IF EXISTS verses;
                DROP TABLE IF EXISTS verses_fts;

                CREATE TABLE verses (
                  id TEXT PRIMARY KEY,
                  surah INTEGER NOT NULL,
                  ayah INTEGER NOT NULL,
                  surah_name_ar TEXT NOT NULL,
                  surah_name_en TEXT NOT NULL,
                  arabic_text TEXT NOT NULL,
                  english_text TEXT NOT NULL,
                  translator TEXT NOT NULL
                );

                CREATE INDEX idx_verses_surah_ayah ON verses(surah, ayah);

                CREATE VIRTUAL TABLE verses_fts USING fts5(
                  id UNINDEXED,
                  english_text,
                  arabic_text,
                  surah_name_en,
                  tokenize='porter unicode61'
                );
                """
            )
            conn.executemany(
                """
                INSERT INTO verses(id, surah, ayah, surah_name_ar, surah_name_en, arabic_text, english_text, translator)
                VALUES (:id, :surah, :ayah, :surah_name_ar, :surah_name_en, :arabic_text, :english_text, :translator)
                """,
                records,
            )
            conn.executemany(
                """
                INSERT INTO verses_fts(id, english_text, arabic_text, surah_name_en)
                VALUES (:id, :english_text, :arabic_text, :surah_name_en)
                """,
                records,
            )
            conn.commit()

    def _has_full_corpus(self) -> bool:
        if not self.db_path.exists():
            return False
        try:
            with sqlite3.connect(self.db_path) as conn:
                columns = {
                    str(row[1])
                    for row in conn.execute("PRAGMA table_info(verses)").fetchall()
                }
                required = {
                    "id",
                    "surah",
                    "ayah",
                    "surah_name_ar",
                    "surah_name_en",
                    "arabic_text",
                    "english_text",
                    "translator",
                }
                if not required.issubset(columns):
                    return False
                row = conn.execute("SELECT COUNT(*) FROM verses").fetchone()
                return bool(row and int(row[0]) >= 6200)
        except sqlite3.Error:
            return False

    @staticmethod
    def _row_to_verse(row: sqlite3.Row) -> VerseRecord:
        return VerseRecord(
            id=row["id"],
            surah=int(row["surah"]),
            ayah=int(row["ayah"]),
            surah_name_ar=row["surah_name_ar"],
            surah_name_en=row["surah_name_en"],
            arabic_text=row["arabic_text"],
            english_text=row["english_text"],
            translator=row["translator"],
        )

    @staticmethod
    def _escape_fts_term(term: str) -> str:
        cleaned = re.sub(r"[^\w\u0600-\u06FF]", "", term, flags=re.UNICODE)
        return cleaned.lower()
