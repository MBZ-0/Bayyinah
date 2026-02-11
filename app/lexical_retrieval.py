from __future__ import annotations

from app.config import Settings
from app.quran_data import QuranRepository
from app.types import CandidateScore, VerseRecord


class LexicalRetriever:
    def __init__(self, repo: QuranRepository, settings: Settings):
        self.repo = repo
        self.settings = settings

    def retrieve(self, expanded_terms: list[str]) -> list[CandidateScore]:
        rows = self.repo.search_fts(expanded_terms, self.settings.lexical_top_k)
        hits: list[CandidateScore] = []
        for idx, row in enumerate(rows, start=1):
            verse = VerseRecord(
                id=row["id"],
                surah=int(row["surah"]),
                ayah=int(row["ayah"]),
                surah_name_ar=row["surah_name_ar"],
                surah_name_en=row["surah_name_en"],
                arabic_text=row["arabic_text"],
                english_text=row["english_text"],
                translator=row["translator"],
            )
            # Lower BM25 values are better, so invert sign for intuitive score ordering.
            bm25_score = float(row.get("bm25_score", 0.0))
            normalized = 1.0 / (1.0 + abs(bm25_score))
            hits.append(
                CandidateScore(
                    verse=verse,
                    bm25_rank=idx,
                    bm25_score=round(normalized, 6),
                )
            )
        return hits
