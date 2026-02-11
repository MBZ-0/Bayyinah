from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ARABIC_QURAN_URL = "https://api.alquran.cloud/v1/quran/quran-uthmani"
ENGLISH_QURAN_URL = "https://api.alquran.cloud/v1/quran/en.sahih"


class IngestionError(RuntimeError):
    pass


def load_seed_records(seed_path: Path) -> list[dict[str, Any]]:
    try:
        records = json.loads(seed_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise IngestionError(f"Failed to read seed dataset at {seed_path}: {exc}") from exc
    return normalize_records(records, translator_fallback="Saheeh International")


def download_and_merge_records(translator: str) -> list[dict[str, Any]]:
    arabic_payload = _fetch_quran_payload(ARABIC_QURAN_URL)
    english_payload = _fetch_quran_payload(ENGLISH_QURAN_URL)
    arabic_surahs = arabic_payload["surahs"]
    english_surahs = english_payload["surahs"]
    if len(arabic_surahs) != 114 or len(english_surahs) != 114:
        raise IngestionError("Unexpected corpus size while downloading Qur'an data.")

    records: list[dict[str, Any]] = []
    for ar_surah, en_surah in zip(arabic_surahs, english_surahs):
        if ar_surah["number"] != en_surah["number"]:
            raise IngestionError("Surah number mismatch between Arabic and English corpora.")

        ar_ayahs = ar_surah["ayahs"]
        en_ayahs = en_surah["ayahs"]
        if len(ar_ayahs) != len(en_ayahs):
            raise IngestionError(
                f"Ayah length mismatch in surah {ar_surah['number']} during corpus merge."
            )

        for ar_ayah, en_ayah in zip(ar_ayahs, en_ayahs):
            if ar_ayah["numberInSurah"] != en_ayah["numberInSurah"]:
                raise IngestionError(
                    f"Ayah index mismatch in surah {ar_surah['number']} during corpus merge."
                )
            surah = int(ar_surah["number"])
            ayah = int(ar_ayah["numberInSurah"])
            records.append(
                {
                    "id": f"{surah}:{ayah}",
                    "surah": surah,
                    "ayah": ayah,
                    "surah_name_ar": _normalize_text(ar_surah["name"]),
                    "surah_name_en": _normalize_text(ar_surah["englishName"]),
                    "arabic_text": _normalize_text(ar_ayah["text"]),
                    "english_text": _normalize_text(en_ayah["text"]),
                    "translator": translator,
                }
            )

    if len(records) < 6200:
        raise IngestionError("Downloaded corpus looks incomplete.")
    return records


def normalize_records(records: list[dict[str, Any]], translator_fallback: str) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for record in records:
        surah = int(record.get("surah", 0))
        ayah = int(record.get("ayah", 0))
        rec_id = str(record.get("id") or record.get("reference") or f"{surah}:{ayah}")
        normalized.append(
            {
                "id": rec_id,
                "surah": surah,
                "ayah": ayah,
                "surah_name_ar": _normalize_text(record.get("surah_name_ar", "")),
                "surah_name_en": _normalize_text(record.get("surah_name_en", "")),
                "arabic_text": _normalize_text(record.get("arabic_text") or record.get("arabic") or ""),
                "english_text": _normalize_text(record.get("english_text") or record.get("english") or ""),
                "translator": _normalize_text(record.get("translator") or translator_fallback),
            }
        )
    return normalized


def _fetch_quran_payload(url: str) -> dict[str, Any]:
    try:
        import requests

        response = requests.get(url, timeout=60)
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:  # noqa: BLE001
        raise IngestionError(f"Failed to download Qur'an corpus from {url}: {exc}") from exc

    if payload.get("status") != "OK" or "data" not in payload:
        raise IngestionError(f"Unexpected payload format from {url}.")
    return payload["data"]


def _normalize_text(text: str) -> str:
    return " ".join(str(text).split())
