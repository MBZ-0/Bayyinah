from __future__ import annotations

import re

from app.synonyms import CONCEPT_EXPANSIONS, MULTIWORD_EXPANSIONS

EN_TOKEN_RE = re.compile(r"[a-z0-9']+")
AR_TOKEN_RE = re.compile(r"[\u0600-\u06FF]+")
AR_CHAR_RE = re.compile(r"[\u0600-\u06FF]")

STOPWORDS = {
    "a",
    "about",
    "an",
    "according",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "me",
    "many",
    "my",
    "of",
    "on",
    "or",
    "our",
    "say",
    "should",
    "tell",
    "that",
    "the",
    "their",
    "them",
    "there",
    "they",
    "this",
    "to",
    "us",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "quran",
    "quranic",
    "islam",
    "islamic",
    "verse",
    "verses",
    "you",
    "your",
}


def detect_query_language(text: str) -> str:
    if not text:
        return "en"
    ar_chars = len(AR_CHAR_RE.findall(text))
    total_chars = max(len(text.strip()), 1)
    return "ar" if (ar_chars / total_chars) >= 0.15 else "en"


def tokenize_query(text: str, language: str) -> list[str]:
    if language == "ar":
        raw = AR_TOKEN_RE.findall(text)
        return _dedupe_preserve(raw)

    raw = [normalize_en_token(t) for t in EN_TOKEN_RE.findall(text.lower())]
    filtered = [t for t in raw if len(t) > 1 and t not in STOPWORDS]
    return _dedupe_preserve(filtered)


def expand_query_terms(text: str, terms: list[str], language: str) -> list[str]:
    if language == "ar":
        return terms

    lower_text = text.lower()
    expanded = list(terms)
    for key, values in CONCEPT_EXPANSIONS.items():
        if key in terms:
            expanded.extend(values)
    for phrase, values in MULTIWORD_EXPANSIONS.items():
        if phrase in lower_text:
            expanded.extend(values)
    for term in terms:
        if term in CONCEPT_EXPANSIONS:
            expanded.extend(CONCEPT_EXPANSIONS[term])
    normalized = [normalize_en_token(t) for t in expanded if t]
    return _dedupe_preserve([t for t in normalized if len(t) > 1])


def coverage_ratio(query_terms: list[str], verse_text: str, language: str) -> tuple[float, list[str]]:
    if not query_terms:
        return 0.0, []
    if language == "ar":
        verse_tokens = set(AR_TOKEN_RE.findall(verse_text))
    else:
        verse_tokens = {normalize_en_token(t) for t in EN_TOKEN_RE.findall(verse_text.lower())}
    overlaps = sorted(set(query_terms).intersection(verse_tokens))
    ratio = len(overlaps) / max(len(set(query_terms)), 1)
    return ratio, overlaps


def build_excerpt(text: str, query_terms: list[str], language: str) -> str:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?;:])\s+", text) if s.strip()]
    if not sentences:
        return text[:260].strip()
    terms = set(query_terms)
    best = sentences[0]
    best_score = -1
    for sentence in sentences:
        score, _ = coverage_ratio(query_terms=list(terms), verse_text=sentence, language=language)
        if score > best_score:
            best_score = score
            best = sentence
    if len(best) > 320:
        return best[:317].rstrip() + "..."
    return best


def normalize_en_token(token: str) -> str:
    return token.replace("'", "").strip().lower()


def _dedupe_preserve(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out
