from __future__ import annotations


# Curated religious-term expansions to improve lexical recall.
CONCEPT_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "backbiting": ("backbite", "gossip", "slander", "defame", "suspicion"),
    "gossip": ("backbiting", "backbite", "slander", "defame"),
    "slander": ("false accusation", "accuse", "chastity", "backbiting"),
    "usury": ("riba", "interest", "trade", "loan", "multiply"),
    "interest": ("usury", "riba", "loan", "debt"),
    "riba": ("usury", "interest", "trade", "loan"),
    "zina": ("fornication", "adultery", "immorality", "chastity"),
    "fornication": ("zina", "adultery", "immorality"),
    "adultery": ("zina", "fornication", "immorality"),
    "forgiveness": ("forgive", "mercy", "pardon", "repentance"),
    "repentance": ("repent", "forgiveness", "turning", "mercy"),
    "hypocrisy": ("hypocrite", "double-faced", "deceive"),
    "charity": ("zakat", "spend", "alms", "poor"),
    "inheritance": ("heirs", "shares", "estate"),
    "fasting": ("fast", "ramadan", "siyam"),
    "prayer": ("salah", "salat", "prostration", "bow"),
    "justice": ("fairness", "equity", "witnesses"),
    "patience": ("sabr", "steadfast", "persevere"),
    "alcohol": ("intoxicants", "wine", "gambling"),
    "gambling": ("intoxicants", "wine", "sin"),
}


MULTIWORD_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "false accusation": ("slander", "accuse"),
    "unlawful sexual intercourse": ("zina", "fornication", "adultery"),
    "day of judgment": ("resurrection", "hereafter", "account"),
    "rights of parents": ("parents", "kindness", "mother", "father"),
    "people of the book": ("jews", "christians", "scripture"),
}
