from __future__ import annotations

import re

from app.models import Citation

REF_RE = re.compile(r"\b(\d{1,3}:\d{1,3})\b")


def verify_citations(
    answer_text: str,
    citations: list[Citation],
    retrieved_ids: set[str],
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    citation_refs = [citation.reference for citation in citations]
    for ref in citation_refs:
        if not REF_RE.fullmatch(ref):
            errors.append(f"Invalid citation format: {ref}")
            continue
        if ref not in retrieved_ids:
            errors.append(f"Citation {ref} was not in this request's retrieved set.")

    # Verify inline references in answer text as well.
    for ref in sorted(set(REF_RE.findall(answer_text))):
        if ref not in retrieved_ids:
            errors.append(f"Inline reference {ref} was not retrieved.")

    return (len(errors) == 0), errors
