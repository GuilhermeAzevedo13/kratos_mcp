"""Small, deterministic BM25 ranking for search results."""

from __future__ import annotations

from collections import Counter
import math
import re


def tokenize_terms(text: str) -> list[str]:
    """Return lowercase alphanumeric terms of at least two characters."""
    return [term for term in re.findall(r"[^\W_]+", text.lower()) if len(term) >= 2]


def bm25_rank(
    query: str,
    docs: list[dict],
    text_key: str = "text",
    boost_key: str | None = "boost_text",
) -> list[dict]:
    """Sort documents by Okapi BM25 with a twofold boost field."""
    if not docs:
        return []
    terms = set(tokenize_terms(query))
    if not terms:
        return list(docs)

    frequencies = []
    lengths = []
    for doc in docs:
        body = Counter(tokenize_terms(str(doc.get(text_key, ""))))
        boost = Counter(tokenize_terms(str(doc.get(boost_key, "")))) if boost_key else Counter()
        frequencies.append(body + Counter({term: count * 2 for term, count in boost.items()}))
        lengths.append(sum(body.values()) + 2 * sum(boost.values()))

    count = len(docs)
    avg_length = sum(lengths) / count or 1
    document_frequency = {term: sum(term in freq for freq in frequencies) for term in terms}

    def score(index: int) -> float:
        length_factor = 1.5 * (0.25 + 0.75 * lengths[index] / avg_length)
        return sum(
            math.log(1 + (count - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5))
            * (freq * 2.5 / (freq + length_factor))
            for term in terms
            if (freq := frequencies[index][term])
        )

    return [docs[index] for index in sorted(range(count), key=lambda index: -score(index))]
