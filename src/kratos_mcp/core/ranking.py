"""Small, deterministic BM25 ranking for search results."""

from __future__ import annotations

from collections import Counter
import json
import math
import re

from kratos_mcp.config import STATE_DIR
from kratos_mcp.core.local_models import get_local_registry, load_fusion_weights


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

    scores = _bm25_scores(query, docs, text_key, boost_key)
    return [docs[index] for index in sorted(range(len(docs)), key=lambda index: -scores[index])]


def _bm25_scores(query: str, docs: list[dict], text_key: str, boost_key: str | None) -> list[float]:
    if not docs:
        return []
    terms = set(tokenize_terms(query))
    if not terms:
        return [0.0] * len(docs)
    weights = load_fusion_weights()
    k1 = weights.get("bm25_k1", 1.5)
    b = weights.get("bm25_b", 0.75)
    title_boost = weights.get("title_boost", 2.0)
    frequencies = []
    lengths = []
    for doc in docs:
        body = Counter(tokenize_terms(str(doc.get(text_key, ""))))
        boost = Counter(tokenize_terms(str(doc.get(boost_key, "")))) if boost_key else Counter()
        frequencies.append(body + Counter({term: count * title_boost for term, count in boost.items()}))
        lengths.append(sum(body.values()) + title_boost * sum(boost.values()))

    count = len(docs)
    avg_length = sum(lengths) / count or 1
    document_frequency = {term: sum(term in freq for freq in frequencies) for term in terms}

    def score(index: int) -> float:
        length_factor = k1 * (1 - b + b * lengths[index] / avg_length)
        return sum(
            math.log(1 + (count - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5))
            * (freq * (k1 + 1) / (freq + length_factor))
            for term in terms
            if (freq := frequencies[index][term])
        )

    return [score(index) for index in range(count)]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    norm = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


def hybrid_rank(query: str, docs: list[dict], text_key: str = "text", boost_key: str | None = "boost_text", cache_ns: str | None = None) -> list[dict]:
    if not docs:
        return []
    reg = get_local_registry()
    if not reg.is_available("retriever"):
        return bm25_rank(query, docs, text_key=text_key, boost_key=boost_key)

    scores = _bm25_scores(query, docs, text_key, boost_key)
    lo, hi = min(scores), max(scores)
    normalized = [(score - lo) / (hi - lo) if hi > lo else 0.0 for score in scores]
    cache_path = STATE_DIR / "embeddings_cache.json"
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_ns else {}
        if not isinstance(cache, dict):
            cache = {}
    except (OSError, ValueError):
        cache = {}
    namespace = cache.get(cache_ns, {}) if cache_ns else {}
    if not isinstance(namespace, dict):
        namespace = {}
    vectors: list[list[float] | None] = [None] * len(docs)
    missing = []
    for i, doc in enumerate(docs):
        key = doc.get("cache_key") if cache_ns else None
        cached = namespace.get(key) if isinstance(key, str) else None
        if isinstance(cached, list) and all(isinstance(v, (int, float)) for v in cached):
            vectors[i] = cached
        else:
            missing.append(i)
    encoded = reg.encode_texts("retriever", [query] + [str(docs[i].get(text_key, "")) for i in missing])
    if not encoded or len(encoded) != len(missing) + 1:
        return bm25_rank(query, docs, text_key=text_key, boost_key=boost_key)
    for i, vector in zip(missing, encoded[1:]):
        vectors[i] = vector
        key = docs[i].get("cache_key") if cache_ns else None
        if isinstance(key, str):
            namespace[key] = vector
    if cache_ns and missing:
        while len(namespace) > 2000:
            namespace.pop(next(iter(namespace)))
        cache[cache_ns] = namespace
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache), encoding="utf-8")
        except OSError:
            pass
    weights = load_fusion_weights()
    ranked = []
    for i, doc in enumerate(docs):
        cosine = cosine_similarity(encoded[0], vectors[i] or [])
        final = weights["w_bm25"] * normalized[i] + weights["w_dense"] * max(0.0, cosine)
        ranked.append((final, {**doc, "semantic_score": cosine}))
    ranked.sort(key=lambda item: -item[0])
    return [doc for _, doc in ranked]
