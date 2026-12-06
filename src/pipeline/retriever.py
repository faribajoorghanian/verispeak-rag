"""Persian hybrid retrieval (dense + BM25 with Reciprocal Rank Fusion).

Three modes are supported so the evaluation harness can run an ablation:

* ``dense``             - the original Chroma similarity search.
* ``normalized_dense``  - Chroma search using a Persian-normalized query.
* ``hybrid``            - dense + pure-Python BM25 merged with RRF (default).

``rank_bm25`` is used when installed; otherwise a compact, dependency-free
BM25Okapi implementation is used so the project keeps its existing dependency
set intact.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from functools import lru_cache
from typing import Iterable, Literal, Optional

from langchain_core.documents import Document

from src.rag.query import get_doc_chunk_id, get_vector_db
from src.utils.persian_norm import normalize_persian, tokenize

logger = logging.getLogger(__name__)

RagMode = Literal["dense", "normalized_dense", "hybrid"]
VALID_MODES: tuple[str, ...] = ("dense", "normalized_dense", "hybrid")
DEFAULT_RRF_K = 60

try:  # pragma: no cover - exercised only when the optional package is present
    from rank_bm25 import BM25Okapi as _RankBM25
except Exception:  # ImportError or a broken optional install
    _RankBM25 = None


class _PurePythonBM25:
    """Small BM25Okapi implementation used when ``rank_bm25`` is absent."""

    def __init__(
        self,
        corpus_tokens: list[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.corpus_tokens = corpus_tokens
        self.k1 = k1
        self.b = b
        self.doc_count = len(corpus_tokens)
        self.doc_lengths = [len(tokens) for tokens in corpus_tokens]
        self.avg_length = (
            sum(self.doc_lengths) / self.doc_count if self.doc_count else 0.0
        )
        self.term_frequencies = [Counter(tokens) for tokens in corpus_tokens]
        document_frequencies: Counter[str] = Counter()
        for tokens in corpus_tokens:
            document_frequencies.update(set(tokens))
        self.idf = {
            term: math.log(
                1.0 + (self.doc_count - freq + 0.5) / (freq + 0.5)
            )
            for term, freq in document_frequencies.items()
        }

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * self.doc_count
        if not self.doc_count or not self.avg_length:
            return scores
        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, frequencies in enumerate(self.term_frequencies):
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                length_norm = self.k1 * (
                    1.0 - self.b + self.b * self.doc_lengths[index] / self.avg_length
                )
                scores[index] += idf * (
                    frequency * (self.k1 + 1.0) / (frequency + length_norm)
                )
        return scores


class _BM25Index:
    """Uniform wrapper around rank_bm25 or the pure-Python fallback."""

    def __init__(self, corpus_tokens: list[list[str]]) -> None:
        self.corpus_tokens = corpus_tokens
        if _RankBM25 is not None:
            self.backend = "rank_bm25"
            self._index = _RankBM25(corpus_tokens)
        else:
            self.backend = "pure_python"
            self._index = _PurePythonBM25(corpus_tokens)

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        if not query_tokens or not self.corpus_tokens:
            return [0.0] * len(self.corpus_tokens)
        return [float(score) for score in self._index.get_scores(query_tokens)]


def _normalize_mode(mode: str | None) -> RagMode:
    value = (mode or "hybrid").strip().lower()
    if value not in VALID_MODES:
        logger.warning("Unknown rag_mode=%r; falling back to 'hybrid'", mode)
        return "hybrid"
    return value  # type: ignore[return-value]


@lru_cache(maxsize=1)
def get_corpus_documents() -> tuple[Document, ...]:
    """Load all chunks from Chroma once per process for lexical indexing."""
    try:
        data = get_vector_db().get(include=["documents", "metadatas"])
    except TypeError:
        # Older langchain-community versions do not accept ``include``.
        data = get_vector_db().get()
    except Exception as exc:  # pragma: no cover - depends on local DB state
        logger.error("Unable to load Chroma corpus for BM25: %s", exc)
        return tuple()

    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []
    ids = data.get("ids") or []

    corpus: list[Document] = []
    for index, content in enumerate(documents):
        if not content:
            continue
        metadata = dict(metadatas[index] or {}) if index < len(metadatas) else {}
        if not metadata.get("id") and index < len(ids):
            metadata["id"] = ids[index]
        corpus.append(Document(page_content=str(content), metadata=metadata))
    return tuple(corpus)


@lru_cache(maxsize=1)
def _get_bm25_index() -> _BM25Index:
    corpus_tokens = [
        tokenize(document.page_content) for document in get_corpus_documents()
    ]
    return _BM25Index(corpus_tokens)


def bm25_backend() -> str:
    """Return the active BM25 implementation (used in evaluation reports)."""
    return _get_bm25_index().backend


def _copy_document(document: Document, **extra: object) -> Document:
    metadata = dict(getattr(document, "metadata", None) or {})
    metadata.update(extra)
    return Document(page_content=document.page_content, metadata=metadata)


def _dense_search(query: str, k: int) -> list[Document]:
    try:
        return list(get_vector_db().similarity_search(query, k=k))
    except Exception as exc:  # pragma: no cover - depends on local DB state
        logger.error("Dense retrieval failed: %s", exc)
        return []


def _lexical_search(query: str, k: int) -> list[Document]:
    corpus = get_corpus_documents()
    if not corpus:
        return []
    query_tokens = tokenize(query)
    if not query_tokens:
        return []
    scores = _get_bm25_index().get_scores(query_tokens)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    results: list[Document] = []
    for index in ranked[:k]:
        if scores[index] <= 0:
            continue
        results.append(
            _copy_document(
                corpus[index],
                lexical_score=round(scores[index], 6),
                retrieval_mode="lexical",
            )
        )
    return results


def _reciprocal_rank_fusion(
    rankings: Iterable[list[Document]], rrf_k: int = DEFAULT_RRF_K
) -> list[Document]:
    """Merge ranked lists with RRF, preserving the first-seen Document."""
    scores: dict[str, float] = {}
    documents: dict[str, Document] = {}
    for ranking in rankings:
        for rank, document in enumerate(ranking, start=1):
            key = get_doc_chunk_id(document)
            documents.setdefault(key, document)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    fused: list[Document] = []
    for key, score in ordered:
        fused.append(
            _copy_document(
                documents[key],
                rrf_score=round(score, 6),
                retrieval_mode="hybrid",
            )
        )
    return fused


def _apply_boost(documents: list[Document], boost_ids: Iterable[str] | None) -> list[Document]:
    boost_set = {str(item) for item in (boost_ids or []) if item}
    if not boost_set or not documents:
        return documents
    indexed = list(enumerate(documents))
    indexed.sort(
        key=lambda pair: (0 if get_doc_chunk_id(pair[1]) in boost_set else 1, pair[0])
    )
    return [document for _, document in indexed]


def retrieve_documents(
    question: str,
    k: int = 4,
    boost_ids: Optional[Iterable[str]] = None,
    mode: str | RagMode = "hybrid",
    pool_size: int | None = None,
) -> list[Document]:
    """Retrieve the top ``k`` chunks using the requested retrieval mode."""
    if not question or not str(question).strip():
        return []

    selected_mode = _normalize_mode(mode)
    k = max(1, int(k))
    pool = max(pool_size or (k * 3), k, 10)

    if selected_mode == "dense":
        documents = _dense_search(question, pool)
    elif selected_mode == "normalized_dense":
        documents = _dense_search(normalize_persian(question), pool)
    else:
        dense = _dense_search(question, pool)
        lexical = _lexical_search(question, pool)
        documents = _reciprocal_rank_fusion([dense, lexical])

    documents = _apply_boost(documents, boost_ids)
    return documents[:k]


def retrieve_chunks_for_eval(
    question: str,
    k: int = 5,
    mode: str | RagMode = "hybrid",
) -> list[Document]:
    """Thin wrapper used by the evaluation harness."""
    return retrieve_documents(question, k=k, mode=mode)


# ---------------------------------------------------------------------------
# Persian-aware lexical helpers useful outside the retriever
# ---------------------------------------------------------------------------
_PERSIAN_WORD_RE = re.compile(r"[\w\u0600-\u06ff]+", re.UNICODE)


def lexical_tokens(text: str) -> list[str]:
    """Public tokenizer alias (normalization + stopword removal)."""
    return tokenize(text)
