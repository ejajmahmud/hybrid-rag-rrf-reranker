"""BM25 lexical scoring, dense cosine similarity, and weighted RRF fusion."""
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


TOKEN_RE = re.compile(r"[a-z0-9_]+")
DEFAULT_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "with",
}


class HybridSearchError(ValueError):
    """Raised when documents, embeddings, or RRF parameters are invalid."""


@dataclass(frozen=True)
class RRFConfig:
    """Hyperparameters for BM25 and weighted Reciprocal Rank Fusion."""

    k1: float = 1.5
    b: float = 0.75
    rrf_k: int = 60
    bm25_weight: float = 1.0
    dense_weight: float = 1.0
    use_stopwords: bool = True

    def __post_init__(self) -> None:
        if self.k1 < 0:
            raise HybridSearchError("k1 must be non-negative.")
        if not (0.0 <= self.b <= 1.0):
            raise HybridSearchError("b must be in [0.0, 1.0].")
        if self.rrf_k <= 0:
            raise HybridSearchError("rrf_k must be positive.")
        if self.bm25_weight < 0 or self.dense_weight < 0:
            raise HybridSearchError("Retriever weights must be non-negative.")
        if self.bm25_weight == 0 and self.dense_weight == 0:
            raise HybridSearchError("At least one retriever weight must be positive.")


@dataclass(frozen=True)
class HybridDoc:
    """Indexed document with text and optional dense embedding."""

    doc_id: str
    text: str
    embedding: Optional[Sequence[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RankedResult:
    """Fused search result with per-modality ranks and per-term BM25 breakdown."""

    doc_id: str
    rrf_score: float
    bm25_score: float
    bm25_rank: Optional[int]
    dense_score: Optional[float]
    dense_rank: Optional[int]
    term_scores: Dict[str, float]
    text: str
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "rrf_score": round(self.rrf_score, 8),
            "bm25_score": round(self.bm25_score, 6),
            "bm25_rank": self.bm25_rank,
            "dense_score": round(self.dense_score, 6) if self.dense_score is not None else None,
            "dense_rank": self.dense_rank,
            "term_scores": {k: round(v, 6) for k, v in self.term_scores.items()},
            "text": self.text,
            "metadata": self.metadata,
        }


def tokenize(text: str, use_stopwords: bool = True) -> List[str]:
    """Tokenize text into lowercase alphanumeric/underscore terms."""
    tokens = TOKEN_RE.findall(text.lower())
    if use_stopwords:
        return [t for t in tokens if t not in DEFAULT_STOPWORDS]
    return tokens


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise HybridSearchError(f"Embedding dimension mismatch: {len(a)} != {len(b)}.")
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        xf = float(x)
        yf = float(y)
        dot += xf * yf
        norm_a += xf * xf
        norm_b += yf * yf
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


class HybridReranker:
    """In-memory hybrid BM25 + dense cosine + weighted RRF search engine."""

    def __init__(self, documents: Sequence[HybridDoc], config: Optional[RRFConfig] = None) -> None:
        if not documents:
            raise HybridSearchError("Provide at least one HybridDoc to index.")
        self.config = config or RRFConfig()
        seen_ids: Set[str] = set()
        self._docs: Dict[str, HybridDoc] = {}
        self._doc_tokens: Dict[str, Counter] = {}
        self._doc_lengths: Dict[str, int] = {}
        self._df: Counter = Counter()
        self._embedding_dim: Optional[int] = None

        for doc in documents:
            if not doc.doc_id:
                raise HybridSearchError("Document doc_id cannot be empty.")
            if doc.doc_id in seen_ids:
                raise HybridSearchError(f"Duplicate doc_id: '{doc.doc_id}'.")
            seen_ids.add(doc.doc_id)
            if doc.embedding is not None:
                dim = len(doc.embedding)
                if dim == 0:
                    raise HybridSearchError(f"Document '{doc.doc_id}' has an empty embedding.")
                if self._embedding_dim is None:
                    self._embedding_dim = dim
                elif self._embedding_dim != dim:
                    raise HybridSearchError(
                        f"Inconsistent embedding dim for '{doc.doc_id}': {dim} != {self._embedding_dim}."
                    )
            self._docs[doc.doc_id] = doc
            toks = tokenize(doc.text, use_stopwords=self.config.use_stopwords)
            counts = Counter(toks)
            self._doc_tokens[doc.doc_id] = counts
            self._doc_lengths[doc.doc_id] = len(toks)
            for term in counts.keys():
                self._df[term] += 1

        self._num_docs = len(self._docs)
        total_len = sum(self._doc_lengths.values())
        self._avgdl = total_len / self._num_docs if self._num_docs > 0 else 0.0

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1.0 + (self._num_docs - df + 0.5) / (df + 0.5))

    def _score_bm25(self, doc_id: str, query_terms: Sequence[str]) -> Tuple[float, Dict[str, float]]:
        counts = self._doc_tokens[doc_id]
        dl = self._doc_lengths[doc_id]
        avgdl = self._avgdl if self._avgdl > 0 else 1.0
        norm_len = 1.0 - self.config.b + self.config.b * (dl / avgdl)
        term_breakdown: Dict[str, float] = {}
        total = 0.0
        for term in dict.fromkeys(query_terms):
            tf = counts.get(term, 0)
            if tf == 0:
                term_breakdown[term] = 0.0
                continue
            idf = self._idf(term)
            numer = tf * (self.config.k1 + 1.0)
            denom = tf + self.config.k1 * norm_len
            val = idf * (numer / denom) if denom > 0 else 0.0
            term_breakdown[term] = val
            total += val
        return total, term_breakdown

    def search(
        self,
        query: str,
        query_embedding: Optional[Sequence[float]] = None,
        top_k: int = 5,
    ) -> List[RankedResult]:
        """Run BM25 and optional dense similarity, then fuse via weighted RRF."""
        if not query or not query.strip():
            raise HybridSearchError("Query string cannot be empty.")
        if top_k <= 0:
            raise HybridSearchError("top_k must be positive.")

        if query_embedding is not None and self._embedding_dim is not None:
            if len(query_embedding) != self._embedding_dim:
                raise HybridSearchError(
                    f"Query embedding dim {len(query_embedding)} does not match corpus dim {self._embedding_dim}."
                )

        query_terms = tokenize(query, use_stopwords=self.config.use_stopwords)
        bm25_raw: Dict[str, float] = {}
        term_maps: Dict[str, Dict[str, float]] = {}
        for doc_id in self._docs:
            score, breakdown = self._score_bm25(doc_id, query_terms)
            bm25_raw[doc_id] = score
            term_maps[doc_id] = breakdown

        bm25_ordered = sorted(self._docs.keys(), key=lambda d: (-bm25_raw[d], d))
        bm25_ranks: Dict[str, int] = {
            doc_id: rank for rank, doc_id in enumerate(bm25_ordered, start=1)
        }

        dense_raw: Dict[str, Optional[float]] = {d: None for d in self._docs}
        dense_ranks: Dict[str, Optional[int]] = {d: None for d in self._docs}
        if query_embedding is not None:
            dense_candidates: List[Tuple[str, float]] = []
            for doc_id, doc in self._docs.items():
                if doc.embedding is not None:
                    sim = _cosine_similarity(query_embedding, doc.embedding)
                    dense_raw[doc_id] = sim
                    dense_candidates.append((doc_id, sim))
            dense_candidates.sort(key=lambda pair: (-pair[1], pair[0]))
            for rank, (doc_id, _) in enumerate(dense_candidates, start=1):
                dense_ranks[doc_id] = rank

        fused: List[RankedResult] = []
        for doc_id, doc in self._docs.items():
            b_rank = bm25_ranks[doc_id]
            d_rank = dense_ranks[doc_id]
            rrf = self.config.bm25_weight / (self.config.rrf_k + b_rank)
            if d_rank is not None:
                rrf += self.config.dense_weight / (self.config.rrf_k + d_rank)
            fused.append(
                RankedResult(
                    doc_id=doc_id,
                    rrf_score=rrf,
                    bm25_score=bm25_raw[doc_id],
                    bm25_rank=b_rank,
                    dense_score=dense_raw[doc_id],
                    dense_rank=d_rank,
                    term_scores=term_maps[doc_id],
                    text=doc.text,
                    metadata=dict(doc.metadata),
                )
            )

        fused.sort(
            key=lambda r: (
                -r.rrf_score,
                -r.bm25_score,
                -(r.dense_score if r.dense_score is not None else -1.0),
                r.doc_id,
            )
        )
        return fused[:top_k]
