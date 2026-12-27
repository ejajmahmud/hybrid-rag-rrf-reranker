"""Hybrid BM25 + dense vector Reciprocal Rank Fusion (RRF) reranker."""
from .core import (
    HybridDoc,
    HybridReranker,
    HybridSearchError,
    RRFConfig,
    RankedResult,
)

__version__ = "0.1.0"
__all__ = [
    "HybridDoc",
    "HybridReranker",
    "HybridSearchError",
    "RRFConfig",
    "RankedResult",
]
