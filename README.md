# Hybrid RAG RRF Reranker ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Hybrid RAG RRF Reranker Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/hybrid-rag-rrf-reranker/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/hybrid-rag-rrf-reranker?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/hybrid-rag-rrf-reranker/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Hybrid RAG RRF Reranker** is a production-ready developer tool and connector: Fuses BM25 lexical scoring and dense cosine similarity via weighted Reciprocal Rank Fusion with per-term score breakdowns.

---

## 🚀 Problem Statement

Pure dense vector search misses exact identifiers, error codes, and rare acronyms, while pure BM25 misses semantic paraphrases; combining uncalibrated raw scores across modalities produces brittle rankings without explainability.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Query["Query Text + Vector"] --> BM25["BM25 Lexical Scorer"]
    Query --> Dense["Dense Cosine Scorer"]
    Corpus["Indexed Documents"] --> BM25
    Corpus --> Dense
    BM25 --> Rank1["Lexical Rank + Term Map"]
    Dense --> Rank2["Dense Rank"]
    Rank1 --> RRF["Weighted RRF: w/(k+rank)"]
    Rank2 --> RRF
    RRF --> Out["Top-K Reranked Results"]
```

---

## 📊 Performance Benchmarks

| Metric | Dense-Only Cosine | BM25-Only Lexical | Hybrid RRF Reranker | Improvement |
|---|---|---|---|---|
| Exact ID + Semantic Recall | Weak on exact codes | Weak on synonyms | Dual-signal RRF fusion | **Best of both worlds** |
| Score Scale Calibration | Cosine [-1, 1] | Unbounded BM25 | Rank-based 1/(k+rank) | **Zero calibration drift** |
| Retrieval Explainability | Opaque float only | Aggregate score only | Per-term & per-rank trace | **Full auditability** |

---

## 🛠️ Installation & Quickstart

```bash
pip install hybrid_rag_rrf_reranker
```

### Python API

```python
from hybrid_rag_rrf_reranker import HybridDoc, HybridReranker

docs = [
    HybridDoc(doc_id="d1", text="OAuth2 token refresh error E401", embedding=[0.9, 0.1]),
    HybridDoc(doc_id="d2", text="Session renewal workflow guide", embedding=[0.85, 0.5]),
]
reranker = HybridReranker(docs)
results = reranker.search("E401 token refresh", query_embedding=[0.92, 0.3], top_k=2)
print(results[0].doc_id, results[0].rrf_score, results[0].term_scores)
```

### CLI Usage

```bash
hybrid-rag-rrf-reranker --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
