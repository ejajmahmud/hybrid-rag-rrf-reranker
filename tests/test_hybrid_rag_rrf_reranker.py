"""Unit tests for hybrid-rag-rrf-reranker."""
import io
import json
import unittest
from contextlib import redirect_stdout

from hybrid_rag_rrf_reranker import (
    HybridDoc,
    HybridReranker,
    HybridSearchError,
    RRFConfig,
)
from hybrid_rag_rrf_reranker.cli import main as cli_main


class TestHybridRagRrfReranker(unittest.TestCase):
    def test_bm25_and_term_breakdown(self) -> None:
        docs = [
            HybridDoc("d1", "kubernetes pod crashloopbackoff diagnostics"),
            HybridDoc("d2", "kubernetes cluster scaling guide"),
            HybridDoc("d3", "postgres vacuum tuning"),
        ]
        reranker = HybridReranker(docs)
        res = reranker.search("kubernetes crashloopbackoff", top_k=3)
        self.assertEqual(res[0].doc_id, "d1")
        self.assertGreater(res[0].term_scores["crashloopbackoff"], res[0].term_scores["kubernetes"])
        self.assertEqual(res[2].bm25_score, 0.0)

    def test_rrf_combines_dense_and_lexical_signals(self) -> None:
        docs = [
            HybridDoc("both", "latency spike redis timeout", embedding=[0.95, 0.05]),
            HybridDoc("lex_only", "latency spike redis timeout", embedding=[0.0, 1.0]),
            HybridDoc("dense_only", "unrelated storage note", embedding=[0.99, 0.01]),
        ]
        reranker = HybridReranker(docs, config=RRFConfig(rrf_k=10))
        res = reranker.search("redis timeout", query_embedding=[1.0, 0.0], top_k=3)
        self.assertEqual(res[0].doc_id, "both")
        self.assertEqual(res[0].bm25_rank, 1)
        self.assertEqual(res[0].dense_rank, 2)

    def test_weighted_rrf_favors_configured_retriever(self) -> None:
        docs = [
            HybridDoc("lex", "exact error_code_99 match", embedding=[0.0, 1.0]),
            HybridDoc("sem", "general troubleshooting manual", embedding=[1.0, 0.0]),
        ]
        dense_heavy = HybridReranker(docs, config=RRFConfig(rrf_k=10, bm25_weight=0.2, dense_weight=3.0))
        res = dense_heavy.search("error_code_99", query_embedding=[1.0, 0.0], top_k=2)
        self.assertEqual(res[0].doc_id, "sem")

    def test_lexical_only_when_no_query_embedding(self) -> None:
        docs = [
            HybridDoc("a", "alpha beta", embedding=[1.0, 0.0]),
            HybridDoc("b", "gamma delta", embedding=[0.0, 1.0]),
        ]
        reranker = HybridReranker(docs)
        res = reranker.search("gamma", top_k=2)
        self.assertEqual(res[0].doc_id, "b")
        self.assertIsNone(res[0].dense_score)
        self.assertIsNone(res[0].dense_rank)

    def test_dimension_mismatch_and_invalid_inputs_raise(self) -> None:
        with self.assertRaises(HybridSearchError):
            HybridReranker([])
        with self.assertRaises(HybridSearchError):
            HybridReranker([HybridDoc("a", "hi", [1.0]), HybridDoc("b", "lo", [1.0, 2.0])])
        reranker = HybridReranker([HybridDoc("a", "hi", [1.0, 0.0])])
        with self.assertRaises(HybridSearchError):
            reranker.search("hi", query_embedding=[1.0, 0.0, 0.0])
        with self.assertRaises(HybridSearchError):
            reranker.search("   ")

    def test_zero_norm_vector_returns_zero_cosine(self) -> None:
        reranker = HybridReranker([HybridDoc("a", "alpha", [0.0, 0.0])])
        res = reranker.search("alpha", query_embedding=[1.0, 0.0], top_k=1)
        self.assertEqual(res[0].dense_score, 0.0)

    def test_cli_demo_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--demo", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["results"][0]["doc_id"], "auth_errors")


if __name__ == "__main__":
    unittest.main()
