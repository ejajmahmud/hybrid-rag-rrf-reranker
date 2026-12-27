"""CLI entrypoint for hybrid-rag-rrf-reranker."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import HybridDoc, HybridReranker, HybridSearchError, RRFConfig


def _demo_payload() -> Dict[str, Any]:
    return {
        "query": "E401 token refresh timeout",
        "query_embedding": [0.9, 0.3, 0.1],
        "top_k": 3,
        "documents": [
            {
                "doc_id": "auth_errors",
                "text": "Error E401 occurs when OAuth2 token refresh hits upstream timeout.",
                "embedding": [0.88, 0.32, 0.12],
                "metadata": {"source": "runbook"},
            },
            {
                "doc_id": "token_guide",
                "text": "How to rotate and renew bearer credentials before expiration.",
                "embedding": [0.91, 0.28, 0.09],
                "metadata": {"source": "docs"},
            },
            {
                "doc_id": "billing_faq",
                "text": "Invoice PDF generation schedule and tax ID configuration.",
                "embedding": [0.05, 0.1, 0.98],
                "metadata": {"source": "faq"},
            },
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag-rrf-reranker",
        description="Fuse BM25 lexical and dense cosine rankings via weighted RRF.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in hybrid search demo")
    parser.add_argument("--input", type=str, help="Path to JSON query & documents payload")
    parser.add_argument("--top-k", type=int, default=None, help="Override top-k result count")
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF rank smoothing constant k")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    args = parser.parse_args(argv)

    if not args.demo and not args.input:
        parser.error("Provide --input <path> or --demo")

    try:
        if args.demo:
            payload = _demo_payload()
        else:
            payload = json.loads(Path(args.input).read_text(encoding="utf-8"))

        docs = [
            HybridDoc(
                doc_id=d["doc_id"],
                text=d["text"],
                embedding=d.get("embedding"),
                metadata=d.get("metadata", {}),
            )
            for d in payload["documents"]
        ]
        cfg = RRFConfig(
            rrf_k=payload.get("rrf_k", args.rrf_k),
            bm25_weight=payload.get("bm25_weight", 1.0),
            dense_weight=payload.get("dense_weight", 1.0),
        )
        reranker = HybridReranker(docs, config=cfg)
        top_k = args.top_k or payload.get("top_k", 5)
        results = reranker.search(
            query=payload["query"],
            query_embedding=payload.get("query_embedding"),
            top_k=top_k,
        )
    except (OSError, KeyError, TypeError, json.JSONDecodeError, HybridSearchError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    out = {"query": payload["query"], "results": [r.to_dict() for r in results]}
    if args.as_json:
        print(json.dumps(out, indent=2))
    else:
        for idx, res in enumerate(results, start=1):
            print(f"{idx}. [{res.doc_id}] rrf={res.rrf_score:.6f} bm25={res.bm25_score:.3f} dense={res.dense_score}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
