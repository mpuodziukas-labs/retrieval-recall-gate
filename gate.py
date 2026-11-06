"""Retrieval gate: recall@k and MRR against gold labels, with a committed floor.

Exit 0 when every check passes, 1 when any fails. Counts are printed as N/N.
Model-agnostic: `run_gate(embed_fn, corpus, thresholds)` takes any callable
text -> 1-D vector.

usage: python3 gate.py --corpus corpus.json --thresholds thresholds.json
"""
import argparse
import json
import math
import sys

import numpy as np

from backends import BruteForce, QdrantMem
from embed import embed
from metrics import mrr, recall_hits


def run_gate(embed_fn, corpus, thresholds):
    k = thresholds["k"]
    queries = corpus["queries"]
    if not queries or not corpus["docs"]:
        raise ValueError("empty corpus or query set: refusing to report a pass")

    docs = [embed_fn(t) for t in corpus["docs"]]
    qvecs = [embed_fn(q["text"]) for q in queries]
    dim = len(docs[0])
    brute, qdrant = BruteForce(dim), QdrantMem(dim)
    for idx in (brute, qdrant):
        idx.add(np.stack(docs))

    brute_res = [brute.search(v, k) for v in qvecs]
    qdrant_res = [qdrant.search(v, k) for v in qvecs]
    parity = sum(a == b for a, b in zip(brute_res, qdrant_res))

    golds = [set(q["gold"]) for q in queries]
    hits, total = recall_hits(brute_res, golds, k)
    floor_hits = math.ceil(round(thresholds["min_recall"] * total, 9))
    mrr_val = mrr(brute_res, golds)
    return {
        "k": k,
        "n_docs": len(docs),
        "n_queries": len(queries),
        "parity": parity,
        "parity_ok": parity == len(queries),
        "hits": hits,
        "total": total,
        "floor_hits": floor_hits,
        "recall_ok": hits >= floor_hits,
        "mrr": mrr_val,
        "min_mrr": thresholds["min_mrr"],
        "mrr_ok": mrr_val >= thresholds["min_mrr"],
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--thresholds", required=True)
    args = ap.parse_args(argv)
    with open(args.corpus) as f:
        corpus = json.load(f)
    with open(args.thresholds) as f:
        thresholds = json.load(f)

    try:
        r = run_gate(embed, corpus, thresholds)
    except ValueError as e:
        print(f"GATE RED: {e}")
        return 1

    k = r["k"]
    flag = lambda ok: "ok" if ok else "FAIL"  # noqa: E731
    print(f"corpus: {r['n_docs']} docs, {r['n_queries']} queries")
    print(f"parity: {r['parity']}/{r['n_queries']} queries identical top-{k} (numpy vs qdrant) {flag(r['parity_ok'])}")
    print(f"recall@{k}: {r['hits']}/{r['total']} gold docs retrieved, floor {r['floor_hits']}/{r['total']} {flag(r['recall_ok'])}")
    print(f"mrr@{k}: {r['mrr']:.4f}, floor {r['min_mrr']:.4f} {flag(r['mrr_ok'])}")
    passed = r["parity_ok"] and r["recall_ok"] and r["mrr_ok"]
    print("GATE GREEN" if passed else "GATE RED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
