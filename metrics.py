"""Retrieval metrics. `results[i]` is the ranked id list for query i, `golds[i]` its gold id set."""


def recall_hits(results, golds, k):
    """Return (gold docs found in the top k, total gold docs) summed over queries."""
    hits = sum(len(set(r[:k]) & g) for r, g in zip(results, golds))
    total = sum(len(g) for g in golds)
    return hits, total


def mrr(results, golds):
    """Mean reciprocal rank of the first gold doc in each ranked list (0 if absent)."""
    if not results:
        return 0.0
    total = 0.0
    for r, g in zip(results, golds):
        for rank, doc_id in enumerate(r, start=1):
            if doc_id in g:
                total += 1.0 / rank
                break
    return total / len(results)
