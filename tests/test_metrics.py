import random

from metrics import mrr, recall_hits


def test_recall_hits_counts():
    results = [[1, 2, 3], [9, 8, 7]]
    golds = [{1, 3, 5}, {4}]
    assert recall_hits(results, golds, 3) == (2, 4)


def test_recall_respects_k():
    assert recall_hits([[1, 2, 3]], [{3}], 2) == (0, 1)


def test_mrr_hand_computed():
    results = [[5, 1, 2], [7, 8, 9], [4, 3, 2]]
    golds = [{1}, {0}, {4}]
    assert abs(mrr(results, golds) - (0.5 + 0.0 + 1.0) / 3) < 1e-12


def test_property_bounds_and_monotone_in_k():
    rng = random.Random(5)
    for _ in range(100):
        results = [rng.sample(range(30), 10) for _ in range(6)]
        golds = [set(rng.sample(range(30), rng.randint(1, 4))) for _ in range(6)]
        prev = -1
        for k in range(1, 11):
            hits, total = recall_hits(results, golds, k)
            assert 0 <= hits <= total
            assert hits >= prev
            prev = hits
        assert 0.0 <= mrr(results, golds) <= 1.0
