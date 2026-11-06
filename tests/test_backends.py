import pytest

pytest.importorskip("qdrant_client")

import random

import numpy as np

from backends import BruteForce, QdrantMem
from embed import embed_many
from gen_corpus import generate


def _build(cls, vecs):
    idx = cls(vecs.shape[1])
    idx.add(vecs)
    return idx


def test_brute_returns_k_and_finds_self():
    vecs = embed_many(["aa bb", "cc dd", "ee ff", "gg hh"])
    idx = _build(BruteForce, vecs)
    out = idx.search(vecs[2], 3)
    assert len(out) == 3
    assert out[0] == 2


def test_parity_on_every_corpus_query():
    c = generate(7)
    docs = embed_many(c["docs"])
    qs = embed_many([q["text"] for q in c["queries"]])
    brute, qd = _build(BruteForce, docs), _build(QdrantMem, docs)
    assert len(qs) > 0
    for i, q in enumerate(qs):
        assert brute.search(q, 3) == qd.search(q, 3), i


def test_property_parity_random_unit_vectors():
    rng = random.Random(99)
    for _ in range(5):
        n, dim = rng.randint(20, 60), 16
        vecs = np.array(
            [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n)], dtype=np.float32
        )
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        brute, qd = _build(BruteForce, vecs), _build(QdrantMem, vecs)
        for _ in range(10):
            q = np.array([rng.gauss(0, 1) for _ in range(dim)], dtype=np.float32)
            q /= np.linalg.norm(q)
            k = rng.randint(1, 8)
            assert brute.search(q, k) == qd.search(q, k)
