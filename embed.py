"""Seeded hashing vectorizer: a deterministic, offline stand-in for an embedding model.

Character n-grams are hashed (keyed by the seed) into a fixed number of
dimensions with a +/-1 sign, then the vector is L2-normalized. It has no
semantic knowledge, only lexical overlap. The gate does not care: any
callable text -> 1-D float vector can replace `embed`.
"""
import hashlib

import numpy as np

DIM = 1024
SEED = 7
NGRAMS = (3, 4)


def embed(text, dim=DIM, seed=SEED):
    key = str(seed).encode()
    padded = " " + " ".join(text.lower().split()) + " "
    vec = np.zeros(dim, dtype=np.float64)
    for n in NGRAMS:
        for i in range(len(padded) - n + 1):
            h = hashlib.blake2b(padded[i : i + n].encode(), digest_size=8, key=key).digest()
            v = int.from_bytes(h, "little")
            vec[v % dim] += 1.0 if (v >> 40) & 1 else -1.0
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return vec.astype(np.float32)
    vec = vec / norm
    return vec.astype(np.float32)


def embed_many(texts, dim=DIM, seed=SEED):
    if not texts:
        return np.zeros((0, dim), dtype=np.float32)
    return np.stack([embed(t, dim, seed) for t in texts])
