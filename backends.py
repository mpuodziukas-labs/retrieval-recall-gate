"""Two index backends behind one interface.

    idx = Backend(dim); idx.add(matrix); idx.search(vector, k) -> list of row ids

Doc id == row position in the matrix passed to `add`. Vectors are expected to be
unit length: BruteForce ranks by dot product, Qdrant ranks by cosine (it
normalizes internally), so un-normalized input makes the two disagree.

Exact score ties happen with lexical vectors and Qdrant orders them arbitrarily.
Both backends therefore break ties the same way: score rounded to 6 decimals,
then lower id first. Qdrant is over-fetched so a tie group straddling the cut
at k is resolved the same way too.
"""
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


OVERFETCH = 16


class BruteForce:
    def __init__(self, dim):
        self.vecs = np.zeros((0, dim), dtype=np.float32)

    def add(self, vectors):
        self.vecs = np.asarray(vectors, dtype=np.float32)

    def search(self, vector, k):
        scores = self.vecs @ np.asarray(vector, dtype=np.float32)
        order = np.lexsort((np.arange(len(scores)), -np.round(scores.astype(np.float64), 6)))
        return order[:k].tolist()


class QdrantMem:
    COLLECTION = "docs"

    def __init__(self, dim):
        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            self.COLLECTION,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

    def add(self, vectors):
        points = [PointStruct(id=i, vector=v.tolist()) for i, v in enumerate(vectors)]
        self.client.upsert(self.COLLECTION, points=points)

    def search(self, vector, k):
        res = self.client.query_points(
            self.COLLECTION, query=np.asarray(vector).tolist(), limit=k + OVERFETCH
        )
        ranked = sorted(res.points, key=lambda p: (-round(p.score, 6), int(p.id)))
        return [int(p.id) for p in ranked[:k]]
