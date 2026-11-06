import random
import string

import numpy as np

from embed import DIM, embed, embed_many


def test_shape_and_dtype():
    v = embed("hello world")
    assert v.shape == (DIM,)
    assert v.dtype == np.float32


def test_unit_norm():
    assert abs(float(np.linalg.norm(embed("some text here"))) - 1.0) < 1e-5


def test_deterministic():
    assert np.array_equal(embed("same text"), embed("same text"))


def test_seed_changes_vector():
    assert not np.array_equal(embed("same text", seed=1), embed("same text", seed=2))


def test_similar_text_closer_than_unrelated():
    a = embed("quantum flux capacitor design")
    b = embed("quantum flux capacitors designs")
    c = embed("zebra migration across savanna")
    assert float(a @ b) > float(a @ c)


def test_empty_text_is_zero_vector_not_nan():
    v = embed("")
    assert not np.isnan(v).any()


def test_embed_many_matches_embed():
    texts = ["alpha beta", "gamma delta"]
    m = embed_many(texts)
    assert m.shape == (2, DIM)
    assert np.array_equal(m[1], embed(texts[1]))


def test_property_random_strings_unit_or_zero():
    rng = random.Random(1234)
    alphabet = string.ascii_letters + string.digits + " "
    for _ in range(200):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 80)))
        n = float(np.linalg.norm(embed(text)))
        assert abs(n - 1.0) < 1e-4 or n == 0.0, (text, n)
