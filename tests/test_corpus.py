from gen_corpus import generate


def test_deterministic_for_seed():
    assert generate(7) == generate(7)


def test_different_seed_differs():
    assert generate(7)["docs"] != generate(8)["docs"]


def test_gold_ids_valid_and_nonempty():
    c = generate(7)
    n = len(c["docs"])
    assert len(c["queries"]) > 0
    for q in c["queries"]:
        assert len(q["gold"]) > 0
        assert all(0 <= g < n for g in q["gold"])


def test_gold_docs_share_the_query_rare_terms():
    c = generate(7)
    for q in c["queries"]:
        rare = set(q["text"].split()) & set(c["docs"][q["gold"][0]].split())
        assert rare, q


def test_drift_samples_present():
    c = generate(7)
    for key in ("drift_baseline", "drift_clean", "drift_shifted"):
        assert len(c[key]) >= 100
