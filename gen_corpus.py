"""Synthetic corpus with gold labels.

Documents come in families of DOCS_PER_FAM that share 3 rare pseudo-words plus
a topic vocabulary and some common words. A query repeats some rare words of a
family; its gold set is that family's documents. Three extra text samples feed
the drift oracle: a baseline, a clean resample (same vocabulary) and a shifted
sample (disjoint vocabulary built from different letters).

usage: python3 gen_corpus.py --seed 7 --out corpus.json
"""
import argparse
import json
import random

N_FAM = 40
DOCS_PER_FAM = 3
N_TOPICS = 8
DRIFT_N = 400

CONS_A, VOW_A = "bdfgklmnprstv", "aeiou"
CONS_B, VOW_B = "cjqxzwh", "yoeu"


def _words(rng, n, cons, vow, seen):
    out = []
    while len(out) < n:
        w = "".join(rng.choice(cons) + rng.choice(vow) for _ in range(rng.randint(2, 3)))
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def _vocab(rng, cons, vow, seen):
    return {
        "rare": [_words(rng, 3, cons, vow, seen) for _ in range(N_FAM)],
        "topic": [_words(rng, 25, cons, vow, seen) for _ in range(N_TOPICS)],
        "common": _words(rng, 30, cons, vow, seen),
    }


def _doc(rng, vocab, fam):
    words = list(vocab["rare"][fam])
    words += rng.sample(vocab["topic"][fam % N_TOPICS], 4)
    words += rng.sample(vocab["common"], 3)
    rng.shuffle(words)
    return " ".join(words)


def _query(rng, vocab, fam, hard):
    n_rare = 2 if hard else 3
    words = rng.sample(vocab["rare"][fam], n_rare)
    words += rng.sample(vocab["topic"][fam % N_TOPICS], 2 if hard else 1)
    words += rng.sample(vocab["common"], 1)
    rng.shuffle(words)
    return " ".join(words)


def generate(seed):
    rng = random.Random(seed)
    seen = set()
    main = _vocab(rng, CONS_A, VOW_A, seen)
    shifted = _vocab(rng, CONS_B, VOW_B, seen)

    docs, docs_of = [], {}
    for fam in range(N_FAM):
        docs_of[fam] = []
        for _ in range(DOCS_PER_FAM):
            docs_of[fam].append(len(docs))
            docs.append(_doc(rng, main, fam))

    queries = []
    for fam in range(N_FAM):
        for hard in (False, True):
            gold = docs_of[fam]
            queries.append({"text": _query(rng, main, fam, hard), "gold": gold})

    def sample(vocab):
        return [_doc(rng, vocab, rng.randrange(N_FAM)) for _ in range(DRIFT_N)]

    return {
        "seed": seed,
        "docs": docs,
        "queries": queries,
        "drift_baseline": sample(main),
        "drift_clean": sample(main),
        "drift_shifted": sample(shifted),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    corpus = generate(args.seed)
    with open(args.out, "w") as f:
        json.dump(corpus, f)
    gold_links = sum(len(q["gold"]) for q in corpus["queries"])
    print(
        f"corpus seed={args.seed}: {len(corpus['docs'])} docs, "
        f"{len(corpus['queries'])} queries, {gold_links} gold links, "
        f"drift samples {len(corpus['drift_baseline'])}/{len(corpus['drift_clean'])}/"
        f"{len(corpus['drift_shifted'])}"
    )


if __name__ == "__main__":
    main()
