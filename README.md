# retrieval-recall-gate

[![CI](https://github.com/mpuodziukas-labs/retrieval-recall-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/mpuodziukas-labs/retrieval-recall-gate/actions/workflows/ci.yml)

<!-- if-then:begin sha=27187b73 -->
Turns the retrieval gate RED when the embedding distribution shifts past its ceilings.

| if | then | expect |
|---|---|---|
| you want to see the bundled shifted sample trip the drift check with exit 1 | run `bash scripts/planted-demo.sh` | exit 1, last lines below |

```text
corpus seed=7: 120 docs, 80 queries, 240 gold links, drift samples 400/400/400
drift drift_baseline -> drift_shifted: 400 vs 400 samples
centroid cosine shift 1.0023, ceiling 0.0500 FAIL
dims with PSI > 0.25: 455/1024, ceiling 12/1024 FAIL
DRIFT RED
```

| caught | limit |
|---|---|
| centroid cosine shift 1.0023 against a ceiling of 0.0500; most dims exceed the 0.25 PSI limit against a ceiling of 12 dims; DRIFT RED | Synthetic corpus and a hashing vectorizer with no semantics; small n makes the floors coarse. |

Exit 1 here is the gate holding this repo's own planted cases. It does not grade any other result.
<!-- if-then:end -->

A small, offline gate that fails a build when retrieval quality or the embedding distribution moves.

## The problem

A RAG system degrades quietly. Someone swaps the embedding model, changes the chunker, or ships
an index with unnormalized vectors, and answers get worse with no failing test. This repo turns
that into a build failure:

- Vector search behind one interface, with two backends: exact numpy cosine and Qdrant (in-memory local mode, no server, no Docker). The gate requires both to return the same top-k.
- A recall floor: recall@k and MRR against gold labels, exit 1 below a committed floor.
- Embedding drift detection: centroid cosine shift plus per-dimension PSI between a baseline sample and a new sample, exit 1 above a ceiling.
- A mutation-style selftest: the gate is only trusted because planted defects turn it RED.

Everything is deterministic (seed 7) and runs without downloading a model.

## Quickstart

```bash
make test
```

From a fresh clone:

```bash
git clone https://github.com/mpuodziukas-labs/retrieval-recall-gate
cd retrieval-recall-gate
make test      # unit tests, then the end-to-end verify
```

`make test` uses your `python3` when it already has the pinned stack. Otherwise it builds a venv
from the hash-pinned `requirements.txt` (the one step that needs a network). Set `PYTHON=` to pick
an interpreter. Other targets:

- `make mutants` plants defects in temp copies of the tree; each must turn the gate RED and the clean control must stay GREEN.
- `make regen` rebuilds the results block below from the code.

[SPEC.md](SPEC.md) lists each behaviour with the command that shows it.

## Results

Produced by `make regen`; do not edit by hand. CI fails if the block differs from the output.

<!-- regen:start -->
```
$ python3 gen_corpus.py --seed 7 --out corpus.json   # exit 0
corpus seed=7: 120 docs, 80 queries, 240 gold links, drift samples 400/400/400

$ python3 gate.py --corpus corpus.json --thresholds thresholds.json   # exit 0
corpus: 120 docs, 80 queries
parity: 80/80 queries identical top-3 (numpy vs qdrant) ok
recall@3: 219/240 gold docs retrieved, floor 204/240 ok
mrr@3: 0.9812, floor 0.9000 ok
GATE GREEN

$ python3 drift.py --corpus corpus.json --baseline drift_baseline --new drift_clean --thresholds thresholds.json   # exit 0
drift drift_baseline -> drift_clean: 400 vs 400 samples
centroid cosine shift 0.0217, ceiling 0.0500 ok
dims with PSI > 0.25: 0/1024, ceiling 12/1024 ok
DRIFT GREEN

$ python3 drift.py --corpus corpus.json --baseline drift_baseline --new drift_shifted --thresholds thresholds.json   # exit 1
drift drift_baseline -> drift_shifted: 400 vs 400 samples
centroid cosine shift 1.0023, ceiling 0.0500 FAIL
dims with PSI > 0.25: 455/1024, ceiling 12/1024 FAIL
DRIFT RED
```

| ranker | gold docs in top 3 | MRR@3 |
|---|---|---|
| random order (seed 7) | 6/240 | 0.0521 |
| hashing vectorizer, exact numpy cosine | 219/240 | 0.9812 |
| committed floor in `thresholds.json` | 204/240 | 0.9000 |
| numpy and Qdrant return identical top-3 | 80/80 queries | n/a |
<!-- regen:end -->

The random-order row is the baseline: what a ranker with no signal scores on the same labels with
the same metrics. The gate is meaningful only because the vectorizer sits far above that row and the
committed floor sits between the two.

## Honesty statement

The corpus is synthetic (pseudo-words in families) and the embedder is a hashing stand-in, so the
repo runs offline and deterministically. The outputs show that the gate and the drift check turn RED
on planted defects and stay GREEN on the clean run. They are not a benchmark of any real embedding
model or dataset. See Limitations.

## How it works

| File | Role |
| --- | --- |
| `embed.py` | Seeded hashing vectorizer: char 3- and 4-grams hashed with a keyed blake2b into 1024 dims, signed, L2-normalized. |
| `backends.py` | `BruteForce` (numpy dot on unit vectors) and `QdrantMem` (`QdrantClient(":memory:")`, cosine). Same `add` / `search` interface. |
| `metrics.py` | `recall_hits` (found/total gold docs in top k) and `mrr`. |
| `gen_corpus.py` | Synthetic corpus: 40 families of 3 documents sharing rare words, 2 queries per family, gold = the family. Also emits drift samples. |
| `gate.py` | Runs both backends, checks parity, recall@k floor and MRR floor. Exit 1 on any failure or on an empty corpus. |
| `drift.py` | Centroid cosine shift and per-dimension PSI (10 bins cut at baseline quantiles). Exit 1 above the ceilings. |
| `thresholds.json` | The committed floors and ceilings. |
| `scripts/verify.sh` | Runs generate, gate, drift clean, drift planted (must be RED). `--selftest` plants defects in temp copies under `build/selftest/`. |
| `scripts/regen.py` | Rebuilds the README results block. |

## Design decisions and trade-offs

- Two backends and a parity check, not one. Exact numpy is the reference; Qdrant is what a deployment would run. If the two disagree, the index or the vectors are wrong (un-normalized vectors are the usual cause), so parity catches it before recall does. Cost: a second code path to keep in step.
- A committed floor, not a relative regression test. A floor in `thresholds.json` is reviewable in a pull request and cannot drift with the baseline. Cost: it must be re-set by hand when the corpus or embedder legitimately changes.
- Recall and MRR together. Recall@k says whether the gold doc is in the window; MRR says how high it ranks. A change that moves gold down the list can keep recall flat while MRR falls.
- PSI per dimension plus a centroid shift. The centroid catches a global move, PSI catches a change in a few dimensions that the mean hides. Cost: both need a few hundred samples per side.
- Exit 1 on an empty corpus or empty sample. A gate that reports a pass on zero items is worse than none.
- A synthetic corpus and a hashing embedder. The repo is reproducible offline in seconds. Cost: it shows the gate logic, not any model.

### Bring your own embedder

The gate does not know what an embedding is. `run_gate(embed_fn, corpus, thresholds)` in `gate.py` takes any
callable that maps a string to a 1-D float vector. For a real model, pass your own function and
make sure it returns unit-length vectors (the numpy backend ranks by dot product; Qdrant normalizes itself,
so un-normalized vectors make the two disagree, which is exactly what the parity check catches).

### Ties

Lexical vectors produce exact score ties and Qdrant orders ties arbitrarily. Both backends break ties the same
way (score rounded to 6 decimals, then lower id), and Qdrant is over-fetched by 16 so a tie that straddles the
cut at k resolves the same way. Without this, a query could disagree between backends.

## Limitations

- The corpus is synthetic: random pseudo-words in families. It exercises the gate logic, not real language.
- The hashing vectorizer matches on character overlap only. It has no semantics, no synonyms, no paraphrase handling.
- The numbers above are not a production embedding benchmark and say nothing about any real model or dataset. A real use needs a real labelled query set and a floor chosen from a measured baseline.
- n is small, so the floors are coarse: one lost gold doc moves recall by one count in the table.
- The floors in `thresholds.json` were set by hand with margin below the measured run, not derived statistically.
- PSI and the centroid shift need a few hundred samples per side to be stable.
- Qdrant is used in local in-memory mode. This does not test a server deployment, network behavior or approximate (HNSW) recall.

## License

MIT, see `LICENSE`.
