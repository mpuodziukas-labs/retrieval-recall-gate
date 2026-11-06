# retrieval-recall-gate

[![CI](https://github.com/mpuodziukas-labs/retrieval-recall-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/mpuodziukas-labs/retrieval-recall-gate/actions/workflows/ci.yml)

A small, offline gate that fails a build when retrieval quality or embedding
distribution moves. It covers four things:

- Vector search behind one interface, with two backends: exact numpy cosine and Qdrant (in-memory local mode, no server, no Docker).
- A recall floor: recall@k and MRR against gold labels, exit 1 below a committed floor.
- Embedding drift detection: centroid cosine shift plus per-dimension PSI between a baseline sample and a new sample, exit 1 above a ceiling.
- A mutation-style selftest: the gate is only trusted because planted defects turn it RED.

Everything is deterministic and runs without downloading a model.

## Honesty Statement

The corpus is synthetic (pseudo-words in families) and the embedder is a hashing stand-in, so the repo runs offline and deterministically. The outputs show that the gate and the drift check turn RED on the planted defects and stay GREEN on the clean run. They are not a benchmark of any real embedding model or dataset. See Limitations.

## What it proves

1. Both backends return identical top-k ids on every query (80/80 on the bundled corpus).
2. The recall floor in `thresholds.json` is enforced: broken normalization, an off-by-one in top-k and a wrong gold mapping each turn the gate RED (3/3 planted defects).
3. The drift oracle separates a clean resample from a shifted-vocabulary sample, and disabling its thresholds is caught (1/1 planted defect).
4. A clean run is GREEN, so the selftest is not RED for every input (1/1 control).

## 60-second run

```bash
git clone <this repo> retrieval-recall-gate
cd retrieval-recall-gate
pip install -r requirements.txt
bash scripts/verify.sh              # one GREEN line
bash scripts/verify.sh --selftest   # plants 4 defects, each must go RED
pytest -q                           # 30 tests
```

Set `PYTHON=/path/to/python` if `python3` is not the interpreter that has the requirements.

## Real output (this repo, seed 7)

`python3 gen_corpus.py --seed 7 --out corpus.json`:

```
corpus seed=7: 120 docs, 80 queries, 240 gold links, drift samples 400/400/400
```

`python3 gate.py --corpus corpus.json --thresholds thresholds.json`:

```
corpus: 120 docs, 80 queries
parity: 80/80 queries identical top-3 (numpy vs qdrant) ok
recall@3: 219/240 gold docs retrieved, floor 204/240 ok
mrr@3: 0.9812, floor 0.9000 ok
GATE GREEN
```

`python3 drift.py` against the clean resample, then the shifted sample:

```
drift drift_baseline -> drift_clean: 400 vs 400 samples
centroid cosine shift 0.0217, ceiling 0.0500 ok
dims with PSI > 0.25: 0/1024, ceiling 12/1024 ok
DRIFT GREEN

drift drift_baseline -> drift_shifted: 400 vs 400 samples
centroid cosine shift 1.0023, ceiling 0.0500 FAIL
dims with PSI > 0.25: 455/1024, ceiling 12/1024 FAIL
DRIFT RED
```

`bash scripts/verify.sh`:

```
verify GREEN 4/4 checks (corpus, recall gate, drift clean, drift planted RED)
```

`bash scripts/verify.sh --selftest`:

```
  [GREEN ok] clean control
  [RED ok] broken-normalization
  [RED ok] off-by-one-topk
  [RED ok] wrong-gold-mapping
  [RED ok] drift-threshold-disabled
selftest 5/5 (4 planted defects RED, 1 clean control GREEN)
```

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

### Bring your own embedder

The gate does not know what an embedding is. `run_gate(embed_fn, corpus, thresholds)` in `gate.py` takes any
callable that maps a string to a 1-D float vector. The bundled hashing vectorizer is a stand-in for a real
embedding model so the repo runs offline and deterministically. For a real model, pass your own function and
make sure it returns unit-length vectors (the numpy backend ranks by dot product; Qdrant normalizes itself,
so un-normalized vectors make the two disagree, which is exactly what the parity check catches).

### Ties

Lexical vectors produce exact score ties and Qdrant orders ties arbitrarily. Both backends break ties the same
way (score rounded to 6 decimals, then lower id), and Qdrant is over-fetched by 16 so a tie that straddles the
cut at k resolves the same way. Without this, one of the 80 queries disagreed between backends.

## Limitations

- The corpus is synthetic: random pseudo-words in families. It exercises the gate logic, not real language.
- The hashing vectorizer matches on character overlap only. It has no semantics, no synonyms, no paraphrase handling.
- The numbers above are not a production embedding benchmark and say nothing about any real model or dataset.
  A real use needs a real labelled query set and a floor chosen from a measured baseline.
- n is small (120 docs, 80 queries, 240 gold links), so the floors are coarse. One lost gold doc is 1/240.
- The floors in `thresholds.json` were set by hand with margin below the measured run (204/240 floor against 219/240 measured), not derived statistically.
- PSI and the centroid shift need a few hundred samples per side to be stable; the bundled samples are 400 each.
- Qdrant is used in local in-memory mode. This does not test a server deployment, network behavior or approximate (HNSW) recall.

## License

MIT, see `LICENSE`.
