# SPEC

One row per behaviour. Each command runs from the repo root with the pinned requirements installed
(`make test` installs them into a venv when your interpreter lacks them). No network and no model at run time.

| behaviour | command |
|---|---|
| Whole suite passes: unit tests, then the end-to-end verify | `make test` |
| Both backends return the same top-k on every corpus query | `python3 -m pytest -q tests/test_backends.py::test_parity_on_every_corpus_query` |
| Parity also holds on random unit vectors | `python3 -m pytest -q tests/test_backends.py::test_property_parity_random_unit_vectors` |
| A clean corpus passes the gate | `python3 -m pytest -q tests/test_gate.py::test_gate_green_on_clean_corpus` |
| An unreachable recall floor turns the gate RED | `python3 -m pytest -q tests/test_gate.py::test_gate_red_when_floor_unreachable` |
| A wrong gold mapping turns the gate RED | `python3 -m pytest -q tests/test_gate.py::test_gate_red_on_wrong_gold` |
| An empty query set is refused, never a pass | `python3 -m pytest -q tests/test_gate.py::test_gate_refuses_empty_queries` |
| Any embedder callable can be gated | `python3 -m pytest -q tests/test_gate.py::test_run_gate_accepts_any_embedder` |
| Recall counts gold docs found in the top k | `python3 -m pytest -q tests/test_metrics.py::test_recall_hits_counts` |
| MRR matches a hand computation | `python3 -m pytest -q tests/test_metrics.py::test_mrr_hand_computed` |
| Embeddings are unit length and deterministic | `python3 -m pytest -q tests/test_embed.py::test_unit_norm tests/test_embed.py::test_deterministic` |
| The corpus is deterministic for a seed | `python3 -m pytest -q tests/test_corpus.py::test_deterministic_for_seed` |
| Identical samples show zero drift | `python3 -m pytest -q tests/test_drift.py::test_identical_samples_have_zero_shift` |
| Drift is GREEN on a clean resample and RED on a shifted one | `python3 -m pytest -q tests/test_drift.py::test_cli_green_on_clean_red_on_shifted` |
| An empty drift sample is an error, never a pass | `python3 -m pytest -q tests/test_drift.py::test_empty_sample_is_an_error` |
| Planted defects turn the gate RED and the clean control stays GREEN | `make mutants` |
| The README results block matches the code | `make regen` |
