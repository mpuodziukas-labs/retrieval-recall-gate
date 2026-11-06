import pytest

pytest.importorskip("qdrant_client")

import json
import os
import subprocess
import sys

import numpy as np

from drift import drift_report
from embed import embed_many
from gen_corpus import generate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cli(corpus_path, new_key):
    return subprocess.run(
        [
            sys.executable,
            os.path.join(ROOT, "drift.py"),
            "--corpus", corpus_path,
            "--baseline", "drift_baseline",
            "--new", new_key,
            "--thresholds", os.path.join(ROOT, "thresholds.json"),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )


def test_identical_samples_have_zero_shift():
    x = embed_many(generate(7)["drift_baseline"])
    rep = drift_report(x, x)
    assert rep["centroid_shift"] < 1e-6
    assert rep["psi_dims_over"] == 0


def test_shifted_vocab_reports_larger_shift_than_clean():
    c = generate(7)
    base = embed_many(c["drift_baseline"])
    clean = drift_report(base, embed_many(c["drift_clean"]))
    shifted = drift_report(base, embed_many(c["drift_shifted"]))
    assert shifted["centroid_shift"] > clean["centroid_shift"]
    assert shifted["psi_dims_over"] > clean["psi_dims_over"]


def test_cli_green_on_clean_red_on_shifted(tmp_path):
    p = tmp_path / "corpus.json"
    p.write_text(json.dumps(generate(7)))
    clean = _cli(str(p), "drift_clean")
    assert clean.returncode == 0, clean.stdout + clean.stderr
    assert "DRIFT GREEN" in clean.stdout
    bad = _cli(str(p), "drift_shifted")
    assert bad.returncode == 1, bad.stdout + bad.stderr
    assert "DRIFT RED" in bad.stdout


def test_empty_sample_is_an_error(tmp_path):
    corpus = generate(7)
    corpus["drift_clean"] = []
    p = tmp_path / "corpus.json"
    p.write_text(json.dumps(corpus))
    assert _cli(str(p), "drift_clean").returncode != 0


def test_psi_symmetric_input_shapes_checked():
    a = np.zeros((5, 4), dtype=np.float32)
    b = np.zeros((5, 3), dtype=np.float32)
    try:
        drift_report(a, b)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
