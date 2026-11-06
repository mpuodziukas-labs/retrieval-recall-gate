import pytest

pytest.importorskip("qdrant_client")

import json
import os
import subprocess
import sys

import numpy as np

import gate
from gen_corpus import generate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _write(tmp_path, corpus, thresholds):
    c, t = tmp_path / "corpus.json", tmp_path / "thresholds.json"
    c.write_text(json.dumps(corpus))
    t.write_text(json.dumps(thresholds))
    return str(c), str(t)


def _cli(script, *args):
    return subprocess.run(
        [sys.executable, os.path.join(ROOT, script), *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )


def _thresholds():
    with open(os.path.join(ROOT, "thresholds.json")) as f:
        return json.load(f)


def test_gate_green_on_clean_corpus(tmp_path):
    c, t = _write(tmp_path, generate(7), _thresholds())
    r = _cli("gate.py", "--corpus", c, "--thresholds", t)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "GATE GREEN" in r.stdout
    assert "%" not in r.stdout


def test_gate_red_when_floor_unreachable(tmp_path):
    th = dict(_thresholds(), min_recall=1.0, min_mrr=1.0)
    corpus = generate(7)
    corpus["queries"][0]["gold"] = [0]  # wrong gold for one query
    corpus["queries"][0]["text"] = "zzzz qqqq"
    c, t = _write(tmp_path, corpus, th)
    r = _cli("gate.py", "--corpus", c, "--thresholds", t)
    assert r.returncode == 1, r.stdout
    assert "GATE RED" in r.stdout


def test_gate_red_on_wrong_gold(tmp_path):
    corpus = generate(7)
    n = len(corpus["docs"])
    for q in corpus["queries"]:
        q["gold"] = [(g + 37) % n for g in q["gold"]]
    c, t = _write(tmp_path, corpus, _thresholds())
    assert _cli("gate.py", "--corpus", c, "--thresholds", t).returncode == 1


def test_gate_refuses_empty_queries(tmp_path):
    corpus = generate(7)
    corpus["queries"] = []
    c, t = _write(tmp_path, corpus, _thresholds())
    r = _cli("gate.py", "--corpus", c, "--thresholds", t)
    assert r.returncode == 1


def test_run_gate_accepts_any_embedder():
    def fake(text):
        v = np.zeros(8, dtype=np.float32)
        v[sum(map(ord, text)) % 8] = 1.0
        return v

    res = gate.run_gate(fake, generate(7), _thresholds())
    assert res["n_queries"] > 0
    assert "parity_ok" in res
