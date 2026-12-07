"""Rebuild the README results block from the code. Deterministic: seed 7, no clock, no network.

    python3 scripts/regen.py

Runs the real CLIs (the outputs below are their stdout, byte for byte) and one in-process
baseline: a seeded random ranker scored with the same metrics.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from embed import embed  # noqa: E402
from gate import run_gate  # noqa: E402
from metrics import mrr, recall_hits  # noqa: E402

START, END = "<!-- regen:start -->", "<!-- regen:end -->"
SEED = 7


def cli(args):
    p = subprocess.run([sys.executable] + args, capture_output=True, text=True, cwd=ROOT)
    return p.returncode, p.stdout.rstrip("\n")


def block():
    th_path = os.path.join(ROOT, "thresholds.json")
    with tempfile.TemporaryDirectory() as tmp:
        corpus_path = os.path.join(tmp, "corpus.json")
        steps = [
            ("python3 gen_corpus.py --seed 7 --out corpus.json", ["gen_corpus.py", "--seed", str(SEED), "--out", corpus_path], 0),
            ("python3 gate.py --corpus corpus.json --thresholds thresholds.json",
             ["gate.py", "--corpus", corpus_path, "--thresholds", th_path], 0),
            ("python3 drift.py --corpus corpus.json --baseline drift_baseline --new drift_clean --thresholds thresholds.json",
             ["drift.py", "--corpus", corpus_path, "--baseline", "drift_baseline", "--new", "drift_clean", "--thresholds", th_path], 0),
            ("python3 drift.py --corpus corpus.json --baseline drift_baseline --new drift_shifted --thresholds thresholds.json",
             ["drift.py", "--corpus", corpus_path, "--baseline", "drift_baseline", "--new", "drift_shifted", "--thresholds", th_path], 1),
        ]
        out, ok = [], True
        for shown, argv, want in steps:
            rc, text = cli(argv)
            ok = ok and rc == want
            out.append("$ %s   # exit %d\n%s" % (shown, rc, text))
        with open(corpus_path) as f:
            corpus = json.load(f)
    with open(th_path) as f:
        th = json.load(f)

    r = run_gate(embed, corpus, th)
    golds = [set(q["gold"]) for q in corpus["queries"]]
    rng = np.random.default_rng(SEED)
    k, n_docs = th["k"], len(corpus["docs"])
    rand = [rng.permutation(n_docs)[:k].tolist() for _ in golds]
    rh, rt = recall_hits(rand, golds, k)
    table = [
        "| ranker | gold docs in top %d | MRR@%d |" % (k, k),
        "|---|---|---|",
        "| random order (seed %d) | %d/%d | %.4f |" % (SEED, rh, rt, mrr(rand, golds)),
        "| hashing vectorizer, exact numpy cosine | %d/%d | %.4f |" % (r["hits"], r["total"], r["mrr"]),
        "| committed floor in `thresholds.json` | %d/%d | %.4f |" % (r["floor_hits"], r["total"], r["min_mrr"]),
        "| numpy and Qdrant return identical top-%d | %d/%d queries | n/a |" % (k, r["parity"], r["n_queries"]),
    ]
    return "```\n" + "\n\n".join(out) + "\n```\n\n" + "\n".join(table), ok


def main():
    readme = os.path.join(ROOT, "README.md")
    with open(readme) as f:
        text = f.read()
    if text.count(START) != 1 or text.count(END) != 1:
        print("README.md needs exactly one %s and one %s marker" % (START, END), file=sys.stderr)
        return 1
    body, ok = block()
    head, rest = text.split(START)
    tail = rest.split(END)[1]
    with open(readme, "w") as f:
        f.write(head + START + "\n" + body + "\n" + END + tail)
    print(body)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
