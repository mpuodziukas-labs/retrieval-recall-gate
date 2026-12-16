#!/bin/bash
# Planted-failure demo for the README first screen: runs on a scratch copy or a temp file,
# never edits the tree. Expected exit code: 1.
python3 -B gen_corpus.py --seed 7 --out "${TMPDIR:-/tmp}/rrg-corpus.json" && python3 -B drift.py --corpus "${TMPDIR:-/tmp}/rrg-corpus.json" --baseline drift_baseline --new drift_shifted --thresholds thresholds.json
