PYTHON ?= python3

# Use the interpreter as-is when it already has the pinned stack; otherwise build a venv from the
# hash-pinned requirements.txt. The venv lives outside the tree, keyed by the requirements hash, so
# fresh clones reuse it. Installing is the only step that needs a network; test, mutants and regen do not.
HAVE := $(shell $(PYTHON) -c "import numpy, qdrant_client, pytest" 2>/dev/null && echo yes)
REQ_KEY := $(shell $(PYTHON) -c "import hashlib; print(hashlib.sha256(open('requirements.txt','rb').read()).hexdigest()[:12])")
VENV ?= $(or $(TMPDIR),/tmp)/retrieval-recall-gate-venv-$(REQ_KEY)

ifeq ($(HAVE),yes)
PY := $(PYTHON)
else
PY := $(VENV)/bin/python
endif

.PHONY: deps test mutants regen

deps:
ifneq ($(HAVE),yes)
	@test -f $(VENV)/.ok || { $(PYTHON) -m venv $(VENV) && $(VENV)/bin/pip install --quiet --require-hashes -r requirements.txt && touch $(VENV)/.ok; }
endif

# Unit tests, then the end-to-end verify (corpus, recall gate, clean drift, planted drift must be RED).
test: deps
	$(PY) -m pytest -q
	PYTHON=$(PY) bash scripts/verify.sh

# Plant defects in temp copies of the tree; each must turn the gate RED, the clean control must stay GREEN.
mutants: deps
	PYTHON=$(PY) bash scripts/verify.sh --selftest

# Rebuild the README results block from the code (seed 7).
regen: deps
	$(PY) scripts/regen.py
