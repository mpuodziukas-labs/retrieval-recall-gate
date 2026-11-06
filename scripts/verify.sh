#!/usr/bin/env bash
# verify.sh: run the retrieval gate and the drift oracle, print one verdict line.
#   bash scripts/verify.sh              checks on clean data, one GREEN or RED line
#   bash scripts/verify.sh --selftest   plant defects in temp copies; each must go RED
# Set PYTHON to pick the interpreter (default: python3).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3}"

LOG=""
PASS=0
TOTAL=0
FAILED=""

# run_check <label> <wanted exit> <verdict marker> <cmd...>
# A check passes only if the exit code matches AND the command printed its own
# verdict line (the marker), so a crash never counts as a pass or as a RED.
run_check() {
  local label="$1" want="$2" marker="$3" rc=0 out note=""
  shift 3
  TOTAL=$((TOTAL + 1))
  out="$("$@" 2>&1)" || rc=$?
  printf '## %s (exit %s)\n%s\n' "$label" "$rc" "$out" >>"$LOG"
  if ! grep -qF -- "$marker" <<<"$out"; then
    note=" [no verdict line]"
  fi
  if [ "$rc" -eq "$want" ] && [ -z "$note" ]; then
    PASS=$((PASS + 1))
  else
    FAILED="$FAILED; $label$note (exit $rc, wanted $want)"
  fi
}

# verify <root>: returns 0 and prints one GREEN line, or returns 1 and prints RED plus the log.
verify() {
  local root="$1" work corpus th
  work="$root/build/verify"
  mkdir -p "$work"
  LOG="$work/log.txt"
  : >"$LOG"
  PASS=0
  TOTAL=0
  FAILED=""
  corpus="$work/corpus.json"
  th="$root/thresholds.json"

  run_check "generate corpus" 0 "corpus seed=7" \
    "$PY" "$root/gen_corpus.py" --seed 7 --out "$corpus"
  run_check "gate on clean corpus" 0 "GATE " \
    "$PY" "$root/gate.py" --corpus "$corpus" --thresholds "$th"
  run_check "drift on clean resample" 0 "DRIFT " \
    "$PY" "$root/drift.py" --corpus "$corpus" --baseline drift_baseline --new drift_clean --thresholds "$th"
  run_check "drift on planted shift is RED" 1 "DRIFT " \
    "$PY" "$root/drift.py" --corpus "$corpus" --baseline drift_baseline --new drift_shifted --thresholds "$th"

  if [ "$PASS" -eq "$TOTAL" ] && [ "$TOTAL" -gt 0 ]; then
    echo "verify GREEN $PASS/$TOTAL checks (corpus, recall gate, drift clean, drift planted RED)"
    return 0
  fi
  echo "verify RED $PASS/$TOTAL checks passed${FAILED}"
  cat "$LOG"
  return 1
}

copy_tree() {
  local dest="$1"
  (cd "$ROOT" && tar --exclude=.venv --exclude=build --exclude=.git \
    --exclude=__pycache__ --exclude=.pytest_cache -cf - .) | (cd "$dest" && tar -xf -)
}

SELF_OK=0
SELF_TOTAL=0

# plant_case <name> <file> <sed expr> <failure fragment that must appear in the RED output>
plant_case() {
  local name="$1" file="$2" expr="$3" frag="$4" dir out rc=0
  dir="$ROOT/build/selftest/$name"
  SELF_TOTAL=$((SELF_TOTAL + 1))
  mkdir -p "$dir"
  copy_tree "$dir"
  sed -i.orig "$expr" "$dir/$file"
  if cmp -s "$dir/$file" "$dir/$file.orig"; then
    echo "  [FAIL] $name: plant left $file unchanged"
    return 0
  fi
  out="$(bash "$dir/scripts/verify.sh" 2>&1)" || rc=$?
  if [ "$rc" -eq 1 ] && grep -qF -- "$frag" <<<"$out" && ! grep -qF "no verdict line" <<<"$out"; then
    SELF_OK=$((SELF_OK + 1))
    echo "  [RED ok] $name"
  else
    echo "  [FAIL] $name: not caught as expected (exit $rc)"
  fi
}

control_case() {
  local dir out rc=0
  dir="$ROOT/build/selftest/control"
  SELF_TOTAL=$((SELF_TOTAL + 1))
  mkdir -p "$dir"
  copy_tree "$dir"
  out="$(bash "$dir/scripts/verify.sh" 2>&1)" || rc=$?
  if [ "$rc" -eq 0 ] && grep -qF "verify GREEN" <<<"$out"; then
    SELF_OK=$((SELF_OK + 1))
    echo "  [GREEN ok] clean control"
  else
    echo "  [FAIL] clean control: expected GREEN (exit $rc)"
  fi
}

selftest() {
  control_case
  plant_case "broken-normalization" embed.py \
    's|vec = vec / norm|vec = vec * 1.0|' \
    "gate on clean corpus (exit 1, wanted 0)"
  plant_case "off-by-one-topk" backends.py \
    's|return order\[:k\]\.tolist()|return order[:k - 1].tolist()|' \
    "gate on clean corpus (exit 1, wanted 0)"
  plant_case "wrong-gold-mapping" gen_corpus.py \
    's|gold = docs_of\[fam\]|gold = docs_of[(fam + 1) % N_FAM]|' \
    "gate on clean corpus (exit 1, wanted 0)"
  plant_case "drift-threshold-disabled" thresholds.json \
    's|"max_centroid_shift": [0-9.]*|"max_centroid_shift": 99|;s|"max_psi_dims_over": [0-9]*|"max_psi_dims_over": 99999|' \
    "drift on planted shift is RED (exit 0, wanted 1)"
  echo "selftest $SELF_OK/$SELF_TOTAL (4 planted defects RED, 1 clean control GREEN)"
  [ "$SELF_OK" -eq "$SELF_TOTAL" ]
}

case "${1:-}" in
  "") verify "$ROOT" ;;
  --selftest) selftest ;;
  *)
    echo "usage: bash scripts/verify.sh [--selftest]" >&2
    exit 2
    ;;
esac
