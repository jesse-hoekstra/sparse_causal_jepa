#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 3 ]; then
  echo "usage: $0 DATA_DIR RUNS_DIR EVALUATION_DIR" >&2
  exit 2
fi
DATA=$1 ROOT=$2 OUT=$3
CODE_DIR=$(cd "$(dirname "$0")/../.." && pwd)
PYTHON=${PYTHON:-$CODE_DIR/.venv/bin/python}
export PYTHONPATH="$CODE_DIR:$CODE_DIR/src"
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
cd "$CODE_DIR"
mkdir -p "$OUT"
PKG=diagnostics.vision_dimer
log "start on $(hostname)"

log "simulator identity check (validation regenerated in memory)"
"$PYTHON" -m $PKG.data --data-dir "$DATA" --verify validation | tee "$OUT/regen-check.json"
log "test split (generated once; verified by hash if present)"
"$PYTHON" -m $PKG.data --data-dir "$DATA" --include-test | tee "$OUT/test-split-manifest.json"
cp "$DATA/manifest.json" "$OUT/data-manifest-with-test.json"

for s in 0 1 2 3 4; do
  for arm in dense baseline full; do
    if [ "$arm" = dense ]; then ck=$ROOT/seed$s/adapt/final.pt; else ck=$ROOT/seed$s/sparse-500k/$arm/final.pt; fi
    "$PYTHON" -m $PKG.train evaluate --checkpoint "$ck" --data-dir "$DATA" \
      --output "$OUT/test-seed$s-$arm.json" --split test > /dev/null
    "$PYTHON" -m $PKG.analysis figure-data --checkpoint "$ck" --data-dir "$DATA" \
      --stored "$OUT/test-seed$s-$arm.json" --output "$OUT/figdata-seed$s-$arm.json" > /dev/null
    log "scored seed $s $arm"
  done
done

test_runs=() validation_runs=()
for s in 0 1 2 3 4; do
  for arm in baseline full; do
    test_runs+=(--run "$s:$arm:$OUT/test-seed$s-$arm.json")
    validation_runs+=(--run "$s:$arm:$ROOT/seed$s/sparse-500k/$arm/final.json")
  done
done
"$PYTHON" -m $PKG.summarize "${test_runs[@]}" --output "$OUT/summary-test.json" \
  --reference "$DATA" --split test > /dev/null
"$PYTHON" -m $PKG.summarize "${validation_runs[@]}" --output "$OUT/summary-validation.json" \
  --reference "$DATA" --split validation > /dev/null
"$PYTHON" -m $PKG.analysis charts --data-dir "$DATA" --root "$ROOT" \
  --output "$OUT/chart-check.json" > "$OUT/chart-check.log"
"$PYTHON" -m $PKG.analysis code-invariance --data-dir "$DATA" --root "$ROOT" \
  --output "$OUT/code-invariance.json" > /dev/null
"$PYTHON" -m $PKG.analysis curves --root "$ROOT" --output "$OUT/validation_curves.json" > /dev/null
log "summaries and analyses written"

log "downstream queries on the test contexts"
"$PYTHON" -m $PKG.downstream --data-dir "$DATA" --root "$ROOT" --sub sparse-500k --split test \
  --stored-dir "$OUT" --output "$OUT/downstream" > "$OUT/downstream.log" 2>&1

"$PYTHON" -m $PKG.paper_figures --evaluation "$OUT" --curves "$OUT/validation_curves.json" \
  --output-dir "$OUT/paper" > "$OUT/paper.log"
"$PYTHON" -m $PKG.paper_downstream --downstream "$OUT/downstream" --output-dir "$OUT/paper" \
  >> "$OUT/paper.log"
log "comparing pulse readouts on validation"
"$PYTHON" -m $PKG.downstream --data-dir "$DATA" --root "$ROOT" --split validation \
  --output "$OUT/downstream-validation" > "$OUT/downstream-validation.log" 2>&1
"$PYTHON" -m $PKG.paper_downstream --downstream "$OUT/downstream-validation" --split validation \
  --output-dir "$OUT/paper" >> "$OUT/paper.log"
(cd "$OUT" && sha256sum ./*.json downstream/*.json downstream-validation/*.json > SHA256SUMS)
log "final evaluation complete"
