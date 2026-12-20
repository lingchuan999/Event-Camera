#!/usr/bin/env bash
# Phase 5.1-A4-R2 reproduction. No GitHub push, no formal deployment.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv-r3/bin/python
COMMON=(-B -W error::ResourceWarning -m unittest)
OUT=results/phase5_1_a4_r2
mkdir -p "$OUT"

echo "== R2 failing-before cases are preserved in $OUT/r2_tests_before.log =="
echo "== R2 regression after fix =="
if [[ -n "${EC_R2_VLM_URL:-}" ]]; then
  EC_R2_VLM_URL="$EC_R2_VLM_URL" "$PY" "${COMMON[@]}" tests.test_phase5_1_a4_r2 -v \
    | tee "$OUT/r2_tests_after.log"
else
  "$PY" "${COMMON[@]}" tests.test_phase5_1_a4_r2 -v \
    | tee "$OUT/r2_tests_after_offline.log"
  echo "EC_R2_VLM_URL unset: real Qwen test skipped, not substituted."
fi

echo "== A3/A4 baseline =="
"$PY" "${COMMON[@]}" \
  tests.test_phase5_1_a4_objects tests.test_phase5_1_a4_worker \
  tests.test_phase5_1_a3_integration tests.test_phase5_1_a3_page_timing \
  tests.test_phase5_1_a3_usb_seq | tee "$OUT/baseline_after.log"
git checkout -- results/phase5_1_a3/retest_final/page_timing.json 2>/dev/null || true

echo "== Full suite =="
if [[ -n "${EC_R2_VLM_URL:-}" ]]; then
  EC_R2_VLM_URL="$EC_R2_VLM_URL" "$PY" "${COMMON[@]}" discover -s tests -v \
    | tee "$OUT/all_tests_after.log"
else
  "$PY" "${COMMON[@]}" discover -s tests -v | tee "$OUT/all_tests_after_offline.log"
fi
git checkout -- results/phase5_1_a3/retest_final/page_timing.json 2>/dev/null || true

if [[ -n "${EC_R2_VLM_URL:-}" ]]; then
  echo "== Real Qwen static audit regression =="
  "$PY" tools/phase5_1_a4_r2_eval.py --vlm-url "$EC_R2_VLM_URL" \
    --conditions neutral,packet,mid,small,small_nohint \
    --out-dir "$OUT/qwen_audit" | tee "$OUT/qwen_audit.log"
  echo "== Real Qwen A/B/C (separate) =="
  "$PY" tools/phase5_1_a4_r2_eval.py --vlm-url "$EC_R2_VLM_URL" \
    --conditions A,B,C --out-dir "$OUT/qwen_abc" | tee "$OUT/qwen_abc.log"
fi

echo "== Whitespace =="
git diff --check
echo "R2 reproduction complete."
