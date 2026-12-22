#!/usr/bin/env bash
# Phase 5.1-A4-R3 reproduction. Local commits only; no push, no deployment change.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY=.venv-r3/bin/python
COMMON=(-B -W error::ResourceWarning -m unittest)
OUT=results/phase5_1_a4_r3
mkdir -p "$OUT/repro"

rc=0
echo "== R3 failing-before log is preserved at $OUT/repro/r3_tests_before.log =="
echo "== R3 regression after fix =="
"$PY" "${COMMON[@]}" tests.test_phase5_1_a4_r3 tests.test_phase5_1_a4_r3_tools -v \
  > "$OUT/repro/r3_tests_after.log" 2>&1 || rc=1
tail -4 "$OUT/repro/r3_tests_after.log"

echo "== A4/R3 core regression =="
"$PY" "${COMMON[@]}" \
  tests.test_phase5_1_a4_objects tests.test_phase5_1_a4_worker \
  tests.test_phase5_1_a4_r1 tests.test_phase5_1_a4_r2 \
  tests.test_phase5_1_a4_r3 tests.test_phase5_1_a4_r3_tools -v \
  > "$OUT/repro/a4_tests_after_impl.log" 2>&1 || rc=1
tail -4 "$OUT/repro/a4_tests_after_impl.log"

echo "== Full suite =="
"$PY" "${COMMON[@]}" discover -s tests -v \
  > "$OUT/all_tests_after.log" 2>&1 || rc=1
tail -4 "$OUT/all_tests_after.log"
# A3 page-timing test writes this tracked artifact; restore to committed value.
git checkout -- results/phase5_1_a3/retest_final/page_timing.json 2>/dev/null || true

echo "== Prepared acceptance-tool offline self-test =="
"$PY" tools/phase5_1_a4_r3_object_acceptance.py selftest \
  > "$OUT/repro/tool_selftest.log" 2>&1 || rc=1
tail -2 "$OUT/repro/tool_selftest.log"

if [[ -n "${EC_R3_VLM_URL:-}" ]]; then
  echo "== Real Qwen automatic review and R2 erratum =="
  "$PY" tools/phase5_1_a4_r3_eval.py --vlm-url "$EC_R3_VLM_URL" \
    --out-dir "$OUT/auto_review" > "$OUT/auto_review.log" 2>&1 || rc=1

  echo "== Real Qwen context probe (repeat with -c 1024 and -c 4096 servers) =="
  ctx_label="${EC_R3_CTX_LABEL:-ctx4096}"
  "$PY" tools/phase5_1_a4_r3_context_compare.py --vlm-url "$EC_R3_VLM_URL" \
    --label "$ctx_label" --out-dir "$OUT/context_compare" \
    > "$OUT/context_${ctx_label}.log" 2>&1 || rc=1
else
  echo "EC_R3_VLM_URL unset: real-Qwen probes are NOT re-run; existing raw records are kept."
fi

echo "== Whitespace =="
git diff --check || rc=1
echo "R3 reproduction complete (rc=$rc)."
exit "$rc"
