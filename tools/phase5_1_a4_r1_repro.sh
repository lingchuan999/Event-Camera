#!/usr/bin/env bash
# Phase 5.1-A4-R1 reproduction / acceptance script.
# Run from the repository root. No network changes, no deploy, no GitHub push.
set -u
PY=.venv-r3/bin/python
OUT=results/phase5_1_a4_r1
mkdir -p "$OUT"

echo '== fixed R1 regression set =='
$PY -B -W error::ResourceWarning -m unittest tests.test_phase5_1_a4_r1 -v | tee "$OUT/r1_tests_after.log"

echo '== baseline A3/A4 regression set =='
$PY -B -W error::ResourceWarning -m unittest \
  tests.test_phase5_1_a4_objects tests.test_phase5_1_a4_worker \
  tests.test_phase5_1_a3_integration tests.test_phase5_1_a3_page_timing \
  tests.test_phase5_1_a3_usb_seq | tee "$OUT/baseline_after.log"
git checkout -- results/phase5_1_a3/retest_final/page_timing.json

echo '== C++ memory IPC test =='
g++ -O2 -std=c++17 -Wall -Wextra -pthread -Isrc tests/test_object_ipc.cpp -o build/test_object_ipc
./build/test_object_ipc

echo '== real Qwen A/B/C probe (requires a running llama-server) =='
if [ -n "${EC_R1_VLM_URL:-}" ]; then
  $PY tools/phase5_1_a4_r1_abc_infer.py --vlm-url "$EC_R1_VLM_URL" \
    --ssh-host "${EC_R1_SSH_HOST:-}" | tee "$OUT/real_model_abc_infer.log"
  $PY tools/phase5_1_a4_eval.py \
    --manifest "$OUT/dataset_manifest.json" \
    --abc-predictions A="$OUT/abc_A_predictions.json" \
    --abc-predictions B="$OUT/abc_B_predictions.json" \
    --abc-predictions C="$OUT/abc_C_predictions.json" \
    --vlm-url "$EC_R1_VLM_URL" --out "$OUT/eval_status.json" || true
else
  echo 'EC_R1_VLM_URL is unset: real-model probe SKIPPED (BLOCKED, not passed)'
fi
