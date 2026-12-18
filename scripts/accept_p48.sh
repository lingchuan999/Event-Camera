#!/usr/bin/env bash
# Phase 4.8 I: same-version formal acceptance on Jetson.
#
# Wraps the task-card template with pre-checks, stage resume, failure recording and
# process reclamation. Historical results are never overwritten: every invocation creates
# a new timestamped directory under results/phase4_8/.
#
# Stages (each can be skipped individually with --skip):
#   unit        make test
#   integration python3 tests/integration.py
#   regression  bash scripts/regression_test.sh
#   a1          A1 online-vs-replay frame equivalence (2329 frames, 0 diff)
#   blind       frozen independent blind set (Phase 4.8 D) — records BLOCKED when unavailable
#   short       60 s unlimited
#   source      3 x 300 s source-paced (each judged separately, never averaged)
#   long30m     1800 s unlimited
#   long2h      7200 s unlimited
#
# Usage:
#   scripts/accept_p48.sh --help
#   scripts/accept_p48.sh --dry-run
#   scripts/accept_p48.sh --skip long2h
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

DRY_RUN=0
SKIP=""
ONLY=""
KEEP_PROCS=0

usage() {
    cat <<'EOF'
scripts/accept_p48.sh — Phase 4.8 same-version formal acceptance (run on Jetson)

Options:
  --help            Show this help and exit.
  --dry-run         Print the planned stages and commands without running anything.
  --skip <stages>   Comma-separated stages to skip
                    (unit,integration,regression,a1,blind,short,source,long30m,long2h).
  --only <stages>   Comma-separated stages to run exclusively.
  --keep-procs      Do not reclaim stray soak/llama-server processes on exit.

Exit codes:
  0  every executed stage passed
  1  at least one stage failed
  2  pre-check failed (version mismatch, board busy, missing inputs)
  3  invalid arguments

Notes:
  * Stages are serial. No deployment, compilation or other GPU work may run during a stage.
  * A failing stage is recorded and the run continues with the remaining independent stages;
    the overall exit code is non-zero.
  * Historical result directories are never overwritten.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --skip) SKIP="${2:-}"; shift 2 ;;
        --only) ONLY="${2:-}"; shift 2 ;;
        --keep-procs) KEEP_PROCS=1; shift ;;
        *) echo "[ERROR] unknown argument: $1" >&2; usage >&2; exit 3 ;;
    esac
done

ALL_STAGES=(unit integration regression a1 blind short source long30m long2h)

stage_wanted() {
    local s="$1"
    if [[ -n "$ONLY" ]]; then
        [[ ",$ONLY," == *",$s,"* ]] && return 0 || return 1
    fi
    if [[ -n "$SKIP" ]]; then
        [[ ",$SKIP," == *",$s,"* ]] && return 1 || return 0
    fi
    return 0
}

# ---------------------------------------------------------------------------
# Pre-checks
# ---------------------------------------------------------------------------
if [[ ! -f deploy_manifest.json ]]; then
    echo "[PRECHECK FAIL] deploy_manifest.json missing; deploy first" >&2
    exit 2
fi
SHA="$(python3 -c 'import json; print(json.load(open("deploy_manifest.json"))["git_commit"])')"
DIRTY="$(python3 -c 'import json; print(json.load(open("deploy_manifest.json")).get("git_dirty"))')"
if [[ -z "$SHA" || ${#SHA} -ne 40 ]]; then
    echo "[PRECHECK FAIL] deploy_manifest git_commit is not a full 40-hex SHA: '$SHA'" >&2
    exit 2
fi
if [[ "$DIRTY" == "True" || "$DIRTY" == "true" ]]; then
    echo "[PRECHECK FAIL] deploy_manifest reports a dirty tree; freeze a clean commit first" >&2
    exit 2
fi

# Match only real worker processes, never this script's own shell or pgrep itself.
BUSY="$(pgrep -x event_sim 2>/dev/null || true; pgrep -x llama-server 2>/dev/null || true; pgrep -x soak.py 2>/dev/null || true)"
BUSY="$(printf '%s' "$BUSY" | tr '\n' ' ' | sed 's/ *$//')"
if [[ -n "$BUSY" ]]; then
    echo "[PRECHECK FAIL] board is busy; running PIDs: $BUSY" >&2
    exit 2
fi

IMG_DIR="/home/jetson/datasets/derived/real_person_720p/img1"
if [[ ! -d "$IMG_DIR" ]]; then
    echo "[PRECHECK FAIL] playback source missing: $IMG_DIR" >&2
    exit 2
fi

OUT="results/phase4_8/$(date +%Y%m%d_%H%M%S)_${SHA:0:7}"
if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "=== Phase 4.8 I acceptance (DRY RUN — nothing is created or executed) ==="
    echo "candidate SHA : $SHA"
    echo "planned out   : $OUT"
    for st in "${ALL_STAGES[@]}"; do
        if stage_wanted "$st"; then echo "  would run: $st"; else echo "  would skip: $st"; fi
    done
    exit 0
fi
mkdir -p results/phase4_8
if [[ -e "$OUT" ]]; then
    echo "[PRECHECK FAIL] output directory already exists: $OUT" >&2
    exit 2
fi
mkdir -p "$OUT"
STAGE_LOG="$OUT/stage_results.jsonl"
: > "$STAGE_LOG"

echo "=== Phase 4.8 I acceptance ==="
echo "candidate SHA : $SHA"
echo "output dir    : $OUT"
echo "stages        : ${ALL_STAGES[*]}"

cleanup() {
    if [[ "$KEEP_PROCS" -eq 0 ]]; then
        pkill -f 'scripts/soak.py' 2>/dev/null || true
        pkill -f 'build/event_sim' 2>/dev/null || true
        pkill -f 'llama-server' 2>/dev/null || true
        sleep 1
    fi
}
trap cleanup EXIT

FAILED=0

record() {
    # record <stage> <status> <detail>
    python3 - "$STAGE_LOG" "$1" "$2" "$3" <<'PY'
import json, sys, datetime
path, stage, status, detail = sys.argv[1:5]
rec = {"ts_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
       "stage": stage, "status": status, "detail": detail[:2000]}
with open(path, "a", encoding="utf-8") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(f"[I] {stage:12s} {status:10s} {detail[:160]}")
PY
}

run_stage() {
    # run_stage <stage> <command...>
    local stage="$1"; shift
    if ! stage_wanted "$stage"; then
        record "$stage" "NOT_RUN" "skipped by --skip/--only"
        return 0
    fi
    if [[ "$DRY_RUN" -eq 1 ]]; then
        record "$stage" "DRY_RUN" "planned: $*"
        return 0
    fi
    echo "--- stage: $stage ---"
    local log="$OUT/${stage}.log"
    local start end rc
    start="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    "$@" > "$log" 2>&1
    rc=$?
    end="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    if [[ $rc -eq 0 ]]; then
        record "$stage" "PASS" "rc=0 start=$start end=$end log=${log#$OUT/}"
    else
        FAILED=$((FAILED + 1))
        record "$stage" "FAIL" "rc=$rc start=$start end=$end log=${log#$OUT/} tail=$(tail -3 "$log" | tr '\n' ' ')"
    fi
    return 0
}

SRC=(--img-dir "$IMG_DIR" --source-fps 30 --loop --loop-reset-state 1
     --width 1280 --height 720 --engine models/yolo11n_fp16.engine
     --trigger-pct 0.5 --web-clients 1)

run_soak() {
    # run_soak <seconds> <pace> <subdir>
    local seconds="$1" pace="$2" sub="$3"
    local extra=()
    [[ "$pace" == "source" ]] && extra+=(--pace-trace-csv "$OUT/$sub/pace_trace.csv")
    python3 scripts/soak.py --seconds "$seconds" --pace "$pace" "${SRC[@]}" \
        --out-dir "$OUT/$sub" "${extra[@]}"
}

stage_soak() {
    # stage_soak <stage> <seconds> <pace> <subdir>
    local stage="$1" seconds="$2" pace="$3" sub="$4"
    if ! stage_wanted "$stage"; then
        record "$stage" "NOT_RUN" "skipped by --skip/--only"
        return 0
    fi
    echo "--- stage: $stage ($seconds s, pace=$pace) ---"
    local log="$OUT/${stage}_${sub}.log"
    local start end rc
    start="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    run_soak "$seconds" "$pace" "$sub" > "$log" 2>&1
    rc=$?
    end="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    if [[ $rc -eq 0 ]]; then
        record "$stage" "PASS" "rc=0 start=$start end=$end sub=$sub log=${log#$OUT/}"
    else
        FAILED=$((FAILED + 1))
        record "$stage" "FAIL" "rc=$rc start=$start end=$end sub=$sub log=${log#$OUT/} tail=$(tail -3 "$log" | tr '\n' ' ')"
    fi
    return 0
}

run_stage unit        bash -c 'make test'
run_stage integration bash -c 'python3 tests/integration.py'
run_stage regression  bash -c 'bash scripts/regression_test.sh'
run_stage a1          python3 benchmarks/verify_p47_a1_equivalence.py --out-dir "$OUT/a1"

# Blind set: Phase 4.8 D is BLOCKED on dataset supply. Record the blocker, never fake a pass.
if stage_wanted blind; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
        record blind "DRY_RUN" "planned: frozen independent blind set (Phase 4.8 D)"
    else
        record blind "BLOCKED" "Phase 4.8 D independent blind set not satisfiable: only 30 independent events available (need >=100), 0 warn-class samples, no independent human review. See docs/phase4-8-dataset-spec.md. Performance acceptance continues."
    fi
fi

stage_soak short   60   unlimited short_60s
for r in 1 2 3; do
    stage_soak "source_rep$r" 300 source "source_rep$r"
done
stage_soak long30m 1800 unlimited long_30m
stage_soak long2h  7200 unlimited long_2h

python3 - "$OUT" "$SHA" "$STAGE_LOG" "$FAILED" <<'PY'
import json, sys, hashlib, datetime
from pathlib import Path
out, sha, stage_log, failed = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
stages = [json.loads(l) for l in stage_log.read_text(encoding="utf-8").splitlines() if l.strip()]
doc = {
    "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "candidate_sha": sha,
    "out_dir": str(out),
    "stages": stages,
    "stage_count": len(stages),
    "failed_count": failed,
    "note": "each stage judged independently; source-paced rounds are never averaged",
}
(out / "acceptance_run.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"[I] summary -> {out / 'acceptance_run.json'}")
PY

if [[ "$FAILED" -ne 0 ]]; then
    echo "[I] FAIL: $FAILED stage(s) failed" >&2
    exit 1
fi
echo "[I] PASS: all executed stages passed"
exit 0
