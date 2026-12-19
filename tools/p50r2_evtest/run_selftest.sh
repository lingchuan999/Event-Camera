#!/usr/bin/env bash
# evtest 一键本地自测入口。
#
# 只在 flash/ 目录内写入，只读项目证据，不联网、不碰真实相机、不写项目仓库。
# 全部为合成/模拟数据自测，不得计为实机验收结果。
#
# 等价于：
#   python3 -m evtest selftest --out <OUT>
# 产物：out/selftest_result.json（汇总）、out/fixtures_result.json、
#       out/p50_fixtures_result.json、out/faults_result.json
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

PY="${PYTHON:-python3}"
OUT="${1:-$HERE/out}"

echo "== evtest 自测 =="
echo "工作目录: $HERE"
echo "输出目录: $OUT"
echo "Python:   $($PY -V 2>&1)"
echo

$PY -m evtest selftest --out "$OUT"
RC=$?

echo
if [ "$RC" -eq 0 ]; then
  echo "SELFTEST_OK=true"
  exit 0
fi
echo "SELFTEST_OK=false"
exit 1
