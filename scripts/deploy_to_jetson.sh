#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
remote="${1:-jetson}"
# Generate deploy_manifest.json (real Git SHA + hashes) so Git-less Jetson soak runs
# record the exact commit without guessing.
python3 - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
from runtime_config import write_deploy_manifest
write_deploy_manifest(Path("."))
PY
# Only source, config templates, and test files. Never sync weights, archives, credentials, or local build output.
tar --exclude='__pycache__' --exclude='tools/p50r2_evtest/out' -cf - \
    Makefile README.md ROADMAP.md deploy_manifest.json \
    src/*.cpp src/*.h src/*.cu src/*.py src/*.html \
    netcam/*.py netcam/web/*.html netcam/web/*.js \
    config/camera.env.example config/focused_objects.json \
    scripts/*.sh scripts/*.py scripts/*.service \
    tests/*.cpp tests/*.py benchmarks/*.py \
    tools/*.py tools/*.json tools/*.sh tools/p50r2_evtest |
    ssh "$remote" 'mkdir -p ~/EventCamera && cd ~/EventCamera && tar xmf -'
ssh "$remote" 'cd ~/EventCamera && make -j2 TARGET=build/event_sim.next && make test &&
    ./build/event_sim.next --source synth --cuda --benchmark 100 --port 0 &&
    mv build/event_sim.next build/event_sim'
