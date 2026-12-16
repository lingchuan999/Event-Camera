#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
remote="${1:-jetson}"
# Only source and test files. Never sync weights, archives, or local build output.
tar cf - Makefile README.md ROADMAP.md src/*.cpp src/*.h src/*.cu src/*.py src/*.html \
    scripts/*.sh scripts/*.py scripts/*.service tests/*.cpp tests/*.py benchmarks/*.py |
    ssh "$remote" 'mkdir -p ~/EventCamera && cd ~/EventCamera && tar xmf -'
ssh "$remote" 'cd ~/EventCamera && make -j2 TARGET=build/event_sim.next && make test &&
    ./build/event_sim.next --source synth --cuda --benchmark 100 --port 0 &&
    mv build/event_sim.next build/event_sim'
