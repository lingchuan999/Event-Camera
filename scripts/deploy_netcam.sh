#!/usr/bin/env bash
# Phase 5.0 deployment to the Jetson.
#
# Scope: syncs source, builds, runs tests, installs the user-managed service.
# It does NOT touch the network, the firewall, Tailscale or any router setting, and it
# does NOT enable the systemd unit unless --enable is passed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

remote="${1:-jetson}"
enable=0
for arg in "${@:2}"; do
    [[ "$arg" == "--enable" ]] && enable=1
done

echo "==> target: $remote (enable=$enable)"

# Record the real Git SHA and file hashes so a Git-less Jetson still knows what it runs.
python3 - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
from runtime_config import write_deploy_manifest
write_deploy_manifest(Path("."))
PY

echo "==> syncing source (no weights, no logs, no build output, no credentials)"
tar --exclude='__pycache__' --exclude='tools/p50r2_evtest/out' -cf - \
    Makefile README.md ROADMAP.md deploy_manifest.json \
    src/*.cpp src/*.h src/*.cu src/*.py src/*.html \
    scripts/*.sh scripts/*.py scripts/*.service \
    netcam/*.py netcam/web/*.html netcam/web/*.js \
    config/camera.env.example config/focused_objects.json \
    tests/*.cpp tests/*.py benchmarks/*.py \
    tools/*.py tools/*.json tools/*.sh tools/p50r2_evtest \
    | ssh "$remote" 'mkdir -p ~/EventCamera && cd ~/EventCamera && tar xmf -'

echo "==> backing up the currently deployed binary"
ssh "$remote" 'cd ~/EventCamera && mkdir -p build && \
    if [ -f build/event_sim ]; then cp -a build/event_sim build/event_sim.prev_netcam; fi'

echo "==> building and testing on the Jetson"
ssh "$remote" 'cd ~/EventCamera && make -j2 TARGET=build/event_sim.next && make test &&
    ./build/event_sim.next --source synth --cuda --benchmark 100 --port 0 &&
    mv build/event_sim.next build/event_sim && echo BUILD_OK'

echo "==> installing config templates (never overwrites an existing camera.env or users.json)"
ssh "$remote" 'cd ~/EventCamera && mkdir -p config logs &&
    if [ ! -f config/camera.env ]; then
        cp config/camera.env.example config/camera.env
        chmod 600 config/camera.env
        echo "created config/camera.env (EDIT IT: set EVENT_CAMERA_URL)"
    else
        echo "kept existing config/camera.env"
    fi'

if [[ "$enable" == "1" ]]; then
    echo "==> installing and enabling the user service"
    ssh "$remote" 'mkdir -p ~/.config/systemd/user &&
        cp ~/EventCamera/scripts/netcam.service ~/.config/systemd/user/netcam.service &&
        systemctl --user daemon-reload &&
        systemctl --user enable --now netcam.service &&
        systemctl --user --no-pager status netcam.service | head -20'
    echo "NOTE: for start-at-boot without an interactive login, linger must be enabled:"
    echo "      sudo loginctl enable-linger \$USER   (run this yourself on the Jetson)"
else
    echo "==> service NOT enabled (pass --enable to install and start it)"
fi

echo "==> done"
