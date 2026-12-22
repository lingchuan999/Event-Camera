#!/usr/bin/env bash
# Roll back the Phase 5.0 deployment on the Jetson to the previously deployed binary.
#
# This stops the service, restores the backup binary taken by deploy_netcam.sh and leaves
# logs, recordings and evidence untouched. It never deletes data.
set -euo pipefail

remote="${1:-jetson}"

echo "==> target: $remote"
ssh "$remote" 'set -e
cd ~/EventCamera

if systemctl --user is-active --quiet netcam.service 2>/dev/null; then
    echo "stopping netcam.service"
    systemctl --user stop netcam.service
fi

if [ -f build/event_sim.prev_netcam ]; then
    cp -a build/event_sim build/event_sim.rolled_back
    mv build/event_sim.prev_netcam build/event_sim
    echo "restored previous binary (current one kept as build/event_sim.rolled_back)"
else
    echo "no backup binary found (build/event_sim.prev_netcam); nothing to restore" >&2
    exit 1
fi

echo "rollback complete; logs and evidence untouched"
echo "start the previous version manually, e.g.:"
echo "  python3 scripts/run_jetson.py synth"
'
