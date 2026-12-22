#!/bin/bash
set -eu
ts=(/usr/bin/tailscale --socket="$XDG_RUNTIME_DIR/ec-edge.sock")
until "${ts[@]}" status --json | python3 -c 'import json,sys;d=json.load(sys.stdin);sys.exit(d["BackendState"]!="Running")'; do sleep 8; done
exec "${ts[@]}" funnel --https=443 http://127.0.0.1:19440
