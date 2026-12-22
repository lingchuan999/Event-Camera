#!/bin/bash
set -eu
ts=("$HOME/.local/share/eventcamera/remote/tailscale" --socket="$XDG_RUNTIME_DIR/ec-private.sock")
until "${ts[@]}" status --json 2>/dev/null | python3 -c 'import json,sys;sys.exit(json.load(sys.stdin)["BackendState"]!="Running")' 2>/dev/null; do
  sleep 10
done
exec "${ts[@]}" serve --https=443 http://127.0.0.1:18444
