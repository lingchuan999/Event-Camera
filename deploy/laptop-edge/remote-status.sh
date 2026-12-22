#!/bin/bash
set -eu
ts=(/usr/bin/tailscale --socket="$XDG_RUNTIME_DIR/ec-edge.sock")
readarray -t info < <("${ts[@]}" status --json | python3 -c 'import json,sys;d=json.load(sys.stdin);print(d["BackendState"]);print(d.get("AuthURL",""));print((d.get("Self",{}).get("DNSName") or "").rstrip("."))')
if [[ ${info[0]} != Running ]]; then
  echo "请用浏览器授权笔记本 eventcamera-web"
  if [[ -n ${info[1]} ]];then echo "${info[1]}"; else "${ts[@]}" up --hostname=eventcamera-web --accept-dns=false --accept-routes=false --shields-up=false --timeout=15s;fi
  exit 0
fi
if "${ts[@]}" funnel status --json | python3 -c 'import json,sys;d=json.load(sys.stdin);sys.exit(not any(enabled for cfg in [d,*d.get("Foreground",{}).values()] for enabled in cfg.get("AllowFunnel",{}).values()))';then
  echo "已配置的浏览器入口，请在手机关闭 Wi-Fi 后验证"
  echo "https://${info[2]}/login.html"
else
  echo "外网入口尚未启用，查看授权提示"
  tail -10 "$XDG_RUNTIME_DIR/ec-edge-public.log"
fi
