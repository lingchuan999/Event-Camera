#!/bin/bash
set -eu
cfg="$HOME/.config/eventcamera"
lan_iface="${LAN_IFACE:-wlP1p1s0}"
lan_prefix="${LAN_PREFIX:-192.168.1.}"

if [ "$1" = lan ]; then
  ipaddr=$(ip -4 -o addr show dev "$lan_iface" scope global | awk '{print $4}' | cut -d/ -f1 | head -1)
  [[ "$ipaddr" == "${lan_prefix}"* ]] || exit 1
  if ! openssl x509 -in "$cfg/lan.pem" -checkend 604800 -noout >/dev/null 2>&1 || \
     ! openssl x509 -in "$cfg/lan.pem" -checkip "$ipaddr" -noout | grep -q 'does match'; then
    openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes \
      -keyout "$cfg/lan.key" -out "$cfg/lan.pem" -days 365 \
      -subj /CN=EventCamera -addext "subjectAltName=IP:$ipaddr"
  fi
  opts=(--host "$ipaddr" --port 18443 --tls-cert "$cfg/lan.pem" --tls-key "$cfg/lan.key")
else
  opts=(--host 127.0.0.1 --port 18444)
fi

exec /usr/bin/python3 -Bu netcam/gateway.py "${opts[@]}" \
  --users "$cfg/users.json" \
  --backend-host 127.0.0.1 --backend-port 18080 \
  --log-dir "$HOME/.local/state/eventcamera/$1" \
  --scenario real
