#!/usr/bin/env bash
set -euo pipefail

if [[ ! "${XERJ_MCP_TOKEN:-}" =~ ^[0-9a-f]{64}$ ]]; then
  echo "XERJ_MCP_TOKEN must be 64 lowercase hex characters generated with openssl rand -hex 32" >&2
  exit 1
fi

node_pid=
mcp_pid=
cleanup() {
  trap - TERM INT
  [ -z "$mcp_pid" ] || kill "$mcp_pid" 2>/dev/null || true
  [ -z "$node_pid" ] || kill "$node_pid" 2>/dev/null || true
  wait || true
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

xerj --bind 127.0.0.1 --no-auto-port --data-dir /data &
node_pid=$!

ready=false
for ((i = 0; i < 120; i++)); do
  if [ -s /data/admin.key ] && curl -fsS -o /dev/null \
    -H "Authorization: ApiKey $(cat /data/admin.key)" http://127.0.0.1:9200/health/ready; then
    ready=true
    break
  fi
  if ! kill -0 "$node_pid" 2>/dev/null; then
    echo "XERJ node exited during startup" >&2
    exit 1
  fi
  sleep 1
done
if [ "$ready" != true ]; then
  echo "XERJ node did not become ready within 120 seconds" >&2
  exit 1
fi

export XERJ_AUTH="ApiKey $(cat /data/admin.key)"
xerj mcp --no-autostart --url http://127.0.0.1:9200 --http --bind 0.0.0.0:9330 &
mcp_pid=$!
wait -n "$node_pid" "$mcp_pid" || exit $?
echo "XERJ node or MCP server exited unexpectedly" >&2
exit 1
