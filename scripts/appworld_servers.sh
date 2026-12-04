#!/usr/bin/env bash
# Start N AppWorld environment servers on localhost (one episode runs on each at a time) and print
# the APPWORLD_SERVERS value to export. `appworld serve environment` binds 0.0.0.0; this binds
# 127.0.0.1 only.
#
#   APPWORLD_ROOT=/path/to/appworld APPWORLD_PYTHON=/path/to/appworld/.venv/bin/python \
#       bash scripts/appworld_servers.sh 8 8000        # ports 8000..8007
#
# Stop them with (they can ignore SIGTERM while busy): kill -9 $(cat "$APPWORLD_ROOT/server-logs/pids")
set -euo pipefail
N="${1:-1}"; BASE="${2:-8000}"
: "${APPWORLD_ROOT:?set APPWORLD_ROOT (the directory holding data/)}"
PY="${APPWORLD_PYTHON:-python}"
LOGS="${APPWORLD_LOGS:-${APPWORLD_ROOT}/server-logs}"; mkdir -p "${LOGS}"; : > "${LOGS}/pids"
urls=()
for ((i = 0; i < N; i++)); do
  port=$((BASE + i))
  (cd "${APPWORLD_ROOT}" && exec "${PY}" -c \
    "import uvicorn; from appworld.serve.environment import app; uvicorn.run(app, host='127.0.0.1', port=${port}, log_level='warning')" \
    notetaker-appworld-server > "${LOGS}/${port}.log" 2>&1) &
  echo $! >> "${LOGS}/pids"  # the subshell execs into the server, so this is the server's PID
  urls+=("http://localhost:${port}")  # the cluster proxy skips localhost, not 127.0.0.1
done
for u in "${urls[@]}"; do  # wait until each answers (up to ~10 minutes on a busy node)
  for _ in $(seq 300); do curl -sf --noproxy "*" "${u}/" >/dev/null && break; sleep 2; done
  curl -sf --noproxy "*" "${u}/" >/dev/null || { echo "server ${u} did not start; see ${LOGS}" >&2; exit 1; }
done
echo "export APPWORLD_SERVERS=$(IFS=,; echo "${urls[*]}")"
