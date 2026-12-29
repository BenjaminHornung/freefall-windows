#!/usr/bin/env bash
# Manage the local Freefall model stack on Linux (zero cloud API keys required).
# Mirrors scripts/start-local-models.ps1 ports:
#   - Grounder (:8771)        llama-server (GGUF + mmproj)
#   - Verifier (:8782)        LiquidAI d1-2B llama-server (/v1/systemone)
#   - Micro-Planner (:8082)   LFM3-1.7B llama-server
#   - Dexter WS (:8770)       optional dexter-server WebSocket bridge
#
# Environment overrides:
#   FREEFALL_MODELS_DIR       default: ${XDG_DATA_HOME:-$HOME/.local/share}/freefall/models
#   FREEFALL_LOG_DIR          default: ${XDG_STATE_HOME:-$HOME/.local/state}/freefall/logs
#   FREEFALL_LLAMA_SERVER     default: llama-server on PATH
#   FREEFALL_GROUNDER_MODEL   explicit GGUF path
#   FREEFALL_GROUNDER_MMPROJ  explicit mmproj GGUF path
#   FREEFALL_VERIFIER_MODEL   explicit d1-2B GGUF path
#   FREEFALL_VERIFIER_MMPROJ  explicit d1-2B mmproj GGUF path
#   FREEFALL_MICROPLANNER_MODEL explicit Micro-Planner GGUF path
#   FREEFALL_GROUNDER_PORT    default: 8771
#   FREEFALL_VERIFIER_PORT    default: 8782
#   FREEFALL_MICROPLANNER_PORT default: 8082
#   FREEFALL_DEXTER_WS_PORT   default: 8770
set -euo pipefail

ACTION="${1:-status}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${FREEFALL_MODELS_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/freefall/models}"
LOG_DIR="${FREEFALL_LOG_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/freefall/logs}"
PID_DIR="$LOG_DIR/pids"
LLAMA_SERVER="${FREEFALL_LLAMA_SERVER:-$(command -v llama-server || true)}"

GROUNDER_PORT="${FREEFALL_GROUNDER_PORT:-8771}"
VERIFIER_PORT="${FREEFALL_VERIFIER_PORT:-8782}"
MICROPLANNER_PORT="${FREEFALL_MICROPLANNER_PORT:-8082}"
DEXTER_WS_PORT="${FREEFALL_DEXTER_WS_PORT:-8770}"

mkdir -p "$LOG_DIR" "$PID_DIR"

first_existing() {
  for p in "$@"; do
    if [[ -n "$p" && -f "$p" ]]; then
      printf '%s\n' "$p"
      return 0
    fi
  done
  return 1
}

port_open() {
  local port="$1"
  python3 - "$port" <<'PY' >/dev/null 2>&1
import socket, sys
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(0.3)
try:
    sys.exit(0 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)
finally:
    s.close()
PY
}

pid_alive() {
  local pf="$PID_DIR/$1.pid"
  [[ -f "$pf" ]] || return 1
  local pid
  pid="$(<"$pf")"
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
}

stop_service() {
  local name="$1"
  local pf="$PID_DIR/$name.pid"
  if [[ -f "$pf" ]]; then
    local pid
    pid="$(<"$pf")"
    if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      for _ in $(seq 1 20); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.1
      done
      kill -9 "$pid" 2>/dev/null || true
      echo "stopped $name (pid $pid)"
    fi
    rm -f "$pf"
  fi
}

start_llama() {
  local name="$1" port="$2" model="$3" mmproj="${4:-}" extra=("${@:5}")
  if port_open "$port"; then
    echo "$name already listening on 127.0.0.1:$port"
    return 0
  fi
  if [[ -z "$LLAMA_SERVER" || ! -x "$LLAMA_SERVER" ]]; then
    echo "skip $name: llama-server not found (install llama.cpp or set FREEFALL_LLAMA_SERVER)" >&2
    return 1
  fi
  if [[ ! -f "$model" ]]; then
    echo "skip $name: model not found at $model" >&2
    return 1
  fi
  local cmd=("$LLAMA_SERVER" --host 127.0.0.1 --port "$port" -m "$model")
  if [[ -n "$mmproj" ]]; then
    if [[ ! -f "$mmproj" ]]; then
      echo "skip $name: mmproj not found at $mmproj" >&2
      return 1
    fi
    cmd+=(--mmproj "$mmproj")
  fi
  cmd+=("${extra[@]}")
  nohup "${cmd[@]}" >"$LOG_DIR/$name.log" 2>&1 < /dev/null &
  local pid=$!
  echo "$pid" >"$PID_DIR/$name.pid"
  echo "started $name on 127.0.0.1:$port (pid $pid, log $LOG_DIR/$name.log)"
}

resolve_grounder_model() {
  first_existing \
    "${FREEFALL_GROUNDER_MODEL:-}" \
    "$MODELS_DIR/grounder-v3/grounder-v3-Q4_K_M.gguf" \
    "$MODELS_DIR/grounder-v3/grounder-v3-Q8_0.gguf" \
    "$MODELS_DIR/grounder-v2/grounder-Q4_K_M-a0.7.gguf" \
    "$MODELS_DIR/grounder-v2/grounder-Q8_0-a0.7.gguf" \
    "$MODELS_DIR/deixis-0.8b/Deixis-0.8B-Q4_K_M.gguf" || true
}

resolve_grounder_mmproj() {
  local model="$1"
  local mdir=""
  [[ -n "$model" ]] && mdir="$(dirname "$model")"
  first_existing \
    "${FREEFALL_GROUNDER_MMPROJ:-}" \
    "${mdir:+$mdir/mmproj-F16.gguf}" \
    "$MODELS_DIR/grounder-v2/mmproj-F16.gguf" \
    "$MODELS_DIR/deixis-0.8b/mmproj-Deixis-0.8B-F16.gguf" \
    "$MODELS_DIR/deixis-0.8b/mmproj-Deixis-0.8B-Q8_0.gguf" || true
}

resolve_verifier_model() {
  first_existing \
    "${FREEFALL_VERIFIER_MODEL:-}" \
    "$MODELS_DIR/d1-2b/d1-2B-Q8_0.gguf" \
    "$MODELS_DIR/d1-2b/d1-2B-Q4_K_M.gguf" || true
}

resolve_verifier_mmproj() {
  first_existing \
    "${FREEFALL_VERIFIER_MMPROJ:-}" \
    "$MODELS_DIR/d1-2b/mmproj-d1-2B-F16.gguf" || true
}

resolve_microplanner_model() {
  first_existing \
    "${FREEFALL_MICROPLANNER_MODEL:-}" \
    "$MODELS_DIR/microplanner-v5/microplanner-v5-Q4_K_M.gguf" \
    "$MODELS_DIR/microplanner-v5/microplanner-v5-Q6_K.gguf" \
    "$MODELS_DIR/microplanner-v4/microplanner-v4-sft-Q6_K.gguf" || true
}

cmd_status() {
  echo "models_dir: $MODELS_DIR"
  echo "llama_server: ${LLAMA_SERVER:-not found}"
  for spec in \
    "grounder:$GROUNDER_PORT" \
    "verifier:$VERIFIER_PORT" \
    "microplanner:$MICROPLANNER_PORT" \
    "dexter:$DEXTER_WS_PORT"; do
    local name="${spec%%:*}" port="${spec##*:}"
    local state="stopped"
    if port_open "$port"; then
      state="listening"
    elif pid_alive "$name"; then
      state="starting (pid $(<"$PID_DIR/$name.pid"))"
    fi
    printf "  %-14s 127.0.0.1:%-5s %s\n" "$name" "$port" "$state"
  done
}

cmd_start() {
  local started=0
  local gm gmm vm vmm mm
  gm="$(resolve_grounder_model)"
  gmm="$(resolve_grounder_mmproj "$gm")"
  if [[ -n "$gm" && -n "$gmm" ]]; then
    start_llama grounder "$GROUNDER_PORT" "$gm" "$gmm" --image-min-tokens 256 -c 4096 && started=$((started + 1)) || true
  else
    echo "skip grounder: weights not found under $MODELS_DIR" >&2
  fi

  vm="$(resolve_verifier_model)"
  vmm="$(resolve_verifier_mmproj)"
  if [[ -n "$vm" && -n "$vmm" ]]; then
    start_llama verifier "$VERIFIER_PORT" "$vm" "$vmm" -c 4096 && started=$((started + 1)) || true
  fi

  mm="$(resolve_microplanner_model)"
  if [[ -n "$mm" ]]; then
    start_llama microplanner "$MICROPLANNER_PORT" "$mm" "" -c 4096 && started=$((started + 1)) || true
  fi

  local dexter_bin="${FREEFALL_DEXTER_BIN:-}"
  if [[ -z "$dexter_bin" ]]; then
    if [[ -x "$REPO_ROOT/dexter-server/server/.venv/bin/dexter-server" ]]; then
      dexter_bin="$REPO_ROOT/dexter-server/server/.venv/bin/dexter-server"
    else
      dexter_bin="$(command -v dexter-server || true)"
    fi
  fi
  if [[ "${FREEFALL_START_DEXTER:-0}" == "1" && -n "$dexter_bin" ]]; then
    if ! port_open "$DEXTER_WS_PORT"; then
      nohup "$dexter_bin" serve --host 127.0.0.1 --port "$DEXTER_WS_PORT" \
        >"$LOG_DIR/dexter.log" 2>&1 < /dev/null &
      echo "$!" >"$PID_DIR/dexter.pid"
      echo "started dexter on 127.0.0.1:$DEXTER_WS_PORT (pid $!)"
      started=$((started + 1))
    fi
  fi
  echo "start complete ($started service(s) launched)"
  cmd_status
}

cmd_stop() {
  stop_service dexter
  stop_service microplanner
  stop_service verifier
  stop_service grounder
}

case "$ACTION" in
  start) cmd_start ;;
  stop) cmd_stop ;;
  status) cmd_status ;;
  *)
    echo "usage: $0 {start|stop|status}" >&2
    exit 2
    ;;
esac
