#!/usr/bin/env bash
# Usage: run_wsl.sh [--setup | --run | --stop]   (no argument = setup, then run)
set -Eeuo pipefail

ACTION="${1:-all}"
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

STATE_DIR="${HOME}/.local/share/tsne-customer-clustering"
PID_FILE="$STATE_DIR/streamlit.pid"
SELECTED_FILE="$STATE_DIR/selected_python"
PORT="${TSNE_STREAMLIT_PORT:-8502}"
mkdir -p "$STATE_DIR"

stop_app() {
  [[ -f "$PID_FILE" ]] || return 0
  local pid
  pid="$(cat "$PID_FILE")"
  # Only kill the PID if it is still a Streamlit process.
  if [[ -r "/proc/$pid/cmdline" ]] && tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q streamlit; then
    kill "$pid" || true
    echo "[OK] Stopped Streamlit (PID $pid)."
  fi
  rm -f "$PID_FILE"
}

case "$ACTION" in
  --stop) stop_app; exit 0 ;;
  --setup|--run|all) ;;
  *) echo "[ERROR] Unknown option: $ACTION" >&2; exit 2 ;;
esac

for file in app.py deps.py; do
  [[ -f "$ROOT_DIR/$file" ]] || { echo "[ERROR] $file was not found in: $ROOT_DIR" >&2; exit 2; }
done

trap 'status=$?; echo "[ERROR] WSL runner stopped (exit=$status)."; exit "$status"' ERR

apt_install() {
  echo "[*] apt: installing $*"
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq -o=Dpkg::Use-Pty=0 "$@" >/dev/null
}

setup() {
  local mode=cpu
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    mode=cuda
    echo "[OK] NVIDIA GPU is visible inside WSL2."
  elif [[ "$ACTION" == "--setup" ]]; then
    echo "[ERROR] NVIDIA GPU is not visible inside WSL2."
    exit 10   # run.ps1 will fall back to Windows
  else
    echo "[WARN] No NVIDIA GPU; using CPU."
  fi

  command -v python3 >/dev/null 2>&1 || apt_install python3 python3-venv python3-pip

  # Every installed Python 3.8+, newest first, one per minor version.
  local candidate exe ver venv rc seen=" "
  for candidate in python3.{30..8} python3; do
    exe="$(command -v "$candidate" || true)"
    [[ -n "$exe" ]] || continue
    ver="$("$exe" -c 'import sys; assert sys.version_info >= (3, 8); print("%d.%d" % sys.version_info[:2])' 2>/dev/null)" || continue
    [[ "$seen" == *" $ver "* ]] && continue
    seen+="$ver "
    echo "[*] Trying Python $ver: $exe"

    venv="$STATE_DIR/venv-py$ver"
    if ! "$venv/bin/python" -m pip --version >/dev/null 2>&1; then
      rm -rf -- "$venv"
      if ! "$exe" -m venv "$venv"; then
        rm -rf -- "$venv"
        apt_install "python$ver-venv" || apt_install python3-venv || true
        "$exe" -m venv "$venv" || continue
      fi
    fi

    rc=0
    "$venv/bin/python" "$ROOT_DIR/deps.py" --mode "$mode" || rc=$?
    if [[ $rc -eq 0 ]]; then
      echo "$venv/bin/python" > "$SELECTED_FILE"
      return 0
    fi
    [[ $rc -eq 12 ]] && exit 12
    echo "[WARN] Libraries could not be installed on Python $ver; trying another Python."
  done
  echo "[ERROR] No Python version could install the required libraries."
  exit 20
}

run_app() {
  [[ -f "$SELECTED_FILE" ]] || { echo "[ERROR] Run setup first."; exit 3; }
  local python_bin
  python_bin="$(cat "$SELECTED_FILE")"
  stop_app
  echo "$$" > "$PID_FILE"   # exec keeps the same PID
  echo "[*] Starting Streamlit at http://localhost:$PORT"
  exec "$python_bin" -m streamlit run "$ROOT_DIR/app.py" \
    --server.port "$PORT" \
    --server.address 127.0.0.1 \
    --server.headless true
}

[[ "$ACTION" == "--run" ]] || setup
[[ "$ACTION" == "--setup" ]] || run_app
