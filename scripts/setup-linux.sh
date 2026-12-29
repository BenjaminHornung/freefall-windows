#!/usr/bin/env bash
# Sets up Freefall Brain (Python) and the native Rust Linux client (`freefall-client`).
# Non-destructive: never elevates via sudo or installs system packages automatically.

set -euo pipefail

SKIP_RUST=0
RUN_TESTS=0

usage() {
    cat <<'EOF'
Usage: ./scripts/setup-linux.sh [OPTIONS]

Options:
  --skip-rust   Skip building the native Rust client (app-win/target/release/freefall-client)
  --run-tests   Install dev dependencies and run Brain + Rust workspace tests
  -h, --help    Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-rust)
            SKIP_RUST=1
            shift
            ;;
        --run-tests)
            RUN_TESTS=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "==> Freefall Linux Setup (${REPO_ROOT})"

# 1. Read-only system capability inspection (never invokes sudo)
SESSION_TYPE="${XDG_SESSION_TYPE:-unknown}"
if [[ "${SESSION_TYPE}" == "unknown" ]]; then
    if [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
        SESSION_TYPE="wayland"
    elif [[ -n "${DISPLAY:-}" ]]; then
        SESSION_TYPE="x11"
    fi
fi
echo "    Detected session: ${SESSION_TYPE} (DISPLAY=${DISPLAY:-<unset>}, WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-<unset>})"

MISSING_OPTIONAL=()
check_any() {
    local label="$1"
    shift
    for cmd in "$@"; do
        if command -v "${cmd}" >/dev/null 2>&1; then
            printf "    [ok]   %-24s (%s)\n" "${label}" "${cmd}"
            return 0
        fi
    done
    printf "    [miss] %-24s (optional: %s)\n" "${label}" "$*"
    MISSING_OPTIONAL+=("${label}:$*")
}

echo "==> Checking optional Linux desktop runtime tools (read-only) ..."
check_any "Parallel workspace PiP" Xephyr Xvfb
check_any "Offline OCR" tesseract
check_any "Clipboard" wl-copy xclip xsel
check_any "Audio capture/playback" pw-record parec arecord
check_any "Drive consent dialog" zenity kdialog
if [[ "${SESSION_TYPE}" == "wayland" ]]; then
    check_any "Wayland capture" grim gst-launch-1.0
    check_any "Wayland compositor CLI" hyprctl swaymsg kdotool
fi

if [[ ${#MISSING_OPTIONAL[@]} -gt 0 ]]; then
    echo ""
    echo "    Optional runtime tools missing (Freefall still builds pure-Rust with zero C -dev deps)."
    echo "    Install only what you need with your distro package manager, e.g.:"
    echo "      Debian/Ubuntu: sudo apt install xserver-xephyr tesseract-ocr xclip wl-clipboard pipewire-audio zenity grim gstreamer1.0-plugins-good gstreamer1.0-pipewire"
    echo "      Arch Linux:    sudo pacman -S xorg-server-xephyr tesseract xclip wl-clipboard pipewire zenity grim gst-plugin-pipewire"
    echo "      Fedora:        sudo dnf install xorg-x11-server-Xephyr tesseract xclip wl-clipboard pipewire-utils zenity grim gstreamer1-plugin-pipewire"
    echo ""
fi

# 2. Python Brain virtualenv
echo "==> Setting up Python virtualenv for brain/ ..."
BRAIN_DIR="${REPO_ROOT}/brain"
if command -v uv >/dev/null 2>&1; then
    (
        cd "${BRAIN_DIR}"
        uv venv --python 3.12 .venv
        if [[ "${RUN_TESTS}" -eq 1 ]]; then
            uv pip install --python .venv/bin/python -e ".[dev]"
        else
            uv pip install --python .venv/bin/python -e .
        fi
    )
elif command -v python3 >/dev/null 2>&1; then
    echo "    Note: 'uv' not found; falling back to python3 -m venv (install uv from https://docs.astral.sh/uv/ for faster installs)."
    (
        cd "${BRAIN_DIR}"
        python3 -m venv .venv
        if [[ "${RUN_TESTS}" -eq 1 ]]; then
            .venv/bin/pip install -e ".[dev]"
        else
            .venv/bin/pip install -e .
        fi
    )
else
    echo "ERROR: Neither 'uv' nor 'python3' was found in PATH." >&2
    exit 1
fi

echo "==> Running freefall doctor ..."
"${BRAIN_DIR}/.venv/bin/freefall" doctor || true

if [[ "${RUN_TESTS}" -eq 1 ]]; then
    echo "==> Running Linux Brain tests ..."
    "${BRAIN_DIR}/.venv/bin/pytest" -q "${BRAIN_DIR}/tests/test_linux_port.py" "${BRAIN_DIR}/tests/test_install_mcp_cli.py"
fi

# 3. Native Rust client (pure Rust, zero C -dev headers required)
if [[ "${SKIP_RUST}" -eq 0 ]]; then
    if command -v cargo >/dev/null 2>&1; then
        echo "==> Building native Rust Linux client (app-win) ..."
        (
            cd "${REPO_ROOT}/app-win"
            if [[ "${RUN_TESTS}" -eq 1 ]]; then
                cargo test --workspace
            fi
            cargo build --release --bin freefall-client
        )
        CLIENT_BIN="${REPO_ROOT}/app-win/target/release/freefall-client"
        echo "Built binary:"
        echo "  ${CLIENT_BIN}"
        echo "==> Running freefall-client doctor ..."
        "${CLIENT_BIN}" doctor || true
        echo "==> Checking parallel workspace readiness ..."
        "${CLIENT_BIN}" workspace || true
    else
        echo "WARNING: Rust/Cargo not found. Install via https://rustup.rs/ to build app-win/target/release/freefall-client." >&2
    fi
fi

cat <<EOF

Setup complete!
Next steps:
  1. Register Zero-API MCP (preview first):
       ${BRAIN_DIR}/.venv/bin/freefall install-mcp --client all --dry-run
  2. Optional local GGUF model stack:
       ${REPO_ROOT}/scripts/start-local-models.sh status
  3. Launch native client doctor / capture benchmark:
       ${REPO_ROOT}/app-win/target/release/freefall-client doctor --json
       ${REPO_ROOT}/app-win/target/release/freefall-client bench-capture --frames 15 --max-edge 1366
EOF
