#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${ROOT_DIR}"

export MPLCONFIGDIR="${ROOT_DIR}/.mplconfig"
mkdir -p "${MPLCONFIGDIR}"

if [ -x "${ROOT_DIR}/.venv/bin/python" ] && "${ROOT_DIR}/.venv/bin/python" -c "import streamlit" >/dev/null 2>&1; then
    exec "${ROOT_DIR}/.venv/bin/python" -m streamlit run "${ROOT_DIR}/app.py" "$@"
fi

# Fallback for macOS site-packages execution or fresh portable setup
PY_BIN=""
for cand in python3 /opt/homebrew/bin/python3 /usr/local/bin/python3; do
    if command -v "${cand}" >/dev/null 2>&1; then
        PY_BIN="$(command -v "${cand}")"
        break
    fi
done

if [ -z "${PY_BIN}" ]; then
    echo "Error: Python 3 not found. Please install Python 3.10+ first." >&2
    exit 1
fi

SITE_PKG="$(find "${ROOT_DIR}/.venv" -maxdepth 4 -type d -name "site-packages" 2>/dev/null | head -n 1 || true)"
if [ -n "${SITE_PKG}" ] && PYTHONPATH="${SITE_PKG}:${ROOT_DIR}" "${PY_BIN}" -c "import streamlit" >/dev/null 2>&1; then
    export PYTHONPATH="${SITE_PKG}:${ROOT_DIR}"
    exec "${PY_BIN}" -m streamlit run "${ROOT_DIR}/app.py" "$@"
fi

if [ ! -d "${ROOT_DIR}/.venv" ]; then
    echo "Creating virtual environment (.venv) and installing dependencies..."
    "${PY_BIN}" -m venv "${ROOT_DIR}/.venv"
    "${ROOT_DIR}/.venv/bin/python" -m pip install --upgrade pip
    "${ROOT_DIR}/.venv/bin/pip" install -r "${ROOT_DIR}/requirements.txt"
fi

exec "${ROOT_DIR}/.venv/bin/python" -m streamlit run "${ROOT_DIR}/app.py" "$@"
