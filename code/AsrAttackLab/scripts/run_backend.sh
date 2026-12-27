#!/usr/bin/env bash
set -euo pipefail
ASR_REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASR_BACKEND="$1"
shift
source "$ASR_REPO_DIR/scripts/local_env.sh"
cd "$ASR_REPO_DIR"
exec "$ASR_REPO_DIR/../uvs/$ASR_BACKEND/.venv/bin/python" -m asr_attack_lab.cli "$@"
