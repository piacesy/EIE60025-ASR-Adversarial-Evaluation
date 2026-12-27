#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source ./env.sh
exec ../uvs/HfAsr/.venv/bin/python "$ops/resume.py" "$1" "$2"
