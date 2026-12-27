#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source ./env.sh
if [[ "$1" == "probe" ]]; then
    exec ../uvs/HfAsr/.venv/bin/python "$ops/launch.py" "$2"
fi
exec ../uvs/HfAsr/.venv/bin/python "$ops/node.py" "$1" "$2"
