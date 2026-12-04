#!/usr/bin/env bash
# The existing pool launches its configured interpreter with this fixed worker module.
set -euo pipefail
if [[ "$*" != "-B -m realenv_rl.aw_worker" ]]; then
    echo "Expected the AppWorld worker invocation, received $*" >&2
    exit 2
fi
exec "${APPWORLD_PYTHON:?}" -B "$(dirname "$0")/worker.py"
