#!/usr/bin/env bash
# Run the official train/dev one-step response and state evaluation.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
runtime=${APPWORLD_RUNTIME:-${XDG_DATA_HOME:-$HOME/.local/share}/verl/appworld-42b5bcf}
worker=${APPWORLD_PYTHON:-$runtime/.venv/bin/python}
if [[ ! -x "$worker" ]]; then
    echo "AppWorld Python missing at $worker. Run bash examples/simrl/appworld/setup.sh or set APPWORLD_PYTHON." >&2
    exit 1
fi

PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}" exec "$worker" -B -u -m realenv_rl.eval_state infer \
    --data "$here/appworld_fidelity.bundle" --output "$here/runs/fidelity-appworld-1024" \
    --url "${LWM_URL:-http://127.0.0.1:8000/v1}" \
    --prompt appworld-contract --target both --response-messages --constrained-json \
    --thinking-budget 1024 --presence-penalty 0 --max-tokens 8192 --workers 4 "$@"
