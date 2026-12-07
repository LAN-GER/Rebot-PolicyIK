#!/usr/bin/env bash
set -eu
root=$(cd -- "$(dirname -- "$0")" && pwd)
# Reuse the Pinocchio installation used in the paired RS benchmarks on this workstation.
pin_site=${PINOCCHIO_SITE:-"$HOME/miniforge3/envs/lerobot/lib/python3.12/site-packages/cmeel.prefix/lib/python3.12/site-packages"}
if [ -d "$pin_site/pinocchio" ]; then
    export PYTHONPATH="$pin_site${PYTHONPATH:+:$PYTHONPATH}"
fi
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
exec "$root/.venv/bin/python" -m rebot_policyik.compare "$@"
