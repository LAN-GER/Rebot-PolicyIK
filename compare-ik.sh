#!/usr/bin/env bash
set -eu
root=$(cd -- "$(dirname -- "$0")" && pwd)
revision=131dcf2c252802be54903e3f14c3222e16ce4125
cache_dir=${XDG_CACHE_HOME:-"$HOME/.cache"}/rebot-policyik
sdk="$cache_dir/$revision"
if [[ ! -d "$sdk" ]]; then
    mkdir -p "$cache_dir"
    staging=$(mktemp -d "$cache_dir/seeed-XXXXXXXX")
    trap 'rm -rf -- "$staging"' EXIT
    git -C "$staging" init -q
    git -C "$staging" fetch -q --depth=1 --filter=blob:none https://github.com/Seeed-Projects/reBotArm_control_py.git "$revision"
    git -C "$staging" sparse-checkout set reBotArm_control_py/kinematics urdf/RS/urdf
    git -C "$staging" checkout -q --detach FETCH_HEAD
    mv -Tn -- "$staging" "$sdk"
fi
if [[ $(git -C "$sdk" rev-parse HEAD) != "$revision" ]] ||
   ! git -C "$sdk" diff --quiet HEAD -- reBotArm_control_py/kinematics urdf/RS/urdf; then
    echo "Seeed 源码与固定版本不一致：$sdk" >&2
    exit 1
fi
# Reuse the Pinocchio installation used in the paired RS benchmarks on this workstation.
pin_site=${PINOCCHIO_SITE:-"$HOME/miniforge3/envs/lerobot/lib/python3.12/site-packages/cmeel.prefix/lib/python3.12/site-packages"}
if [ -d "$pin_site/pinocchio" ]; then
    export PYTHONPATH="$pin_site${PYTHONPATH:+:$PYTHONPATH}"
fi
# Import only Seeed's kinematics package, without initializing MotorBridge.
export PYTHONPATH="$root:$sdk/reBotArm_control_py${PYTHONPATH:+:$PYTHONPATH}"
export POLICYIK_SEEED_ROOT="$sdk"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
exec "$root/.venv/bin/python" -m rebot_policyik.compare "$@"
