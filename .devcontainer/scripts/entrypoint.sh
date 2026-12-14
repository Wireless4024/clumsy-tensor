#!/usr/bin/env bash
set -euo pipefail

# Plain Docker launches may omit --init. Re-enter beneath Tini only when this
# script owns PID 1; an editor/runtime-supplied init already handles that role.
if [[ $$ == 1 ]]; then
    exec /usr/bin/tini -g -- /usr/local/bin/clumsy-dev-entrypoint "$@"
fi

if [ -x /opt/clumsy-test-references/bin/python ]; then
    export CLUMSY_TEST_PYTHON="${CLUMSY_TEST_PYTHON:-/opt/clumsy-test-references/bin/python}"
fi

if [[ "$(id -u)" == 0 ]]; then
    # Use the passed device nodes' actual host GIDs, not guessed video/render IDs.
    # gosu and later IDE/SSH sessions obtain the resulting supplementary groups.
    shopt -s nullglob
    for device in /dev/kfd /dev/dri/card* /dev/dri/renderD* /dev/nvidia*; do
        [[ -c "$device" ]] || continue
        device_gid="$(stat -c '%g' "$device")"
        # World-accessible NVIDIA nodes commonly belong to root.
        [[ "$device_gid" == 0 ]] && continue
        group="$(getent group "$device_gid" | cut -d: -f1 || true)"
        if [[ -z "$group" ]]; then
            group="gpu-$device_gid"
            groupadd --gid "$device_gid" "$group"
        fi
        usermod --append --groups "$group" ubuntu
    done
    # Preserve NVIDIA's startup hooks when using its CUDA base image.
    if [[ -x /opt/nvidia/nvidia_entrypoint.sh ]]; then
        set -- /opt/nvidia/nvidia_entrypoint.sh "$@"
    fi
    exec gosu ubuntu "$@"
fi
exec "$@"
