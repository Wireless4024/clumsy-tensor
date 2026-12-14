#!/usr/bin/env bash
# Drive each fixed request in a fresh process so one row cannot lend the next a prefix or KV pool.
set -euo pipefail
if (( $# == 0 )); then
    echo "Usage: $0 CHECKPOINT [auto_bench request options]" >&2
    exit 2
fi
checkpoint=$1
shift
root=$(cd "$(dirname "$0")/../.." && pwd)
bench=${AUTO_BENCH:-"$root/target/release/examples/auto_bench"}
if [[ ! -x "$bench" ]]; then
    echo "Build the auto_bench example first, or set AUTO_BENCH to its executable." >&2
    exit 2
fi
export CLUMSY_DEVICE_LOCK=${CLUMSY_DEVICE_LOCK:-wait}
while read -r profile context osl; do
    isl=$((context - osl))
    printf '\nPROFILE %s context=%s isl=%s osl=%s\n' "$profile" "$context" "$isl" "$osl"
    "$bench" request "$checkpoint" --isl "$isl" --osl "$osl" --warmup "$@"
done <<'CASES'
interactive 512 128
interactive 1024 256
code 2048 1024
code 4096 2048
rag 8192 256
rag 8192 512
long-context 32768 512
long-context 65536 1024
long-context 131072 1024
CASES
