#!/usr/bin/env bash
set -euo pipefail
bundle=$(cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")" && pwd)
export TLC_GPU_RUST_IR="${TLC_GPU_RUST_IR:-1}"
export TLC_GPU_CHECKED_SOURCE_SCHEDULING="${TLC_GPU_CHECKED_SOURCE_SCHEDULING:-1}"
export TLC_GPU_VISITED_COALESCE="${TLC_GPU_VISITED_COALESCE:-1}"
exec "$bundle/tlc-gpu-reference" "$@"
