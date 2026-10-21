#!/bin/bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
exec env \
  TLC_GPU_SAFETY_ACTION_DOMAINS="${TLC_GPU_SAFETY_ACTION_DOMAINS:-1}" \
  TLC_GPU_SAFETY_ACTION_GROUPED="${TLC_GPU_SAFETY_ACTION_GROUPED:-1}" \
  TLC_GPU_SAFETY_COLLECTION_IR="${TLC_GPU_SAFETY_COLLECTION_IR:-1}" \
  TLC_GPU_SAFETY_CANDIDATE_LANES="${TLC_GPU_SAFETY_CANDIDATE_LANES:-1}" \
  bash "$repo/tools/run_multipaxos_safety_memo.sh"
