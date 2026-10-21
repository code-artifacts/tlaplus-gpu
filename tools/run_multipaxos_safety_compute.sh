#!/bin/bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mode=${1:-profile}
actions=${2:-}
canonical=0
split=0
case "$mode" in
  profile) actions='' ;;
  prepared)
    canonical=1
    split=1
    if [[ ! "$actions" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
      printf 'Usage: bash tools/run_multipaxos_safety_compute.sh prepared <measured-branch-IDs>\n' >&2
      exit 2
    fi ;;
  *) printf 'Mode must be profile or prepared\n' >&2; exit 2 ;;
esac
exec env \
  TLC_GPU_SAFETY_COMPUTE_MODE="$mode" \
  TLC_GPU_SAFETY_PREPARED_ACTIONS="$actions" \
  TLC_GPU_SAFETY_SAMPLE_EVERY="${TLC_GPU_SAFETY_SAMPLE_EVERY:-128}" \
  TLC_GPU_SAFETY_FAILURE_CAPTURE="${TLC_GPU_SAFETY_FAILURE_CAPTURE:-0}" \
  TLC_GPU_SAFETY_IR_MAP="${TLC_GPU_SAFETY_IR_MAP:-1}" \
  TLC_GPU_SAFETY_CANONICAL_PIPELINE="${TLC_GPU_SAFETY_CANONICAL_PIPELINE:-$canonical}" \
  TLC_GPU_SAFETY_SPLIT_CHECKS="${TLC_GPU_SAFETY_SPLIT_CHECKS:-$split}" \
  TLC_GPU_SAFETY_PROFILE=0 \
  TLC_GPU_SAFETY_CANDIDATE_LANES=1 \
  bash "$repo/tools/run_multipaxos_safety_pipeline.sh"
