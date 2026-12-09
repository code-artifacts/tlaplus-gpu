#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  printf 'Usage: %s CHECKPOINT_DIRECTORY\n' "$0" >&2
  exit 2
fi

checkpoint_dir=$(realpath -e -- "$1")
for file in queue.chkpt vars.chkpt TwoPhase-0.chkpt; do
  [[ -s "$checkpoint_dir/$file" ]] || {
    printf 'Missing checkpoint file: %s/%s\n' "$checkpoint_dir" "$file" >&2
    exit 1
  }
done

run_dir=$(dirname -- "$checkpoint_dir")
exec 9>"$run_dir/run.lock"
flock -n 9
exec >>"$run_dir/run.log" 2>&1

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
printf '\n[%s] Resuming CPU TLC from %s\n' "$(date -Is)" "$checkpoint_dir"
exec /usr/bin/java -Xms128m -Xmx4g -XX:+UseParallelGC \
  -Dtlc2.TLCGlobals.useGPU=false \
  -Dtlc2.tool.ModelChecker.vetoCleanup=true \
  -jar tlatools/org.lamport.tlatools/dist/tla2tools.jar \
  -workers 1 -fp 80 -seed 1 -checkpoint 15 \
  -recover "$checkpoint_dir" \
  -config TwoPhase_P12.cfg \
  -modelcheck TwoPhase.tla
