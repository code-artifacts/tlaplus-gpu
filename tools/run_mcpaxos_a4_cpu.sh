#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
output_dir=/data/tlc_states/mcpaxos_a4_cpu
workers=${TLC_WORKERS:-1}
max_heap=${TLC_XMX:-32g}
max_ballot=${TLC_MAX_BALLOT:-3}

if [[ ! $workers =~ ^[1-9][0-9]*$ || ! $max_ballot =~ ^(0|[1-9][0-9]*)$ ]]; then
  printf 'TLC_WORKERS must be positive and TLC_MAX_BALLOT must be nonnegative.\n' >&2
  exit 2
fi

jar="$repo_dir/tlatools/org.lamport.tlatools/dist/tla2tools.jar"
config="$repo_dir/MCPaxos_a4.cfg"
model="$repo_dir/MCPaxosSmall.tla"
for input in "$jar" "$config" "$model"; do
  if [[ ! -r $input ]]; then
    printf 'Cannot read %s\n' "$input" >&2
    exit 1
  fi
done

if [[ ! -w $output_dir ]]; then
  sudo install -d -o "$(id -un)" -g "$(id -gn)" "$output_dir"
fi
run_dir=$(mktemp -d "$output_dir/run.XXXXXXXX")
mkdir -- "$run_dir/states" "$run_dir/tmp"

# MCPaxosSmall declares MCMaxBallot. The a4 config leaves it unspecified.
{
  cat -- "$config"
  printf '\nCONSTANT MCMaxBallot = %s\n' "$max_ballot"
} > "$run_dir/MCPaxos_a4.cfg"

unit="tlc-mcpaxos-a4-${run_dir##*.}"
sudo systemd-run --unit="$unit" --uid="$(id -un)" --gid="$(id -gn)" \
  --working-directory="$repo_dir" --property=Type=exec \
  --property="StandardOutput=append:$run_dir/run.log" --property=StandardError=inherit \
  /usr/bin/java -Xms128m "-Xmx$max_heap" -XX:+UseParallelGC \
    -Dtlc2.TLCGlobals.useGPU=false \
    -Dtlc2.tool.ModelChecker.vetoCleanup=true \
    -Djava.io.tmpdir="$run_dir/tmp" \
    -jar "$jar" -workers "$workers" -fp 80 -seed 1 -checkpoint 15 \
    -metadir "$run_dir/states" -config "$run_dir/MCPaxos_a4.cfg" \
    -modelcheck "$model"

printf 'Service: %s.service\nLog: %s/run.log\n' "$unit" "$run_dir"
printf 'Follow: tail -n 30 -F %q\n' "$run_dir/run.log"
