#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
model_dir="$repo_dir/experiment/simple/MultiPaxos-SMR"
jar=/home/ubuntu/unified-next-capacity.fUtS038S/selected/tla2tools.jar
config="$model_dir/MultiPaxos_MCno.cfg"
model="$model_dir/MultiPaxos_MC.tla"
output_dir=/data/tlc_states/multipaxos_mcno_cpu
workers=${TLC_WORKERS:-1}
max_heap=${TLC_XMX:-32g}

if [[ ! $workers =~ ^[1-9][0-9]*$ ]]; then
  printf 'TLC_WORKERS must be a positive integer.\n' >&2
  exit 2
fi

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

unit="tlc-multipaxos-mcno-cpu-${run_dir##*.}"
sudo systemd-run --unit="$unit" --uid="$(id -un)" --gid="$(id -gn)" \
  --working-directory="$model_dir" --property=Type=exec \
  --property="StandardOutput=append:$run_dir/run.log" --property=StandardError=inherit \
  /usr/bin/java -Xms512m "-Xmx$max_heap" -XX:+UseParallelGC \
    -Dtlc2.TLCGlobals.useGPU=false \
    -Dtlc2.tool.ModelChecker.vetoCleanup=true \
    "-Djava.io.tmpdir=$run_dir/tmp" \
    -jar "$jar" -noGenerateSpecTE -workers "$workers" -fp 80 \
    -seed -4330492216481199137 -checkpoint 0 \
    -metadir "$run_dir/states" -config "$config" \
    -modelcheck "$model"

printf 'Service: %s.service\nLog: %s/run.log\n' "$unit" "$run_dir"
printf 'Follow: tail -n 30 -F %q\n' "$run_dir/run.log"
