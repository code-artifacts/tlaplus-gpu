#!/usr/bin/env python3
"""Recheck saved experiments and run read-only same-candidate cost isolation.

Exit65 is retained as failed TLC FP64 compatibility, never correctness PASS.
It may supply a completed isolation observation, unlike partial/crashed output.
"""
import argparse
import csv
import filecmp
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import threading

from run_four_model_current import MODELS, REPO, digest, run, save


def dist(values):
    values = sorted(values)
    if not values:
        return None
    return dict(n=len(values), minimum=values[0], maximum=values[-1],
                median=statistics.median(values), mean=statistics.mean(values),
                p95=values[math.ceil(.95 * len(values)) - 1],
                mad=statistics.median(abs(v-statistics.median(values)) for v in values))


def factor_rows(directory):
    result = json.loads((directory/'result.json').read_text())
    log = (directory/'run.log').read_text()
    if result['exit_code'] not in (0, 65) or 'FACTOR_COMPLETE ' not in log:
        raise ValueError('Incomplete isolation experiment: ' + str(directory))
    with (directory/'rows.tsv').open() as source:
        rows = list(csv.DictReader(source, delimiter='\t'))
    groups = {}
    for row in rows:
        key = (int(row['depth']), int(row['repeat']), row['mode'])
        groups.setdefault(key, []).append(row)
    depths = sorted({key[0] for key in groups})
    expected = {(d, r, m) for d in depths for r in range(4) for m in ('pair', 'fp_only')}
    if not depths or depths != list(range(1, max(depths)+1)) or set(groups) != expected:
        raise ValueError('Missing depth/repeat/mode')
    mismatch = sum(int(row['cpu_equal']) == 0 for row in rows)
    marker = re.search(r'FACTOR_COMPLETE outputs=(\d+) native_repeat_parity=PASS '
                       r'tlc_fp64_compat=(PASS|FAIL) mismatches=(\d+)', log)
    if not marker or int(marker[1]) != len(rows) or int(marker[3]) != mismatch:
        raise ValueError('Incomplete output/compatibility metadata')
    if (marker[2] == 'FAIL') != (mismatch > 0):
        raise ValueError('Compatibility marker disagrees with rows')
    if (result['exit_code'] == 65) != (mismatch > 0):
        raise ValueError('Compatibility failure exit must be preserved')
    for (d, r, mode), records in groups.items():
        if len(records) != 512 or {int(row['index']) for row in records} != set(range(512)):
            raise ValueError('Missing/duplicate index')
        if len({row['event_ms'] for row in records}) != 1:
            raise ValueError('Inconsistent event')
        reference = groups[(d, 0, 'pair')]
        ref = {int(row['index']): row for row in reference}
        for row in records:
            original = ref[int(row['index'])]
            if (int(row['fp'], 16) == int(row['cpu_fp'], 16)) != (row['cpu_equal'] == '1'):
                raise ValueError('CPU equality flag disagrees with actual fingerprints')
            if (row['id'], row['fp'], row['cpu_fp']) != (original['id'], original['fp'], original['cpu_fp']):
                raise ValueError('Source identity/native FP changed')
            if mode == 'pair' and row['digest'] != original['digest']:
                raise ValueError('Digest changed')
    return rows, groups


def telemetry(stop, path):
    with path.open('w') as output:
        while not stop.is_set():
            row = {}
            for name, fields in (
                    ('gpu', ['--query-gpu=index,uuid,temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used']),
                    ('processes', ['--query-compute-apps=gpu_uuid,pid,process_name,used_memory'])):
                call = subprocess.run(['nvidia-smi'] + fields + ['--format=csv,noheader'],
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=10)
                row[name] = dict(exit_code=call.returncode, output=call.stdout)
            output.write(json.dumps(row)+'\n'); output.flush()
            stop.wait(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--prior', type=Path, required=True)
    ap.add_argument('--stage', choices=('audit', 'confirm', 'balance', 'factor', 'memcheck', 'analyze'), required=True)
    ap.add_argument('--models', choices=MODELS, nargs='+', default=list(MODELS))
    args = ap.parse_args()
    root, prior = args.out.resolve(), args.prior.resolve()
    if not str(root).startswith('/data/tmp/'):
        raise ValueError('Use isolated evidence under /data/tmp')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='1', LC_ALL='C', TMPDIR=str(root),
               PYTHONDONTWRITEBYTECODE='1')
    for key in list(env):
        if key.startswith('TLC_GPU_') or key in ('JAVA_TOOL_OPTIONS', 'JDK_JAVA_OPTIONS', '_JAVA_OPTIONS'):
            env.pop(key)
    if args.stage == 'audit':
        old = json.loads((prior/'manifest.json').read_text())['hashes']
        protected = {p: sha for p, sha in old.items()
                     if p.endswith(('.jar', '.so', '.cfg', '.tla')) or '/src/' in p}
        errors = [p for p, sha in protected.items() if digest(p) != sha]
        saved = json.loads((prior/'final-artifact-hashes.json').read_text())
        # A prior helper source can legitimately evolve. The actual previously
        # loaded class files, inputs and native artifacts must still match.
        artifacts = {p: sha for p, sha in saved.items() if p.startswith(str(prior))}
        errors += [p for p, sha in artifacts.items() if not Path(p).is_file() or digest(p) != sha]
        fixtures = {str(p): digest(p) for p in prior.glob('fixtures-*/output/*') if p.is_file()}
        accepted = {}
        for model, (_, _, _, depth) in MODELS.items():
            if model == 'CoffeeCan':
                continue
            accepted[model] = []
            for d in range(depth+1):
                left = prior/f'accepted-values-final-{model}-01-cpu/output/accepted-{d:02d}.states'
                right = prior/f'accepted-values-final-{model}-02-gpu/output/accepted-{d:02d}.states'
                equal = filecmp.cmp(left, right, shallow=False)
                accepted[model].append(dict(depth=d, equal=equal, bytes=left.stat().st_size,
                                           cpu_sha256=digest(left), gpu_sha256=digest(right)))
                if not equal:
                    errors.append(str(left)+' != '+str(right))
        save(root/'reuse-audit.json', dict(protected_inputs=protected, artifacts_checked=len(artifacts),
             fixture_hashes=fixtures, mismatches=errors, prior=str(prior),
             accepted_values_exact_recheck=accepted,
             prior_status_sha256=digest(prior/'status.json'),
             git_status=subprocess.check_output(['git', 'status', '--short'], cwd=REPO, text=True)))
        if errors:
            raise SystemExit('Changed experiment input: '+str(errors))
        print('REUSE_AUDIT PASS', len(protected), len(artifacts), len(fixtures))
        return
    if args.stage in ('confirm', 'balance'):
        for model in args.models:
            if model == 'CoffeeCan':
                continue  # Existing original Init quota failure is retained, not bypassed.
            indices = range(1, 7) if args.stage == 'confirm' else (7, 8)
            for index in indices:
                mode = ('cpu', 'gpu', 'gpu', 'cpu', 'cpu', 'gpu', 'gpu', 'cpu')[index-1]
                template = index if index <= 6 else (2 if mode == 'gpu' else 1)
                cmd = json.loads((prior/f'bench-{model}-{template:02d}-{mode}/command.json').read_text())
                name = f'confirm-{model}-{index:02d}-{mode}'
                argv = cmd['argv'][:]
                argv[-1] = str(root/name/'output')
                runtime_env = dict(env, **cmd['environment'])
                result = run(root, name, argv, runtime_env, 300)
                if not result['complete']:
                    raise SystemExit('Unaccepted confirmation '+name)
        return
    if args.stage in ('factor', 'memcheck'):
        for model in args.models:
            pairs = (1,) if args.stage == 'memcheck' else range(1, 4)
            for pair in pairs:
                modes = (1,) if args.stage == 'memcheck' else ((0, 1) if pair % 2 else (1, 0))
                for observe in modes:
                    name = f'{args.stage}-{model}-{pair}-{observe}'
                    cmd = [root/'digest-factor/replay', prior/f'fixtures-{model}-01-probe/output/replay.bin',
                           root/name/'rows.tsv', str(observe)]
                    if args.stage == 'memcheck':
                        cmd = ['/usr/local/cuda-12.4/bin/compute-sanitizer', '--tool', 'memcheck',
                               '--error-exitcode', '99', '--leak-check', 'full'] + cmd
                    stop = threading.Event()
                    watcher = threading.Thread(target=telemetry, args=(stop, root/(name+'-telemetry.jsonl')))
                    watcher.start()
                    try:
                        run(root, name, cmd, env, 600)
                    finally:
                        stop.set(); watcher.join(25)
                        if watcher.is_alive():
                            raise RuntimeError('Telemetry did not terminate')
                    factor_rows(root/name)  # Exit65 stays a failed compatibility gate.
        return

    prior_analysis = json.loads((prior/'analysis-current.json').read_text())
    summary = dict(quantile='nearest rank ceil(p*n)-1; no interpolation', models={},
                   identity='current GPU pair, CPU FP64; compatibility failures retained',
                   prior_evidence=str(prior), current_production_modified=False)
    layer_csv = []
    for model in args.models:
        fixture = prior/f'fixtures-{model}-01-probe/output'
        with (fixture/'sources.tsv').open() as source:
            source_rows = list(csv.DictReader(source, delimiter='\t'))
        current = prior_analysis['models'][model]
        item = dict(layers=[], isolation=[])
        host_profile = {}
        if 'device' in current:
            log = (prior/f'nvprof-{model}-01-gpu/run.log').read_text()
            for line in log.splitlines():
                if not line.startswith('GPU checked layer timing:'):
                    continue
                fields = dict(re.findall(r'(\w+)=([-+\d.Ee]+)', line))
                depth = int(fields.pop('depth'))
                if depth in host_profile:
                    raise ValueError('Duplicate profiled layer')
                host_profile[depth] = {k: float(v) for k, v in fields.items()}
        for layer in current['workload']:
            d = layer['depth']
            sources = [r for r in source_rows if int(r['depth']) == d]
            actions = [json.loads(r['by_action']) for r in sources]
            row = dict(layer, candidates_per_source=dist([int(r['candidates']) for r in sources]),
                       by_action=[sum(a[i] for a in actions) for i in range(len(actions[0]))],
                       next_frontier=layer['accepted'])
            if 'device' in current:
                fused = current['device']['fused_layers'][d-1]
                profile_result = json.loads((prior/f'nvprof-{model}-01-gpu/result.json').read_text())
                gpu_layer = profile_result['layers'][d-1]
                row.update(fused, fused_fraction_of_profile_layer=fused['seconds']*1000/gpu_layer['wall_ms'],
                           profile_layer_ms=gpu_layer['wall_ms'],
                           host_profile=host_profile[d],
                           cpu_wall_ms=current['timing']['cpu']['layers'][str(d)]['wall_ms'],
                           gpu_wall_ms=current['timing']['gpu']['layers'][str(d)]['wall_ms'])
            item['layers'].append(row)
            layer_csv.append(dict(model=model, depth=d, sources=row['sources'],
                candidates=row['candidates'], accepted=row['accepted'], next_frontier=row['next_frontier'],
                candidates_median=row['candidates_per_source']['median'], candidates_p95=row['candidates_per_source']['p95'],
                candidates_max=row['candidates_per_source']['maximum'],
                bytes_per_candidate=row['bytes_per_candidate'], depth_max=row['max_value_depth'],
                fused_ms=row.get('seconds', 0)*1000 if 'seconds' in row else 'UNKNOWN',
                fused_fraction_of_layer=row.get('fused_fraction_of_profile_layer', 'UNKNOWN')))
        confirmation = {}
        for mode in ('cpu', 'gpu'):
            paths = sorted(root.glob(f'confirm-{model}-*-{mode}/result.json'))
            confirmation[mode] = [json.loads(p.read_text()) for p in paths]
        item['confirmation'] = confirmation
        item['confirmation_summary'] = {mode: dist([r['wall_seconds'] for r in rows])
                                        for mode, rows in confirmation.items()}
        for layer in item['layers']:
            d = layer['depth']
            for mode, records in confirmation.items():
                for record in records:
                    if not record['complete'] or len(record['layers']) != len(item['layers']):
                        raise ValueError('Incomplete ordinary confirmation')
                    actual = record['layers'][d-1]
                    if (actual['sources'], actual['generated'], actual['accepted']) != (
                            layer['sources'], layer['candidates'], layer['accepted']):
                        raise ValueError('Ordinary counters differ from reference workload')
                layer['ordinary_'+mode+'_wall_ms'] = dist([r['layers'][d-1]['wall_ms'] for r in records])
                layer['ordinary_'+mode+'_candidates_per_second'] = dist([
                    r['layers'][d-1]['generated']*1000/r['layers'][d-1]['wall_ms'] for r in records])
            csv_row = next(r for r in layer_csv if r['model']==model and r['depth']==d)
            for mode in ('cpu', 'gpu'):
                wall = layer['ordinary_'+mode+'_wall_ms']
                throughput = layer['ordinary_'+mode+'_candidates_per_second']
                csv_row[mode+'_layer_wall_ms'] = wall['median'] if wall else 'UNKNOWN'
                csv_row[mode+'_candidates_per_second'] = throughput['median'] if throughput else 'UNKNOWN'
        signatures = None
        for path in sorted(root.glob(f'factor-{model}-*-*/rows.tsv')):
            rows, groups = factor_rows(path.parent)
            if {key[0] for key in groups} != {r['depth'] for r in current['workload']}:
                raise ValueError('Replay does not cover the fixture depths')
            this_signature = {(r['depth'], r['repeat'], r['mode'], r['index']):
                              (r['id'], r['fp'], r['digest'], r['cpu_fp']) for r in rows}
            if signatures is None:
                signatures = this_signature
            elif signatures != this_signature:
                raise ValueError('Native outputs differ across processes/observer modes')
            for (depth, repeat, mode), records in groups.items():
                observe = int(path.parent.name[-1])
                item['isolation'].append(dict(process=path.parent.name, depth=depth, repeat=repeat,
                    mode=mode, observation=observe, event_ms=float(records[0]['event_ms']),
                    compare_calls=dist([int(r['compare_calls']) for r in records]) if observe else None,
                    fp_compares=dist([int(r['fp_compares']) for r in records]) if observe else None,
                    digest_compares=dist([int(r['digest_compares']) for r in records]) if observe else None,
                    selection_compares=dist([int(r['selection_compares']) for r in records]) if observe else None,
                    compare_depth=dist([int(r['compare_depth']) for r in records]) if observe else None,
                    lane_cycles=dist([int(r['cycles']) for r in records]),
                    cpu_compatibility_mismatches=sum(r['cpu_equal']=='0' for r in records)))
        item['isolation_summary'] = []
        for d in sorted({r['depth'] for r in item['isolation']}):
            selected = [r for r in item['isolation'] if r['depth'] == d]
            off = [r for r in selected if not r['observation']]
            lookup = {(r['process'], r['repeat'], r['mode']): r for r in off}
            deltas, relative = [], []
            for row in off:
                if row['mode'] != 'pair':
                    continue
                other = lookup[(row['process'], row['repeat'], 'fp_only')]
                deltas.append(row['event_ms'] - other['event_ms'])
                relative.append(1-other['event_ms']/row['event_ms'])
            spans = {f'{mode}_{observe}': dist([r['event_ms'] for r in selected
                     if r['mode'] == mode and r['observation'] == observe])
                     for mode in ('pair', 'fp_only') for observe in (0, 1)}
            observed = [r for r in selected if r['mode']=='pair' and r['observation']]
            full_ms = spans['pair_0']['median']
            with (fixture/'samples.tsv').open() as source:
                metadata = [r for r in csv.DictReader(source, delimiter='\t') if int(r['depth']) == d]
            repeated_bytes = sum(int(metadata[i % len(metadata)]['bytes']) for i in range(512))
            item['isolation_summary'].append(dict(depth=d, spans=spans,
                paired_delta_ms=dist(deltas), paired_fraction_removed=dist(relative),
                observation_overhead=spans['pair_1']['median']/full_ms-1,
                pair_us_per_candidate=full_ms*1000/512,
                pair_ns_per_logical_byte=full_ms*1e6/repeated_bytes,
                original_selections=len(metadata), repeated_candidates=512,
                median_compare_calls=statistics.median(r['compare_calls']['median'] for r in observed),
                median_fp_compares=statistics.median(r['fp_compares']['median'] for r in observed),
                median_digest_compares=statistics.median(r['digest_compares']['median'] for r in observed),
                median_selection_compares=statistics.median(r['selection_compares']['median'] for r in observed)))
        summary['models'][model] = item
    save(root/'analysis.json', summary)
    with (root/'layers.csv').open('w') as output:
        writer = csv.DictWriter(output, fieldnames=list(layer_csv[0]))
        writer.writeheader(); writer.writerows(layer_csv)
    commands = []
    for path in sorted(root.glob('*/command.json')):
        result = path.parent/'result.json'
        commands.append(dict(command=str(path), sha256=digest(path),
                             result=json.loads(result.read_text()) if result.is_file() else None))
    save(root/'commands.json', commands)
    telemetry_summary = {}
    for model in args.models:
        points, unknown_names, named_others = [], set(), set()
        for path in root.glob(f'factor-{model}-*-telemetry.jsonl'):
            for line in path.read_text().splitlines():
                sample = json.loads(line)
                for gpu in sample['gpu']['output'].splitlines():
                    cells = [s.strip() for s in gpu.split(',')]
                    if cells[0] == '1':
                        points.append([float(re.search(r'[\d.]+', s)[0]) for s in cells[2:]])
                for process in sample['processes']['output'].splitlines():
                    if 'GPU-6f261a03-be26-9ada-9586-97a95176ce4d' not in process:
                        continue
                    if '[No data]' in process:
                        unknown_names.add(process)
                    elif 'digest-factor/replay' not in process:
                        named_others.add(process)
        metrics = {name: dict(minimum=min(p[i] for p in points), maximum=max(p[i] for p in points))
                   for i, name in enumerate(('temperature_C', 'sm_clock_MHz', 'power_W',
                                             'utilization_percent', 'device_used_MiB'))} if points else {}
        telemetry_summary[model] = dict(samples=len(points), metrics=metrics,
            other_named_gpu1_processes=sorted(named_others), unresolved_process_names=sorted(unknown_names),
            scope='Replay-only device accounting; ordered samples, no CUDA-event timestamp alignment')
    save(root/'telemetry-summary.json', telemetry_summary)
    print('ANALYSIS', len(layer_csv), 'layers', len(commands), 'commands')


if __name__ == '__main__':
    main()
