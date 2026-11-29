#!/usr/bin/env python3
"""Save commands for pending GPU gates; optionally run fresh pure-CPU references.

Does not execute GPU plans. NOT_RUN is never converted to a pass. All benchmark
orders are fixed before future execution; candidate selection is still pending.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

REPO = Path(__file__).resolve().parents[2]
OLD = Path('/data/tmp/nano-recursion-20261115')
ACCEPTED = OLD / 'candidate-compaction-abort'
JAVA = '/usr/local/jdk/jdk-12/bin/java'


def environment(output, native, blocks=None, observe=False):
    values = dict(LC_ALL='C', TMPDIR=str(output), CUDA_VISIBLE_DEVICES='1',
                  LD_LIBRARY_PATH='/usr/local/cuda-12.4/lib64:' + str(native))
    if blocks is not None:
        values['TLC_GPU_RECURSIVE_BLOCKS'] = str(blocks)
    if observe:
        values['TLC_GPU_TIMELINE'] = '1'
    return values


def command(root, name, product, blocks=None, observe=False, layers=None, sanitizer=None, oracle=False):
    old = json.loads((OLD / 'candidate-medium-performance/5-candidate/command.json').read_text())
    argv = old['argv'][2:]  # remove time wrapper; restored for ordinary complete runs
    output = root / 'pending-gpu' / name
    library = ACCEPTED / 'native' if product == 'baseline' else root / product / 'native'
    jar = ACCEPTED / 'current.jar' if product == 'baseline' else root / product / 'current.jar'
    argv = [('-Djava.library.path=' + str(library)) if x.startswith('-Djava.library.path=') else
            '-Djava.io.tmpdir=' + str(output) if x.startswith('-Djava.io.tmpdir=') else x for x in argv]
    cp_index = argv.index('-cp') + 1
    pieces = argv[cp_index].split(':')
    pieces = [str(jar) if x.endswith('/final10/current.jar') else x for x in pieces]
    if observe:
        argv.insert(1, '-Dtlc.gpu.checked.timeline=true')
        cp_index += 1
    if layers is not None or oracle:
        pieces.insert(0, str(OLD / 'driver'))
    argv[cp_index] = ':'.join(pieces)
    if layers is not None:
        argv = argv[:argv.index('tlc2.TLC')] + ['tlc2.tool.gpu.GpuRecursionLayerProbe',
                str(REPO / 'experiment/middle/Nano'), 'MCNano', 'MCNanoMedium', str(layers), str(output / 'probe')]
    elif oracle:
        # This preexisting observation JAR independently enumerates every CPU
        # successor of each full GPU representative. It does not drive visited.
        argv[cp_index] = argv[cp_index].replace(str(jar), str(OLD / 'edge-audit-java/current.jar'))
        argv = argv[:argv.index('tlc2.TLC')] + ['tlc2.tool.gpu.GpuRecursiveEdgeAudit',
                str(REPO / 'experiment/middle/Nano'), 'MCNano', 'MCNanoMedium']
    else:
        argv[argv.index('-metadir') + 1] = str(output / 'states')
        argv = ['/usr/bin/time', '-v'] + argv
    if sanitizer:
        argv = ['/usr/local/cuda-12.4/bin/compute-sanitizer', '--tool', sanitizer,
                '--error-exitcode', '86'] + argv
    return dict(name=name, status='NOT_RUN_GPU_UNAVAILABLE', argv=argv, cwd=str(REPO),
                env=environment(output, library, blocks, observe), output=str(output),
                full_model_requested=layers is None, full_model_verified=False,
                gates='observer completeness/overhead and oracle/sanitizers before performance acceptance')


def plans(root):
    rows = [command(root, 'baseline-observer-full', 'observer', observe=True),
            command(root, 'baseline-observer-disabled-full', 'observer'),
            command(root, 'baseline-unobserved-full', 'baseline')]
    for blocks in [8, 16, 32, 64]:
        rows.append(command(root, f'launch-{blocks}-bounded6', 'launch-experiment', blocks, layers=6))
        rows.append(command(root, f'launch-{blocks}-profile6', 'launch-observer', blocks, observe=True, layers=6))
        rows.append(command(root, f'launch-{blocks}-profile10', 'launch-observer', blocks, observe=True, layers=10))
        for tool in ['memcheck', 'initcheck', 'racecheck', 'synccheck']:
            rows.append(command(root, f'launch-{blocks}-{tool}', 'launch-experiment', blocks, layers=6, sanitizer=tool))
        rows.append(command(root, f'launch-{blocks}-edge-oracle', 'launch-experiment', blocks, oracle=True))
        # Exactly AB/BA/AB; every member is a new process and a complete run.
        order = [('A', True), ('B', True), ('A', False), ('B', False),
                 ('B', False), ('A', False), ('A', False), ('B', False)]
        for i, (version, warmup) in enumerate(order):
            row = command(root, f'launch-{blocks}-pair-{i}-{version}',
                          'baseline' if version == 'A' else 'launch-experiment',
                          None if version == 'A' else blocks)
            row.update(warmup=warmup, series_blocks=blocks, version=version)
            rows.append(row)
    result = dict(schema=1, gpu_execution_authorized_but_unavailable=True,
                  candidate_selection='PENDING_EVIDENCE', ordinary_order='warm A/B, AB/BA/AB',
                  observer_overhead='compare observer disabled/enabled against baseline before ranking',
                  required_additional_gates=['recursive/primed/VIEW/capacity/fail-stop regression methods',
                       'targeted nonrecursive full-workload comparisons if candidate selected',
                       'resource sampling and explicit time/RSS/disk/arena limits for each executed plan'],
                  plans=rows)
    (root / 'pending-gpu-plans.json').write_text(json.dumps(result, indent=2) + '\n')
    print('pending GPU plans', len(rows), flush=True)


def cpu_references(root, output_name='cpu-reference'):
    if Path(output_name).name != output_name or output_name in ('', '.', '..'):
        raise ValueError('CPU output name must be a fresh directory name')
    base = root / output_name
    base.mkdir(exist_ok=False)
    cases = [('medium', REPO / 'experiment/middle/Nano/MCNano.tla',
              REPO / 'experiment/middle/Nano/MCNanoMedium.cfg', 0)]
    for cfg, status in [('GGpuRecursiveValues', 0), ('GGpuRecursiveValuesView', 0),
                        ('GGpuRecursiveValuesLive', 0), ('GGpuRecursiveValuesLiveViolation', 13),
                        ('GGpuRecursiveValuesViolation', 12), ('GGpuPrimedLazyFilters', 0),
                        ('GGpuRecursiveBoundRecords', 0)]:
        module = ('GGpuPrimedLazyFilters' if cfg.startswith('GGpuPrimed') else
                  'GGpuRecursiveBoundRecords' if cfg == 'GGpuRecursiveBoundRecords' else 'GGpuRecursiveValues')
        cases.append((cfg, REPO / 'gpu_generic_tests' / (module + '.tla'),
                      REPO / 'gpu_generic_tests' / (cfg + '.cfg'), status))
    env = {k: v for k, v in os.environ.items() if not k.startswith('TLC_GPU_')
           and k not in ['JAVA_TOOL_OPTIONS', 'JDK_JAVA_OPTIONS', '_JAVA_OPTIONS', 'CLASSPATH']}
    env['LC_ALL'] = 'C'
    reference = json.loads((OLD / 'candidate-medium-performance/9-cpu/command.json').read_text())['argv']
    historical_cp = reference[reference.index('-cp') + 1].split(':')
    libraries = [p for p in historical_cp if p.startswith(str(REPO / 'tlatools/org.lamport.tlatools/lib') + '/')]
    assert libraries and all(Path(p).is_file() for p in libraries), 'missing CPU reference dependencies'
    classpath = ':'.join([str(ACCEPTED / 'current.jar')] + libraries)
    results = []
    for name, model, cfg, expected in cases:
        out = base / name
        out.mkdir()
        cmd = [JAVA, '-Xms128m', '-Xmx4g', '-XX:+UseParallelGC', '-cp', classpath, 'tlc2.TLC',
               '-workers', '1', '-fp', '80', '-seed', '1', '-checkpoint', '0',
               '-metadir', str(out / 'states'), '-config', str(cfg), str(model)]
        (out / 'command.json').write_text(json.dumps(dict(argv=cmd, cwd=str(REPO),
                  env_override={'LC_ALL': 'C'}, expected_exit=expected, timeout_seconds=180,
                  purpose='fresh pure CPU semantic reference; concurrent compilation, not a performance sample'), indent=2))
        begin = time.monotonic()
        with (out / 'run.log').open('w') as log:
            completed = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180)
        result = dict(name=name, exit_code=completed.returncode, expected_exit=expected,
                      matches_expected=completed.returncode == expected,
                      seconds_not_benchmark=time.monotonic() - begin,
                      jar_sha256=hashlib.sha256((ACCEPTED / 'current.jar').read_bytes()).hexdigest(),
                      model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                      cfg_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest())
        results.append(result)
        (base / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
        print(name, result['exit_code'], flush=True)
    return all(r['matches_expected'] for r in results)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--run-cpu', action='store_true')
    p.add_argument('--cpu-output-name', default='cpu-reference')
    a = p.parse_args()
    plans(a.root.resolve())
    if a.run_cpu:
        raise SystemExit(0 if cpu_references(a.root.resolve(), a.cpu_output_name) else 1)
