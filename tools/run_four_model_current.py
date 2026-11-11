#!/usr/bin/env python3
"""Finite original-config experiments against an explicitly selected current JAR.

No retries, backend substitutions, model edits, or unbounded exploration.
Historical artifacts are deliberately not selected by this runner.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import statistics
import subprocess
import time

REPO = Path(__file__).resolve().parents[1]
JDK = Path('/usr/local/jdk/jdk-12/bin')
JAR = REPO / 'tlatools/org.lamport.tlatools/dist/tla2tools.jar'
MODELS = {
    'Dijkstra': ('Dijkstra', 'MC', 'MC', 12),
    'KVStore': ('KVStore', 'MCKVsnap', 'MCKVsnap', 8),
    'CoffeeCan': ('CoffeeCan', 'CoffeeCan', 'CoffeeCan3000Beans', 1),
    'MultiPaxos': ('MultiPaxos-SMR', 'MultiPaxos_MC', 'MultiPaxos_MC', 12),
}
PROPS = {
    'tlc.gpu.generic.execution.profile': 'checked-auto',
    'tlc.gpu.checked.semantic.backend': 'unified',
    'tlc.gpu.generic.execution.report': 'true',
    'tlc.gpu.generic.frontier': 'gpu-segmented',
    'tlc.gpu.generic.drain': 'false',
    'tlc.gpu.generic.gc.enabled': 'false',
    'tlc.gpu.generic.batch.states': '65536',
    'tlc.gpu.generic.frontier.segment.max.states': '131072',
    'tlc.gpu.generic.gpu.segment.accepted.max.states': '262144',
    'tlc.gpu.generic.gpu.segment.output.max.states': '131072',
    'tlc.gpu.generic.gpu.segment.output.heap.words': '4194304',
    'tlc.gpu.generic.gpu.segment.share.capacity': '262144',
    'tlc.gpu.generic.stack.bytes': '98304',
    'tlc.gpu.generic.max.states': '131072',
    'tlc.gpu.generic.hash.capacity': '1048576',
    'tlc.gpu.generic.heap.extra.words': '33554432',
    'tlc.gpu.checked.edge.max.states': '262144',
    'tlc.gpu.checked.live.direct': 'true',
    'tlc.gpu.checked.live.scc': 'cpu',
    'tlc.gpu.checked.live.trim': 'cpu',
}


def digest(path):
    with Path(path).open('rb') as source:
        h = hashlib.sha256()
        for block in iter(lambda: source.read(1048576), b''):
            h.update(block)
        return h.hexdigest()


def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + '\n')


def run(root, name, command, env, timeout):
    directory = root / name
    directory.mkdir()
    save(directory / 'command.json', {
        'argv': list(map(str, command)), 'cwd': str(REPO), 'timeout_seconds': timeout,
        'environment': {k: v for k, v in env.items() if k in (
            'CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH', 'LC_ALL', 'TMPDIR')
            or k.startswith('TLC_GPU_')},
    })
    (directory / 'command.sh').write_text(shlex.join(list(map(str, command))) + '\n')
    started = time.monotonic()
    with (directory / 'run.log').open('wb') as log:
        child = subprocess.Popen(list(map(str, command)), cwd=REPO, env=env,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            code = 124
    log = (directory / 'run.log').read_text(errors='replace')
    layers = [dict(zip(('depth', 'sources', 'generated', 'accepted', 'distinct', 'wall_ms'),
                      list(map(int, m[:5])) + [float(m[5])])) for m in re.findall(
        r'WORKLOAD_LAYER depth=(\d+) sources=(\d+) generated=(\d+) accepted=(\d+) distinct=(\d+) wall_ms=([\d.]+)', log)]
    row = dict(name=name, exit_code=code, wall_seconds=time.monotonic() - started,
               layers=layers, complete=code == 0 and 'WORKLOAD_BOUNDED_COMPLETE' in log,
               contract=next((x for x in log.splitlines() if x.startswith('WORKLOAD_CONTRACT')), None))
    save(directory / 'result.json', row)
    print(name, code, round(row['wall_seconds'], 3), flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--stage', choices=('prepare', 'compile-details', 'probe', 'smoke', 'bench', 'fixtures', 'cpu-phases', 'accepted', 'memcheck', 'initcheck', 'nvprof'), required=True)
    ap.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    ap.add_argument('--device', default='1')
    ap.add_argument('--depth', type=int, choices=range(1, 13))
    ap.add_argument('--tag')
    args = ap.parse_args()
    out = args.out.resolve()
    if not str(out).startswith('/data/tmp/'):
        raise ValueError('Evidence must be outside the checkout under /data/tmp')
    out.mkdir(exist_ok=True)
    (out / 'classes').mkdir(exist_ok=True)
    cp = str(out / 'classes') + ':' + str(JAR)
    env = dict(os.environ)
    for k in list(env):
        if k.startswith('TLC_GPU_') or k in ('JAVA_TOOL_OPTIONS', 'JDK_JAVA_OPTIONS', '_JAVA_OPTIONS', 'CLASSPATH'):
            env.pop(k)
    env.update(CUDA_VISIBLE_DEVICES=args.device, LC_ALL='C', TMPDIR=str(out),
               LD_LIBRARY_PATH='/usr/local/cuda-12.4/lib64:' + str(REPO) + ':' + env.get('LD_LIBRARY_PATH', ''))
    if args.stage == 'compile-details':
        source = REPO/'tools/GpuCurrentFrontierOracle.java'
        row = run(out, args.tag or 'javac-details', [JDK/'javac', '-source', '8', '-target', '8', '-implicit:none',
                  '-sourcepath', '', '-cp', cp, '-d', out/'classes', source], env, 60)
        raise SystemExit(row['exit_code'])
    if args.stage == 'prepare':
        inputs = [JAR, REPO/'libtlc_gpu_checked_semantic.so', Path(__file__)]
        inputs += list((REPO/'tlatools/org.lamport.tlatools/src/tlc2/tool/gpu').glob('*.cu'))
        for folder, _, _, _ in MODELS.values():
            inputs += [p for p in (REPO/'experiment/simple'/folder).rglob('*') if p.suffix in ('.tla', '.cfg')]
        helpers = [REPO/'tools'/n for n in ('GpuModelWorkloadProbe.java', 'GpuModelCanonicalFixture.java', 'GpuModelCpuPhases.java')]
        inputs += helpers
        save(out/'manifest.json', dict(hashes={str(p): digest(p) for p in inputs}, properties=PROPS,
            revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
            protocol='3 independent AB/BA/AB pairs; no sample discarded; timeout300s; finite only',
            scope='Bounded custom driver; temporal labels/graph retained; no final temporal decision'))
        row = run(out, 'javac-current', [JDK/'javac', '-source', '8', '-target', '8', '-implicit:none',
                  '-sourcepath', '', '-cp', JAR, '-d', out/'classes'] + helpers, env, 60)
        raise SystemExit(row['exit_code'])
    rows = []
    for model in args.models:
        folder, module, cfg, limit = MODELS[model]
        modes = ['cpu', 'gpu', 'gpu', 'cpu', 'cpu', 'gpu'] if args.stage == 'bench' else ['probe']
        if args.stage == 'accepted':
            modes = ['cpu', 'gpu']
        if args.stage in ('smoke', 'memcheck', 'initcheck', 'nvprof'):
            modes = ['gpu']
        for index, mode in enumerate(modes, 1):
            name = '%s-%s-%02d-%s' % (args.tag or args.stage, model, index, mode)
            directory = out/name/'output'
            settings = dict(PROPS, **{'java.library.path': str(REPO), 'java.io.tmpdir': str(out),
                'tlc.gpu.checked.performance.report': str(args.stage == 'nvprof').lower()})
            depth = 1 if args.stage in ('smoke', 'memcheck') else limit
            if args.depth is not None:
                depth = args.depth
            cmd = [JDK/'java', '-Xms128m', '-Xmx4g', '-XX:+UseParallelGC']
            cmd += ['-D%s=%s' % (k, v) for k, v in settings.items()]
            cmd += ['-cp', cp]
            if args.stage == 'accepted':
                cmd += ['tlc2.tool.gpu.GpuCurrentFrontierOracle', mode, REPO/'experiment/simple'/folder,
                        module, cfg, str(depth), directory]
            elif args.stage == 'fixtures':
                cmd += ['tlc2.tool.gpu.GpuModelCanonicalFixture', REPO/'experiment/simple'/folder,
                        module, cfg, str(4 if model == 'CoffeeCan' else limit), directory]
            elif args.stage == 'cpu-phases':
                cmd += ['tlc2.tool.gpu.GpuModelCpuPhases', REPO/'experiment/simple'/folder, module, cfg, str(limit), directory]
            else:
                cmd += ['tlc2.tool.gpu.GpuModelWorkloadProbe', mode, REPO/'experiment/simple'/folder,
                        module, cfg, str(depth), directory]
            if args.stage in ('memcheck', 'initcheck'):
                cmd = ['/usr/local/cuda-12.4/bin/compute-sanitizer', '--tool', args.stage,
                       '--error-exitcode', '99', '--leak-check', 'full'] + cmd
            if args.stage == 'nvprof':
                cmd = ['/usr/local/cuda-12.4/bin/nvprof', '--print-gpu-trace', '--csv'] + cmd
            row = run(out, name, cmd, env, 600 if args.stage == 'nvprof' else 300)
            rows.append(row)
            save(out/((args.tag or args.stage)+'-results.json'), rows)
            if row['exit_code']:
                break
    if args.stage == 'bench':
        summary = {}
        for model in args.models:
            summary[model] = {}
            for mode in ('cpu', 'gpu'):
                samples = [r['wall_seconds'] for r in rows if r['name'].startswith('bench-'+model+'-')
                           and r['name'].endswith('-'+mode) and r['complete']]
                summary[model][mode] = dict(samples=samples, median=statistics.median(samples) if samples else None)
        save(out/'benchmark-summary.json', summary)


if __name__ == '__main__':
    main()
