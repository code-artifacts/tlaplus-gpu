#!/usr/bin/env python3
"""Original simple-model GPU identity comparison, with evidence under /data.

Never edits a model or a production artifact. No MultiPaxos command is generated.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shlex
import shutil
import signal
import statistics
import random
import subprocess
import time

REPO = Path(__file__).resolve().parents[2]
BUILD = Path('/data/tmp/tlc-fingerprint-presort-20261120.b8vksyzk')
JAVA = Path('/usr/local/jdk/jdk-12/bin/java')
MODELS = {
    'Dijkstra': ('MC', 'MC'),
    'KVStore': ('MCKVsnap', 'MCKVsnap'),
    'CoffeeCan': ('CoffeeCan', 'CoffeeCan3000Beans'),
    'GpuRecursionProfile': ('GpuRecursionProfile', 'GpuRecursionProfile'),
}
PROPS = {
    'tlc2.TLCGlobals.useGPU': 'true',
    'tlc.gpu.generic.force': 'true',
    'tlc.gpu.generic.execution.profile': 'checked-auto',
    'tlc.gpu.checked.semantic.backend': 'unified',
    'tlc.gpu.checked.fingerprint.traversal': 'cursor',
    'tlc.gpu.generic.execution.report': 'true',
    'tlc.gpu.checked.performance.report': 'true',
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
    'tlc.gpu.generic.hash.capacity': '16777216',
    'tlc.gpu.generic.heap.extra.words': '33554432',
    'tlc.gpu.checked.edge.max.states': '1048576',
    'tlc.gpu.checked.live.direct': 'true',
    'tlc.gpu.checked.live.scc': 'cpu',
    'tlc.gpu.checked.live.trim': 'cpu',
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def output(argv):
    return subprocess.check_output(argv, cwd=REPO, text=True).strip()


def environment(out):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith('TLC_GPU_') and k not in (
               'JAVA_TOOL_OPTIONS', 'JDK_JAVA_OPTIONS', '_JAVA_OPTIONS', 'CLASSPATH',
               'LD_PRELOAD', 'CUDA_INJECTION64_PATH', 'CUDA_LAUNCH_BLOCKING', 'TLC_SHARED_TRACE_DIR')}
    env.update(LC_ALL='C', CUDA_VISIBLE_DEVICES='1', TMPDIR=str(out),
               LD_LIBRARY_PATH='/usr/local/cuda-12.4/lib64:' + str(out/'native'))
    return env


def prepare(out, full_cursor=False, generation_limit=0):
    out.mkdir(parents=True, exist_ok=False)
    (out/'native').mkdir()
    build = Path('/data/tmp/tlc-fingerprint-cursor-20261119.mwwgk3rl') if full_cursor else BUILD
    shutil.copy2(build/'current.jar', out/'current.jar')
    library = build/('candidate/libtlc_gpu_checked_semantic.so' if full_cursor else 'native-relinked/libtlc_gpu_checked_semantic.so')
    shutil.copy2(library, out/'native')
    src = REPO/'tlatools/org.lamport.tlatools/src'
    shutil.copytree(src, out/'source')
    deps = sorted((REPO/'tlatools/org.lamport.tlatools/lib').rglob('*.jar'))
    inputs = {str(p): digest(p) for p in deps}
    for model in MODELS:
        for p in sorted((REPO/'experiment/simple'/model).rglob('*')):
            if p.is_file() and p.suffix in ('.cfg', '.tla'):
                inputs[str(p)] = digest(p)
    protected = [REPO/'libtlc_gpu.so', REPO/'libtlc_gpu_checked_semantic.so',
                 REPO/'tlatools/org.lamport.tlatools/dist/tla2tools.jar']
    save(out/'manifest.json', dict(head=output(['git', 'rev-parse', 'HEAD']),
         branch=output(['git', 'rev-parse', '--abbrev-ref', 'HEAD']),
         protected={str(p): digest(p) for p in protected}, inputs=inputs,
         source={str(p.relative_to(src)): digest(p) for p in src.rglob('*') if p.is_file()},
         artifacts={str(p.relative_to(out)): digest(p) for p in
                    (out/'current.jar', out/'native/libtlc_gpu_checked_semantic.so')},
         provenance=('Full-entry O3 sm60 frozen cursor source at '+str(build/'candidate/source')
                     if full_cursor else 'O3 sm60 restricted-entry cursor/presort build at '+str(build)),
         full_cursor=full_cursor, artifact_origin=str(build),
         dependencies=list(map(str, deps))))
    for name, argv in [('status', ['git', 'status', '--short', '--branch']),
                       ('diff', ['git', 'diff', '--binary']),
                       ('index', ['git', 'diff', '--cached', '--binary']),
                       ('device', ['nvidia-smi', '-q']), ('space', ['df', '-h', '/data']),
                       ('memory', ['free', '-h']), ('java', [JAVA, '-version'])]:
        p = subprocess.run(argv, cwd=REPO, capture_output=True)
        (out/(name+'.txt')).write_bytes(p.stdout+p.stderr)
    properties = dict(PROPS)
    if generation_limit:
        properties['tlc.gpu.generic.gpu.segment.generation.max.states'] = str(generation_limit)
    save(out/'plan.json', dict(properties=properties, models=MODELS,
         comparison='A cursor+fp64-digest versus B cursor+normalized64; all files on /data.',
         order=['AB', 'BA']*3, pairs=6, heap='-Xms512m -Xmx32g -XX:+UseParallelGC',
         run_timeout_seconds=600, minimum_disk_free_gib=128, per_run_output_quota_gib=16,
         process_tree_rss_limit_gib=48,
         failure='No retries with higher limits. Failed/rejected modes excluded from speedup claims.',
         checks='Original config and default deadlock enabled. Full production includes temporal decision. '
                'Separate exact accepted-state evidence is required before performance interpretation.',
         inference='All samples kept. Improvement requires process median reduction and paired '
                   'bootstrap upper 95% relative-difference bound below zero; otherwise INCONCLUSIVE.'))


def argv_for(out, run, model, mode, kind):
    manifest = json.loads((out/'manifest.json').read_text())
    props = dict(json.loads((out/'plan.json').read_text())['properties'], **{'java.library.path': str(out/'native'),
                          'java.io.tmpdir': str(run/'tmp'),
                          'tlc.gpu.checked.identity': mode})
    if mode == 'cpu':
        props['tlc2.TLCGlobals.useGPU'] = 'false'
        props['tlc.gpu.checked.identity'] = 'fp64-digest'
    if kind == 'trace':
        props['tlc.gpu.checked.fingerprint.trace'] = 'true'
        props['tlc.gpu.checked.visited.layout.report'] = 'true'
    if kind == 'exact':
        props.update({'tlc.validation.dump.dir': str(run/'values'),
                      'tlc.validation.dump.format': 'states'})
    cp = ':'.join([str(out/'current.jar')] + manifest['dependencies'])
    module, cfg = MODELS[model]
    return [str(JAVA), '-Xms512m', '-Xmx32g', '-XX:+UseParallelGC',
            *('-D'+k+'='+v for k, v in props.items()), '-cp', cp, 'tlc2.TLC',
            '-workers', '1', '-fp', '80', '-seed', '-4330492216481199137',
            '-checkpoint', '0', '-metadir', str(run/'states'),
            '-config', str(REPO/'experiment/simple'/model/(cfg+'.cfg')),
            '-modelcheck', str(REPO/'experiment/simple'/model/(module+'.tla'))]


def tree_rss(pid):
    rows = subprocess.check_output(['ps', '-eo', 'pid,ppid,rss'], text=True)
    table = {int(a): (int(b), int(c)) for a, b, c in (s.split() for s in rows.splitlines()[1:])}
    descendants = {pid}
    while True:
        new = {p for p, (parent, _) in table.items() if parent in descendants}
        if new.issubset(descendants):
            break
        descendants.update(new)
    return sum(table.get(p, (0, 0))[1] for p in descendants)*1024


def file_bytes(root):
    total = 0
    for path in root.rglob('*'):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            pass
    return total


def run_case(out, model, mode, label, kind='normal', timeout=600):
    processes = output(['nvidia-smi', '-i', '1', '--query-compute-apps=pid', '--format=csv,noheader,nounits'])
    if processes:
        raise RuntimeError('GPU1 busy: '+processes)
    if shutil.disk_usage(out).free < 128*(1 << 30):
        raise RuntimeError('/data preflight: less than 128 GiB free')
    run = out/'runs'/model/label
    run.mkdir(parents=True, exist_ok=False)
    (run/'tmp').mkdir()
    env = environment(run/'tmp')
    removed = sorted(set(os.environ)-set(env))
    argv = argv_for(out, run, model, mode, kind)
    save(run/'command.json', dict(argv=argv, cwd=str(REPO),
         environment={k: env[k] for k in ('CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH', 'TMPDIR', 'LC_ALL')},
         unset_environment=removed, timeout_seconds=timeout, kind=kind))
    (run/'command.sh').write_text('cd '+shlex.quote(str(REPO))+'\n'+
        shlex.join(['env', *[item for key in removed for item in ('-u', key)],
                    *[k+'='+env[k] for k in ('CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH', 'TMPDIR', 'LC_ALL')], *argv])+'\n')
    def limit_output():
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 30, 16 << 30))
    observations = []
    reason = None
    started = time.monotonic()
    with (run/'run.log').open('wb') as log:
        child = subprocess.Popen(argv, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, preexec_fn=limit_output)
        while child.poll() is None:
            elapsed = time.monotonic()-started
            rss = tree_rss(child.pid)
            size = file_bytes(run)
            free = shutil.disk_usage(out).free
            observations.append(dict(seconds=elapsed, tree_rss_bytes=rss, files_bytes=size, disk_free_bytes=free))
            if elapsed > timeout:
                reason = 'TIMEOUT'
            elif rss > 48 << 30:
                reason = 'PROCESS_TREE_RSS_LIMIT'
            elif size > 16 << 30:
                reason = 'OUTPUT_QUOTA'
            elif free < 128 << 30:
                reason = 'DISK_FREE_LIMIT'
            if reason:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                break
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
    wall = time.monotonic()-started
    text = (run/'run.log').read_text(errors='replace')
    counts = re.findall(r'([\d,]+) states generated, ([\d,]+) distinct states found, ([\d,]+) states left on queue', text)
    count = dict(zip(('generated', 'distinct', 'queue'), map(lambda n: int(n.replace(',', '')), counts[-1]))) if counts else {}
    layers = []
    for depth, native, check, wait, layer in re.findall(
            r'GPU checked layer timing: depth=(\d+),.*?nativeWallMs=([\d.E+-]+), acceptedCheckWallMs=([\d.E+-]+), csrWaitWallMs=([\d.E+-]+), layerWallMs=([\d.E+-]+)', text):
        layers.append(dict(depth=int(depth), native_ms=float(native), check_ms=float(check),
                           csr_wait_ms=float(wait), wall_ms=float(layer)))
    progress = [dict(depth=int(d), frontier=int(f), generated=int(g), distinct=int(n)) for d, f, g, n in re.findall(
        r'GPU progress: .*?depth=(\d+), frontier=(\d+), generated=(\d+), distinct=(\d+)', text)]
    backend_ok = mode == 'cpu' or bool(re.search(r'backend=CHECKED_AUTO_UNIFIED\b', text))
    complete = child.returncode == 0 and 'Model checking completed. No error has been found.' in text and count.get('queue') == 0 and backend_ok
    result = dict(model=model, mode=mode, label=label, kind=kind, exit_code=child.returncode,
                  wall_seconds=wall, stop_reason=reason, complete=complete, counts=count,
                  layers=layers, progress=progress,
                  layer_seconds=sum(r['wall_ms'] for r in layers)/1000,
                  peak_tree_rss_bytes=max((r['tree_rss_bytes'] for r in observations), default=0),
                  peak_files_bytes=max((r['files_bytes'] for r in observations), default=0),
                  log_sha256=digest(run/'run.log'),
                  contract=[s for s in text.splitlines() if s.startswith(('GPU semantic backend:', 'GPU fingerprint traversal:', 'GPU visited layout', 'GPU CSR direct liveness:'))])
    result['gpu_after_exit'] = output(['nvidia-smi', '-i', '1',
        '--query-gpu=uuid,memory.used,temperature.gpu,clocks.sm,power.draw', '--format=csv,noheader,nounits'])
    save(run/'observations.json', observations)
    save(run/'result.json', result)
    print(json.dumps({k: result[k] for k in ('model', 'mode', 'label', 'exit_code',
          'wall_seconds', 'complete', 'counts', 'layer_seconds', 'stop_reason')}, ensure_ascii=False), flush=True)
    return result


def compare_values(out, model, prefix='exact'):
    runs = out/'runs'/model
    roots = [runs/(prefix+'-'+m) for m in ('cpu', 'fp64-digest', 'normalized64')]
    for root in roots:
        if not json.loads((root/'result.json').read_text())['complete']:
            raise RuntimeError('Incomplete exact run: '+str(root))
    files = [sorted(p.name for p in (r/'values').glob('*.states')) for r in roots]
    if not files[0] or files[1:] != [files[0], files[0]]:
        raise RuntimeError('Exact layer files missing or extra')
    checks = []
    for name in files[0]:
        paths = []
        for root in roots:
            source = root/'values'/name
            target = source.with_suffix('.sorted')
            with target.open('xb') as stream:
                subprocess.run(['sort', '-S', '128M', '-T', str(root/'tmp'), str(source)],
                               env=environment(root/'tmp'), stdout=stream, check=True, timeout=600)
            paths.append(target)
        for target in paths[1:]:
            subprocess.run(['cmp', '-s', str(paths[0]), str(target)], check=True)
        with paths[0].open('rb') as f:
            records = sum(1 for _ in f)
        checks.append(dict(layer=name, records=records, exact_byte_comparison='PASS',
                           sorted_sha256={str(p): digest(p) for p in paths}))
    result = dict(status='PASS', full_accepted_semantic_values=True,
                  previsited_candidate_multiset='NOT_VALIDATED', layers=checks)
    records = sum(row['records'] for row in checks)
    for root in roots:
        expected = json.loads((root/'result.json').read_text())['counts']['distinct']
        if records != expected:
            raise RuntimeError('Incomplete accepted dump: %d != %d' % (records, expected))
    result['total_records'] = records
    result['sort_command'] = ['sort', '-S', '128M', '-T', 'RUN/tmp', 'RAW.states']
    result['comparison_command'] = ['cmp', '-s', 'CPU.sorted', 'GPU.sorted']
    save(out/(model+'-exact.json'), result)
    return result


def gates(out, model, prefix='exact'):
    for mode in ('cpu', 'fp64-digest', 'normalized64'):
        result = run_case(out, model, mode, prefix+'-'+mode, 'exact')
        if not result['complete']:
            save(out/(model+'-exact.json'), dict(status='FAIL', first_failure=result))
            return
    compare_values(out, model, prefix)


def bench(out, model):
    if json.loads((out/(model+'-exact.json')).read_text())['status'] != 'PASS':
        raise RuntimeError('Exact accepted-value gate missing')
    reference = None
    samples = []
    for pair in range(6):
        for mode in (('fp64-digest', 'normalized64') if pair % 2 == 0
                     else ('normalized64', 'fp64-digest')):
            result = run_case(out, model, mode, 'pair-%d-%s' % (pair, mode))
            samples.append(result)
            save(out/(model+'-samples.json'), samples)
            if not result['complete']:
                raise RuntimeError('STOP failed sample; do not raise limits')
            signature = (result['counts'], result['progress'])
            if reference is None:
                reference = signature
            elif signature != reference:
                raise RuntimeError('STOP layer/count mismatch')


def summarize(out, model):
    samples = json.loads((out/(model+'-samples.json')).read_text())
    a = [r for r in samples if r['mode'] == 'fp64-digest']
    b = [r for r in samples if r['mode'] == 'normalized64']
    if len(a) != len(b) or len(a) != 6 or not all(r['complete'] for r in samples):
        raise RuntimeError('Six complete balanced pairs required')
    result = dict(model=model, sample_count=len(samples), metrics={})
    for metric in ('wall_seconds', 'layer_seconds'):
        av = [r[metric] for r in a]
        bv = [r[metric] for r in b]
        paired = [y/x-1 for x, y in zip(av, bv)]
        rng = random.Random(20261125)
        boot = sorted(statistics.median(rng.choices(paired, k=len(paired))) for _ in range(20000))
        upper = boot[int(.95*(len(boot)-1))]
        lower = boot[int(.05*(len(boot)-1))]
        result['metrics'][metric] = dict(a=av, b=bv,
            a_median=statistics.median(av), b_median=statistics.median(bv),
            a_range=[min(av), max(av)], b_range=[min(bv), max(bv)],
            median_relative_change=statistics.median(bv)/statistics.median(av)-1,
            paired_relative_changes=paired, paired_median=statistics.median(paired),
            descriptive_paired_bootstrap_lower95=lower,
            descriptive_paired_bootstrap_upper95=upper,
            status=('IMPROVED' if statistics.median(bv)<statistics.median(av) and upper<0
                    else 'REGRESSED' if statistics.median(bv)>statistics.median(av) and lower>0
                    else 'INCONCLUSIVE'))
    for tag, rows in [('A', a), ('B', b)]:
        seconds = statistics.median(r['wall_seconds'] for r in rows)
        result[tag] = dict(counts=rows[0]['counts'],
            generated_per_second=rows[0]['counts']['generated']/seconds,
            max_tree_rss_bytes=max(r['peak_tree_rss_bytes'] for r in rows),
            max_files_bytes=max(r['peak_files_bytes'] for r in rows))
    save(out/(model+'-summary.json'), result)
    print(json.dumps(result, indent=2), flush=True)


def protect(out):
    manifest = json.loads((out/'manifest.json').read_text())
    source = REPO/'tlatools/org.lamport.tlatools/src'
    changes = {section: [name for name, expected in manifest[section].items()
                        if not Path(name).is_file() or digest(name) != expected]
               for section in ('protected', 'inputs')}
    current = {str(p.relative_to(source)): digest(p) for p in source.rglob('*') if p.is_file()}
    result = dict(changes=changes, current_source_unchanged=current == manifest['source'],
        head_unchanged=output(['git', 'rev-parse', 'HEAD']) == manifest['head'],
        index_unchanged=subprocess.check_output(['git', 'diff', '--cached', '--binary'], cwd=REPO)
                        == (out/'index.txt').read_bytes(),
        artifacts_unchanged=all(digest(out/p) == h for p, h in manifest['artifacts'].items()))
    result['status'] = 'PASS' if not any(changes.values()) and all(
        result[k] for k in ('current_source_unchanged', 'head_unchanged', 'index_unchanged', 'artifacts_unchanged')) else 'FAIL'
    save(out/'protection.json', result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'run', 'gates', 'bench', 'summary', 'protect'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--mode', choices=('fp64-digest', 'normalized64', 'cpu'), default='normalized64')
    parser.add_argument('--label', default='screen')
    parser.add_argument('--kind', choices=('normal', 'exact', 'trace'), default='normal')
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--full-cursor', action='store_true')
    parser.add_argument('--generation-limit', type=int, default=0)
    args = parser.parse_args()
    out = args.out.resolve()
    if not str(out).startswith('/data/'):
        raise ValueError('All evidence and state storage must be on /data')
    if args.stage == 'prepare':
        prepare(out, args.full_cursor, args.generation_limit)
    elif args.stage == 'gates':
        gates(out, args.model, args.label if args.label != 'screen' else 'exact')
    elif args.stage == 'bench':
        bench(out, args.model)
    elif args.stage == 'summary':
        summarize(out, args.model)
    elif args.stage == 'protect':
        protect(out)
    else:
        result = run_case(out, args.model, args.mode, args.label, args.kind, args.timeout)
        raise SystemExit(0 if result['complete'] else (result['exit_code'] or 1))


if __name__ == '__main__':
    main()
