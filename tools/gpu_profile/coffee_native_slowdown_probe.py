#!/usr/bin/env python3
"""Attribute the original CoffeeCan production command without changing it."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

REPO = Path(__file__).resolve().parents[2]
CUDA = Path('/usr/local/cuda-12.4/bin')
JAVA = '/usr/local/jdk/jdk-12/bin/java'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='1', choices=('0', '1'))
    parser.add_argument('--plain', action='store_true')
    parser.add_argument('--library', type=Path)
    parser.add_argument('--production-paths', action='store_true')
    parser.add_argument('--no-observer', action='store_true')
    parser.add_argument('--normalized', action='store_true')
    parser.add_argument('--observer-device', choices=('0', '1'))
    args = parser.parse_args()
    out = args.out.resolve()
    if not str(out).startswith('/data/'):
        raise ValueError('/data output required')
    apps = subprocess.check_output(['nvidia-smi', '-i', args.device,
        '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()
    if apps:
        raise RuntimeError('Selected GPU busy: '+apps)
    if shutil.disk_usage('/data').free < 128*(1 << 30):
        raise RuntimeError('disk preflight')
    out.mkdir(parents=True, exist_ok=False)
    (out/'native').mkdir()
    (out/'tmp').mkdir()
    candidate = Path('/data/tmp/tlc-simple-cursor-normalized-20261125-coffee8192')
    jar = candidate/'current.jar' if args.normalized else REPO/'tlatools/org.lamport.tlatools/dist/tla2tools.jar'
    lib = args.library or (candidate/'native/libtlc_gpu_checked_semantic.so' if args.normalized else REPO/'libtlc_gpu_checked_semantic.so')
    shutil.copy2(jar, out/'tla2tools.jar')
    shutil.copy2(lib, out/'native/libtlc_gpu_checked_semantic.so')
    env = {k: v for k, v in os.environ.items() if not k.startswith('TLC_GPU_')
           and k not in ('JAVA_TOOL_OPTIONS', 'JDK_JAVA_OPTIONS', '_JAVA_OPTIONS',
                         'LD_PRELOAD', 'CUDA_INJECTION64_PATH', 'CUDA_LAUNCH_BLOCKING')}
    env.update(LC_ALL='C', CUDA_VISIBLE_DEVICES=args.device, TMPDIR=str(out/'tmp'),
               LD_LIBRARY_PATH='/usr/local/cuda-12.4/lib64:'+str(out/'native'))
    props = {
        'java.library.path': out/'native', 'java.io.tmpdir': out/'tmp',
        'tlc2.TLCGlobals.useGPU': 'true', 'tlc.gpu.generic.force': 'true',
        'tlc.gpu.generic.execution.profile': 'checked-auto',
        'tlc.gpu.checked.semantic.backend': 'unified',
        'tlc.gpu.generic.execution.report': 'true',
        'tlc.gpu.checked.performance.report': 'true',
        'tlc.gpu.generic.frontier': 'gpu-segmented', 'tlc.gpu.generic.drain': 'false',
        'tlc.gpu.generic.gc.enabled': 'false', 'tlc.gpu.generic.batch.states': 65536,
        'tlc.gpu.generic.frontier.segment.max.states': 131072,
        'tlc.gpu.generic.gpu.segment.accepted.max.states': 4194304,
        'tlc.gpu.generic.gpu.segment.output.max.states': 131072,
        'tlc.gpu.generic.gpu.segment.output.heap.words': 8388608,
        'tlc.gpu.generic.gpu.segment.share.capacity': 1048576,
        'tlc.gpu.generic.stack.bytes': 65536, 'tlc.gpu.generic.max.states': 131072,
        'tlc.gpu.generic.hash.capacity': 16777216,
        'tlc.gpu.generic.heap.extra.words': 268435456,
        'tlc.gpu.checked.edge.max.states': 4194304,
        'tlc.gpu.checked.live.direct': 'true', 'tlc.gpu.checked.live.scc': 'cpu',
        'tlc.gpu.checked.live.trim': 'cpu',
    }
    if args.production_paths:
        props['java.library.path'] = lib.parent
        env['LD_LIBRARY_PATH'] = '/usr/local/cuda-12.4/lib64:'+str(lib.parent)
    if args.normalized:
        props.update({'tlc.gpu.checked.identity': 'normalized64',
                      'tlc.gpu.checked.fingerprint.traversal': 'cursor',
                      'tlc.gpu.generic.gpu.segment.generation.max.states': 0})
    actual_jar = jar if args.production_paths else out/'tla2tools.jar'
    jar_args = ['-jar', actual_jar]
    if args.normalized:
        deps = sorted((REPO/'tlatools/org.lamport.tlatools/lib').rglob('*.jar'))
        jar_args = ['-cp', ':'.join(map(str, [actual_jar]+deps)), 'tlc2.TLC']
    cmd = [JAVA, '-Xms4g', '-Xmx160g', '-XX:+UseParallelGC',
           *('-D'+k+'='+str(v) for k, v in props.items()), *jar_args,
           '-deadlock', '-workers', '1', '-fp', '80', '-seed', '-4330492216481199137',
           '-checkpoint', '0', '-metadir', out/'states',
           '-config', REPO/'experiment/simple/CoffeeCan/CoffeeCan3000Beans.cfg',
           '-modelcheck', REPO/'experiment/simple/CoffeeCan/CoffeeCan.tla']
    if not args.plain:
        cmd = [CUDA/'nvprof', '--print-gpu-trace', '--print-api-trace', '--csv',
               '--log-file', out/'nvprof.csv', *cmd]
    save(out/'command.json', dict(argv=list(map(str, cmd)), environment={k: v for k, v in env.items()
         if k.startswith(('CUDA', 'TLC', 'LD_')) or k in ('LC_ALL', 'TMPDIR')}, timeout_seconds=240,
         observer=dict(enabled=not args.no_observer, interval_ms=200,
                       device=args.observer_device or args.device),
         compute_device=args.device, profiler=not args.plain, normalized=args.normalized,
         input_hashes={str(p): sha(p) for p in (jar, lib,
            REPO/'experiment/simple/CoffeeCan/CoffeeCan3000Beans.cfg',
            REPO/'experiment/simple/CoffeeCan/CoffeeCan.tla')},
         artifact_hashes={str(p): sha(p) for p in (out/'tla2tools.jar', out/'native/libtlc_gpu_checked_semantic.so')}))
    (out/'device-before.txt').write_bytes(subprocess.check_output(['nvidia-smi', '-q']))
    with (out/'device-samples.csv').open('w') as device_log, (out/'run.log').open('w') as log:
        observer = None if args.no_observer else subprocess.Popen(['nvidia-smi', '-i', args.observer_device or args.device, '-lms', '200',
            '--query-gpu=timestamp,uuid,utilization.gpu,utilization.memory,memory.used,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_event_reasons.active',
            '--format=csv,noheader,nounits'], stdout=device_log, stderr=subprocess.STDOUT)
        start = time.monotonic()
        child = subprocess.Popen(list(map(str, cmd)), cwd=REPO, env=env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = child.wait(timeout=240)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            code = 124
        finally:
            if observer:
                observer.terminate()
                observer.wait(timeout=10)
        elapsed = time.monotonic()-start
    text = (out/'run.log').read_text()
    result = dict(exit_code=code, process_seconds=elapsed,
                  completed=code == 0 and 'Model checking completed. No error has been found.' in text,
                  log_sha256=sha(out/'run.log'))
    save(out/'result.json', result)
    print(json.dumps(result, indent=2))
    if not result['completed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
