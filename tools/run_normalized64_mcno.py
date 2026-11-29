#!/usr/bin/env python3
"""User-requested normalized64 activation for the frozen MCno 1..12 experiment."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import time
import uuid

REPO = Path('/root/tlaplus-gpu')
BUILD = Path('/data/tmp/tlc-normalized64-20261112/final-sm60')
INDEX_HASH = 'e3f58aef73bea4db3e0a33b85c7b60e176a041343bddd6e28a8376a8d3deb256'
BASELINE_HASH = 'fd51323490d9f6c308ceb8d5d72c2cb3aadcb079f095062c218cc7248542cb26'
GPU_UUID = 'GPU-6f261a03-be26-9ada-9586-97a95176ce4d'


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            result.update(block)
    return result.hexdigest()


def checked(path, expected):
    if not expected or digest(path) != expected:
        raise RuntimeError('frozen input hash mismatch: ' + str(path))


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layers', type=int, choices=range(1, 13), default=12)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    checked(BUILD/'evidence-hashes.json', INDEX_HASH)
    index = json.loads((BUILD/'evidence-hashes.json').read_text())

    def frozen(relative):
        path = BUILD/relative
        checked(path, index.get(relative))
        return path

    template = json.loads(frozen('perf-01-normalized64/command.json').read_text())
    reference = json.loads(frozen('perf-01-normalized64/result.json').read_text())
    build = json.loads(frozen('build-manifest.json').read_text())
    frozen('current.jar')
    frozen('native/libtlc_gpu_checked_semantic.so')
    for path, expected in build['dependency_hashes'].items():
        checked(Path(path), expected)
    classes = {str(p.relative_to(BUILD)) for p in (BUILD/'test-classes').rglob('*.class')}
    recorded = {p for p in index if p.startswith('test-classes/') and p.endswith('.class')}
    if classes != recorded:
        raise RuntimeError('frozen driver class inventory mismatch')
    for path in classes:
        frozen(path)
    baseline = BUILD.parent/'baseline.json'
    checked(baseline, BASELINE_HASH)
    for path, expected in json.loads(baseline.read_text())['hashes'].items():
        if '/experiment/simple/MultiPaxos-SMR/' in path:
            checked(Path(path), expected)
    device = subprocess.check_output(['nvidia-smi', '-i', '1', '--query-gpu=uuid',
                                      '--format=csv,noheader'], text=True).strip()
    if device != GPU_UUID:
        raise RuntimeError('physical GPU1 no longer matches the validated P100')
    print('Frozen artifacts verified; normalized64, GPU1 P100, stack=98304, visited=1048576.', flush=True)
    if args.check_only:
        return
    out = (args.out or Path('/data/tmp/tlc-normalized64-forced-runs')/
           (datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8])).resolve()
    if Path('/data/tmp') not in out.parents or out.exists():
        raise ValueError('--out must be a new directory under /data/tmp')
    out.mkdir(parents=True)
    (out/'tmp').mkdir()
    command = template['argv'].copy()
    command = ['-Djava.io.tmpdir=' + str(out/'tmp') if item.startswith('-Djava.io.tmpdir=')
               else item for item in command]
    command[-2:] = [str(args.layers), str(out/'output')]
    env = {k: v for k, v in os.environ.items() if not k.startswith('TLC_GPU_') and k not in (
        'JAVA_TOOL_OPTIONS', 'JDK_JAVA_OPTIONS', '_JAVA_OPTIONS', 'CLASSPATH',
        'CUDA_LAUNCH_BLOCKING', 'CUDA_INJECTION64_PATH', 'CUDA_PROFILE')}
    env.update(template['environment'])
    env['TMPDIR'] = str(out/'tmp')
    save(out/'command.json', dict(argv=command, cwd=str(REPO), timeout_seconds=600,
        environment={k: env[k] for k in template['environment']},
        authorization='Explicit user request to force normalized64; finite MCno scope only',
        launcher_sha256=digest(Path(__file__)), frozen_index_sha256=INDEX_HASH))
    (out/'command.sh').write_text(shlex.join(command) + '\n')
    print('Evidence: ' + str(out), flush=True)
    started = time.monotonic()
    with (out/'run.log').open('wb') as log:
        child = subprocess.Popen(command, cwd=REPO, env=env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = child.wait(timeout=600)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as failure:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            code = 124 if isinstance(failure, subprocess.TimeoutExpired) else 130
    log = (out/'run.log').read_text(errors='replace')
    layers = re.findall(r'WORKLOAD_LAYER depth=(\d+) sources=(\d+) generated=(\d+) '
                        r'accepted=(\d+) distinct=(\d+) wall_ms=([\d.]+)', log)
    signature = [list(map(int, row[:5])) for row in layers]
    expected = [[r[k] for k in ('depth', 'sources', 'generated', 'accepted', 'distinct')]
                for r in reference['layers'][:args.layers]]
    passed = (code == 0 and signature == expected
              and 'identityMode=normalized64' in log
              and 'WORKLOAD_EFFECTIVE_CONFIG [2, 98304, 1048576, 1]' in log
              and 'WORKLOAD_BOUNDED_COMPLETE' in log
              and 'WORKLOAD_NATIVE_CLEANUP_COMPLETE' in log)
    save(out/'result.json', dict(exit_code=code, acceptance='PASS' if passed else 'FAIL',
        wall_seconds=time.monotonic()-started, mode='normalized64', layers=layers,
        full_model=False, production_default_changed=False))
    print('normalized64 ' + ('PASS' if passed else 'FAIL') + '; log=' + str(out/'run.log'), flush=True)
    raise SystemExit(code if code > 0 else 0 if passed else 1)


if __name__ == '__main__':
    main()
