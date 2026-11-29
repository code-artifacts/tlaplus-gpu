#!/usr/bin/env python3
"""Build and compare the two semantic fingerprint traversals in isolation."""
import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess
import time
import zipfile

from fingerprint_cursor_experiment import MemorySampler, gpu_environment
from qualify_focused_profile import FIXED, GPU, REPO, SRC, run_bounded, sha

HERE = Path(__file__).resolve().parent
NATIVE = SRC / 'tlc2/tool/gpu'
NVCC = '/usr/local/cuda-12.4/bin/nvcc'
JDK = Path('/usr/local/jdk/jdk-12')
MODEL = REPO / 'experiment/simple/MultiPaxos-SMR'
GSON = REPO / 'tlatools/org.lamport.tlatools/lib/gson/gson-2.8.6.jar'
TRAVERSALS = ('cursor', 'presort')
IDENTITIES = ('fp64-digest', 'normalized64')


def prepare_fixture(root):
    # Reuse the checked cursor differential fixture generator and its inputs.
    from fingerprint_cursor_experiment import fixture
    for variant in ('baseline', 'candidate'):
        directory = root / 'fixture-extraction' / variant
        directory.mkdir(parents=True)
        (directory / 'source').symlink_to(root / 'before-source', target_is_directory=True)
    extraction = root / 'fixture-extraction'
    fixture(extraction)
    source = (extraction / 'semantic-fixture.cuh').read_text()
    prefix = source[:source.index('namespace baseline {')]
    prefix = prefix.replace('#define __forceinline__ inline', '#define __forceinline__ inline\n#define __noinline__')
    source = prefix + source[source.index('namespace candidate {'):]
    source += '\n' + '''
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
namespace baseline = candidate;
'''
    old_fixture = (HERE / 'FingerprintCursorFixture.cu').read_text()
    source += old_fixture[old_fixture.index('static void need('):old_fixture.index('__global__ void configure(')]
    source += '''
#else
#define SETUP(NS) do { \\
    NS::dSemanticStringIds = ids; NS::dSemanticStringTokens = tokens; \\
    NS::dSemanticStringOffsets = offsets; NS::dSemanticStringChars = chars; \\
    NS::dSemanticModelStrings = models; NS::dSemanticModelTypes = types; \\
    NS::dSemanticPermutationMap = permutations; \\
    std::copy(table, table + 256, NS::cSemanticFpTable); \\
} while (0)
#endif
'''
    (root / 'presort-fixture-values.cuh').write_text(source)


def fixture_build(root, variant):
    if variant == 'host':
        flags = ['g++', '-O2', '-std=c++17', '-x', 'c++']
    else:
        flags = [NVCC, '-O3', '-lineinfo', '-std=c++17', '-Xptxas=-v',
                 '-gencode=arch=compute_60,code=sm_60', '-DCURSOR_COUNTS=' + str(int(variant == 'count'))]
    argv = flags + ['-I' + str(root), '-I' + str(NATIVE), HERE / 'FingerprintPresortFixture.cu',
                    '-o', root / ('fixture-' + variant)]
    return run_bounded(root / ('build-fixture-' + variant), argv, 480)['exit_code']


def java_build(root):
    classes = root / 'updated-classes'
    base = root / 'base.jar'
    names = ['GPUCheckedKernel', 'GpuCheckedExecutionPlan', 'GpuCheckedAutoFrontier', 'GpuTlaCheckedFrontier']
    sources = [NATIVE / (name + '.java') for name in names]
    result = run_bounded(root / 'build-java', [JDK / 'bin/javac', '--release', '11', '-cp', base,
        '-d', classes, *sources], 120)
    if result['exit_code']:
        return result['exit_code']
    with zipfile.ZipFile(base) as old, zipfile.ZipFile(root / 'current.jar', 'x', zipfile.ZIP_DEFLATED) as new:
        replacements = {str(path.relative_to(classes)): path for path in classes.rglob('*.class')}
        for name in old.namelist():
            if name not in replacements:
                new.writestr(name, old.read(name))
        for name, path in replacements.items():
            new.write(path, name)
    sources = [REPO / 'tools/GpuCurrentFrontierOracle.java', REPO / 'tools/GpuModelWorkloadProbe.java',
               HERE / 'GpuCursorIdentityProbe.java']
    return run_bounded(root / 'build-driver', [JDK / 'bin/javac', '--release', '11', '-cp', root / 'current.jar',
        '-d', root / 'driver', *sources], 120)['exit_code']


def native_build(root, budget):
    directory = root / 'native'
    directory.mkdir(exist_ok=True)
    library = directory / 'libtlc_gpu_checked_semantic.so'
    if library.exists():
        raise FileExistsError(library)
    command = [NVCC, '-O3', '-lineinfo', '-std=c++17', '-Xptxas=-v',
               '-gencode=arch=compute_60,code=sm_60', '-shared', '-Xcompiler=-fPIC',
               '-I' + str(JDK / 'include'), '-I' + str(JDK / 'include/linux'),
               NATIVE / 'GPUCheckedTla.cu', '-o', library]
    return run_bounded(root / 'build-native-full', command, budget)['exit_code']


def occupied_devices():
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name',
        '--format=csv,noheader'], text=True)
    return {line.split(',', 1)[0] for line in apps.splitlines()}


def wait_for_gpu(root, requested, wait_seconds):
    devices = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid',
        '--format=csv,noheader'], text=True)
    by_index = dict(tuple(part.strip() for part in line.split(',')) for line in devices.splitlines())
    candidates = list(by_index.values()) if requested == 'auto' else [by_index[requested]]
    preferred = [GPU] if GPU in candidates else []
    candidates = preferred + [uuid for uuid in candidates if uuid not in preferred]
    deadline = time.monotonic() + wait_seconds
    while True:
        active = occupied_devices()
        for uuid in candidates:
            if uuid not in active:
                print(f'Selected GPU {uuid} for {root}', flush=True)
                return uuid
        if time.monotonic() >= deadline:
            raise RuntimeError('Requested GPU devices have other compute processes: ' + ', '.join(sorted(active)))
        time.sleep(1)


def ensure_idle(device):
    if device in occupied_devices():
        raise RuntimeError(f'GPU {device} has another compute process')


def require_correctness_memory(device, minimum_mib=8192):
    free_mib = int(subprocess.check_output(['nvidia-smi', '-i', device,
        '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
    if free_mib < minimum_mib:
        raise RuntimeError(f'GPU {device} has {free_mib} MiB free, needs {minimum_mib} MiB for this run')


def run_fixture(root, variant, device=GPU):
    if variant != 'host':
        ensure_idle(device)
    env = gpu_environment(root)
    env['CUDA_VISIBLE_DEVICES'] = device
    return run_bounded(root / ('fixture-' + variant + '-run'), [root / ('fixture-' + variant)],
                       180, env=env)['exit_code']


def run_model(root, identity, mode, label, kind, depth, capacity, device=GPU,
              shared=False, native_dir=None, stack_bytes=None):
    stack_bytes = stack_bytes or (81920 if shared else 98304)
    if mode != 'cpu':
        if shared:
            # P100 can reserve a stack for 56 SMs with up to 2048 threads each.
            stack_mib = (56 * 2048 * stack_bytes + (1 << 20) - 1) >> 20
            require_correctness_memory(device, stack_mib + 3072)
        else:
            ensure_idle(device)
    env = gpu_environment(root)
    env['CUDA_VISIBLE_DEVICES'] = device
    env['TLC_GPU_NORMALIZED64_EVENTS'] = '1' if kind == 'model' else '0'
    props = {**FIXED, 'tlc2.TLCGlobals.useGPU': str(mode != 'cpu').lower(),
        'tlc.gpu.generic.execution.profile': 'checked-auto', 'tlc.gpu.checked.semantic.backend': 'unified',
        'tlc.gpu.generic.frontier': 'gpu-segmented',
        'tlc.gpu.generic.stack.bytes': stack_bytes,
        'tlc.gpu.generic.execution.report': 'true', 'tlc.gpu.checked.performance.report': 'true',
        'tlc.gpu.checked.identity': identity, 'tlc.gpu.checked.fingerprint.traversal': 'cursor' if mode == 'cpu' else mode,
        'tlc.gpu.checked.fingerprint.trace': str(kind == 'oracle' or kind == 'trace').lower(),
        'tlc.gpu.checked.fingerprint.presort.words': capacity,
        'java.library.path': native_dir or root / 'native', 'java.io.tmpdir': root}
    out = root / label
    cp = ':'.join(map(str, (root / 'driver', root / 'current.jar', GSON)))
    driver = 'GpuCurrentFrontierOracle' if kind == 'oracle' else 'GpuModelWorkloadProbe'
    argv = [JDK / 'bin/java', '-Xms2g', '-Xmx8g', '-XX:+UseParallelGC',
            *('-D' + key + '=' + str(value) for key, value in props.items()), '-cp', cp]
    if kind == 'identity':
        argv = ['/usr/local/cuda-12.4/bin/nvprof', '--print-gpu-trace', '--csv', *argv,
                'tlc2.tool.gpu.GpuCursorIdentityProbe', out / 'output']
    else:
        argv += ['tlc2.tool.gpu.' + driver, 'gpu' if mode != 'cpu' else 'cpu', MODEL,
                 'MultiPaxos_MC', 'MultiPaxos_MCno', str(depth), out / 'output']
    sampler = MemorySampler(device) if mode != 'cpu' else None
    other_apps = ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory',
                  '--format=csv', '-i', device]
    before_apps = subprocess.check_output(other_apps, text=True) if sampler else None
    if sampler:
        sampler.start()
    try:
        return run_bounded(out, argv, 180, env=env, cwd=root)['exit_code']
    finally:
        if sampler:
            sampler.finish(out / 'gpu-memory.json')
            with (out / 'gpu-compute-apps.json').open('x') as output:
                json.dump({'before': before_apps, 'after': subprocess.check_output(other_apps, text=True)}, output, indent=2)
                output.write('\n')


def verify_states(root, identity, mode, depth):
    label = f'{identity}-{mode}-oracle'
    oracle = root / label
    reference = root / 'cpu-values' / 'output'
    for layer in range(depth + 1):
        name = f'accepted-{layer:02}.states'
        assert (oracle / 'output' / name).read_bytes() == (reference / name).read_bytes(), (label, name)
    log = (oracle / 'run.log').read_text()
    assert f'identityMode={identity}' in log
    expected_bytes = max(FIXED['tlc.gpu.generic.batch.states'], FIXED['tlc.gpu.generic.frontier.segment.max.states']) * 256 * 4
    assert f'workspaceBytes={expected_bytes if mode == "presort" else 0},' in log
    hits = [tuple(map(int, row)) for row in re.findall(r'traversal hits: depth=(\d+), cursor=(\d+), presort=(\d+)', log)]
    assert [row[0] for row in hits] == list(range(depth + 1)), hits
    index = 2 if mode == 'presort' else 1
    for row, previous in zip(hits, [(-1, 0, 0)] + hits):
        assert row[3 - index] == 0 and row[index] > previous[index], (label, row, previous)


def measurement(root, name):
    folder = root / name
    result = json.loads((folder / 'result.json').read_text())
    assert not result['exit_code'] and not result['timed_out'], name
    log = (folder / 'run.log').read_text()
    timing = {'process_ms': 1000 * result['wall_seconds']}
    rows = re.findall(r'WORKLOAD_LAYER depth=(\d+) sources=(\d+) generated=(\d+) accepted=(\d+) distinct=(\d+) wall_ms=([\d.]+)', log)
    if rows:
        assert 'WORKLOAD_BOUNDED_COMPLETE' in log
        timing['layer_counts'] = [list(map(int, row[:5])) for row in rows]
        timing['bfs_ms'] = sum(float(row[-1]) for row in rows)
        if name != 'cpu-counts':
            assert 'WORKLOAD_NATIVE_CLEANUP_COMPLETE' in log
            fused = re.findall(r'NORMALIZED_FUSED_EVENT .*? ms=([\d.]+)', log)
            assert fused, name
            timing['fused_ms'] = sum(map(float, fused))
    else:
        assert 'IDENTITY_PROBE_PASS' in log, name
        import csv
        units = {'s': 1000, 'ms': 1, 'us': .001, 'ns': .000001}
        unit = None
        kernels = []
        for row in csv.reader(log.splitlines()):
            if len(row) == 20 and row[0] == row[1] and row[1] in units:
                unit = units[row[1]]
            if len(row) == 20 and 'gpuSemanticValidationIdentityKernel' in row[-2]:
                assert unit is not None
                kernels.append(unit * float(row[1]))
        assert len(kernels) == 4, (name, kernels)
        timing['fingerprint_ms'] = statistics.median(kernels[1:])
        timing['fingerprint_samples_ms'] = kernels[1:]
    if (folder / 'gpu-memory.json').exists():
        timing['gpu_peak_bytes'] = json.loads((folder / 'gpu-memory.json').read_text())['sampled_peak_device_bytes']
    return timing


def verify_models(root, run):
    assert run('fp64-digest', 'cpu', 'cpu-values', 'oracle') == 0
    for identity in IDENTITIES:
        for mode in TRAVERSALS:
            assert run(identity, mode, f'{identity}-{mode}-oracle', 'oracle') == 0
            verify_states(root, identity, mode, 7)
        label = f'{identity}-presort-overflow'
        assert run(identity, 'presort', label, 'trace', capacity=1) != 0
        assert 'nested sorting workspace exhausted' in (root / label / 'run.log').read_text()


def suite(root, device, shared=False, check_only=False, native_dir=None, stack_bytes=None):
    library = (native_dir or root / 'native') / 'libtlc_gpu_checked_semantic.so'
    artifacts = {str(path): sha(path) for path in (root / 'current.jar', library,
                 MODEL / 'MultiPaxos_MCno.cfg', MODEL / 'MultiPaxos_MC.tla', MODEL / 'MultiPaxos.tla')}
    manifest = root / 'experiment-artifacts.json'
    if manifest.exists():
        assert json.loads(manifest.read_text()) == artifacts, 'experiment artifacts changed'
    else:
        with manifest.open('x') as output:
            json.dump(artifacts, output, indent=2)
            output.write('\n')

    def run(identity, mode, label, kind='model', depth=7, capacity=256):
        result_path = root / label / 'result.json'
        if result_path.exists():
            command = json.loads((root / label / 'command.json').read_text())
            if mode != 'cpu':
                assert command['environment']['CUDA_VISIBLE_DEVICES'] == device, label
                assert f'-Dtlc.gpu.generic.stack.bytes={stack_bytes or (81920 if shared else 98304)}' in command['argv'], label
                assert f'-Djava.library.path={native_dir or root / "native"}' in command['argv'], label
            return json.loads(result_path.read_text())['exit_code']
        return run_model(root, identity, mode, label, kind, depth, capacity, device,
                         shared, native_dir, stack_bytes)

    verify_models(root, run)
    if check_only:
        print('MCno correctness, traversal exclusivity and capacity failure passed')
        return
    summary = {}
    assert run('fp64-digest', 'cpu', 'cpu-counts') == 0
    counts = measurement(root, 'cpu-counts')['layer_counts']
    for identity in IDENTITIES:
        for mode in TRAVERSALS:
            label = f'{identity}-{mode}-warm'
            assert run(identity, mode, label) == 0
            assert measurement(root, label)['layer_counts'] == counts, label
        for kind in ('model', 'identity'):
            pairs = []
            for pair in range(3):
                sample = {}
                for mode in (TRAVERSALS if pair % 2 == 0 else TRAVERSALS[::-1]):
                    label = f'{identity}-{kind}-{pair}-{mode}'
                    assert run(identity, mode, label, kind) == 0
                    sample[mode] = measurement(root, label)
                    if kind == 'model':
                        assert sample[mode]['layer_counts'] == counts, label
                if kind == 'identity':
                    labels = [root / f'{identity}-{kind}-{pair}-{mode}' / 'output' for mode in TRAVERSALS]
                    for name in ('input-values.tsv', 'fp-digest.tsv'):
                        assert (labels[0] / name).read_bytes() == (labels[1] / name).read_bytes(), (identity, name)
                sample['presort_minus_cursor'] = {key: sample['presort'][key] - sample['cursor'][key]
                    for key in sample['cursor'] if key.endswith(('_ms', '_bytes')) and isinstance(sample['cursor'][key], (int, float))}
                pairs.append(sample)
                with (root / 'paired-progress.json').open('w') as output:
                    json.dump({**summary, f'{identity}-{kind}': pairs}, output, indent=2)
                    output.write('\n')
            summary[f'{identity}-{kind}'] = pairs
    with (root / 'paired-results.json').open('x') as output:
        json.dump(summary, output, indent=2)
        output.write('\n')
    print(root / 'paired-results.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare-fixture', 'fixture-build', 'fixture-run',
                                         'java-build', 'native-build', 'model', 'suite'])
    parser.add_argument('root', type=Path)
    parser.add_argument('--variant', choices=['host', 'count', 'timing'], default='host')
    parser.add_argument('--identity', choices=IDENTITIES, default='fp64-digest')
    parser.add_argument('--mode', choices=['cpu', 'cursor', 'presort'], default='cursor')
    parser.add_argument('--kind', choices=['model', 'oracle', 'trace', 'identity'], default='model')
    parser.add_argument('--label', default='model')
    parser.add_argument('--depth', type=int, default=7)
    parser.add_argument('--capacity', type=int, default=256)
    parser.add_argument('--device', choices=['0', '1', 'auto'], default='1')
    parser.add_argument('--wait-gpu', type=int, default=0)
    parser.add_argument('--shared', action='store_true',
        help='allow diagnostic runs on an occupied P100, defaulting to an 80 KiB CUDA stack')
    parser.add_argument('--check-only', action='store_true', help='run suite correctness checks only')
    parser.add_argument('--native-dir', type=Path, help='directory containing the isolated JNI library')
    parser.add_argument('--stack-bytes', type=int, help='equal CUDA stack budget for both traversals')
    parser.add_argument('--build-budget', type=int, default=2400, help='native build time limit in seconds')
    args = parser.parse_args()
    if args.shared and (args.action not in ('suite', 'model') or args.device == 'auto'):
        parser.error('--shared requires suite or model and a GPU index')
    if args.check_only and args.action != 'suite':
        parser.error('--check-only requires suite')
    if args.shared and args.stack_bytes is not None and args.stack_bytes < 4096:
        parser.error('CUDA stack budget must be at least 4 KiB')
    if args.action == 'prepare-fixture':
        prepare_fixture(args.root)
    elif args.action == 'fixture-build':
        return fixture_build(args.root, args.variant)
    elif args.action == 'fixture-run':
        device = GPU if args.variant == 'host' else wait_for_gpu(args.root, args.device, args.wait_gpu)
        return run_fixture(args.root, args.variant, device)
    elif args.action == 'java-build':
        return java_build(args.root)
    elif args.action == 'native-build':
        return native_build(args.root, args.build_budget)
    else:
        if args.shared:
            device = subprocess.check_output(['nvidia-smi', '-i', args.device,
                '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
        elif args.action == 'model' and args.mode == 'cpu':
            device = GPU
        else:
            device = wait_for_gpu(args.root, args.device, args.wait_gpu)
        if args.action == 'suite':
            return suite(args.root, device, args.shared, args.check_only, args.native_dir, args.stack_bytes)
        return run_model(args.root, args.identity, args.mode, args.label, args.kind, args.depth,
                         args.capacity, device, args.shared, args.native_dir, args.stack_bytes)


if __name__ == '__main__':
    raise SystemExit(main())
