#!/usr/bin/env python3
"""Bounded MCno attribution with frozen production artifacts; never full TLC."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from run_four_model_current import REPO, JAR, JDK, digest, run, save

CUDA = Path('/usr/local/cuda-12.4/bin')
MODEL = REPO / 'experiment/simple/MultiPaxos-SMR'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=('prepare', 'profile', 'bench'), required=True)
    parser.add_argument('--profile-batch', type=int, choices=(32768, 65536), default=32768)
    args = parser.parse_args()
    root = args.out.resolve()
    if not str(root).startswith('/data/tmp/'):
        raise ValueError('isolated evidence required')
    env = {k: v for k, v in os.environ.items() if not k.startswith('TLC_GPU_')
           and k not in ('JAVA_TOOL_OPTIONS', 'JDK_JAVA_OPTIONS', '_JAVA_OPTIONS',
                         'CLASSPATH', 'CUDA_LAUNCH_BLOCKING')}
    env.update(LC_ALL='C', CUDA_VISIBLE_DEVICES='1', TMPDIR=str(root),
               LD_LIBRARY_PATH='/usr/local/cuda-12.4/lib64')
    if args.stage == 'prepare':
        (root / 'frozen').mkdir()
        (root / 'classes').mkdir()
        files = [JAR, REPO / 'libtlc_gpu_checked_semantic.so',
                 REPO / 'tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu',
                 MODEL / 'MultiPaxos_MC.tla', MODEL / 'MultiPaxos.tla',
                 MODEL / 'MultiPaxos_MCno.cfg', Path(__file__),
                 root / 'GpuModelWorkloadProbe.java']
        save(root / 'manifest.json', dict(
            hashes={str(p): digest(p) for p in files},
            head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO,
                                         text=True).strip(),
            scope='Production JAR/native frozen; only bounded helper compiled. Not a full Java build.',
            historical_binary_provenance='Long-run launch hashes unavailable; current root binary only.',
            oracle='No new candidate equality claim. Production runtime unchanged.',
            admission='13 layers only; <=131072 input states, <=500000 candidates/layer, '
                      '<=200000 accepted/layer, <=300000 identities. '
                      'Post-step guards supplement fixed native capacities; they are not allocation bounds.'))
        for p in files[:3]:
            shutil.copy2(p, root / 'frozen' / p.name)
        compile_result = run(root, 'compile-helper', [JDK / 'javac', '-source', '8',
            '-target', '8', '-implicit:none', '-sourcepath', '', '-cp', root / 'frozen/tla2tools.jar',
            '-d', root / 'classes', root / 'GpuModelWorkloadProbe.java'], env, 60)
        if compile_result['exit_code']:
            raise SystemExit(compile_result['exit_code'])
        save(root / 'class-hashes.json', {str(p): digest(p)
             for p in (root / 'classes').rglob('*.class')})
        for name, command in [('device', ['nvidia-smi', '-q']),
             ('host', ['free', '-m']), ('disk', ['df', '-h', '/data', '/root']),
             ('native-resources', [CUDA / 'cuobjdump', '--dump-resource-usage',
                                  root / 'frozen/libtlc_gpu_checked_semantic.so']),
             ('native-ptx', [CUDA / 'cuobjdump', '--dump-ptx',
                            root / 'frozen/libtlc_gpu_checked_semantic.so'])]:
            run(root, name, command, env, 30)
        return

    profile = args.stage == 'profile'
    order = [(0, args.profile_batch)] if profile else [(r, batch) for r in range(3)
            for batch in ((32768, 65536) if r % 2 == 0 else (65536, 32768))]
    protocol = ('profile-%d' % args.profile_batch) if profile else args.stage
    save(root / (protocol + '-protocol.json'), dict(order=order,
         timeout_seconds=300, depth=13, fp=7, all_samples_retained=True,
         full_exploration=False, treatment='batch and input segment changed together; output unchanged',
         profiler=profile, trace=False, sanitizer=False, detailed_sampling=False,
         jvm='-Xms8g -Xmx96g -XX:+UseParallelGC',
         comparison='Bounded driver, not original production TLC process wall time'))
    rows = []
    for r, batch in order:
        label = '%s-%02d-%d' % (args.stage, r, batch)
        props = {
            'java.library.path': str(root / 'frozen'), 'java.io.tmpdir': str(root),
            'tlc2.TLCGlobals.useGPU': 'true', 'tlc.gpu.generic.force': 'true',
            'tlc.gpu.generic.execution.profile': 'checked-auto',
            'tlc.gpu.checked.semantic.backend': 'unified',
            'tlc.gpu.generic.execution.report': 'true',
            'tlc.gpu.checked.performance.report': 'true',
            'tlc.gpu.generic.frontier': 'gpu-segmented',
            'tlc.gpu.generic.drain': 'false', 'tlc.gpu.generic.gc.enabled': 'false',
            'tlc.gpu.generic.batch.states': str(batch),
            'tlc.gpu.generic.frontier.segment.max.states': str(batch),
            'tlc.gpu.generic.gpu.segment.accepted.max.states': '1048576',
            'tlc.gpu.generic.gpu.segment.output.max.states': '32768',
            'tlc.gpu.generic.gpu.segment.output.heap.words': '33554432',
            'tlc.gpu.generic.gpu.segment.share.capacity': '1048576',
            'tlc.gpu.generic.stack.bytes': '98304',
            'tlc.gpu.generic.max.states': '131072',
            'tlc.gpu.generic.hash.capacity': '134217728',
            'tlc.gpu.generic.heap.extra.words': '134217728',
            'tlc.gpu.checked.edge.max.states': '1048576',
            'tlc.gpu.checked.live.direct': 'true', 'tlc.gpu.checked.live.scc': 'cpu',
            'tlc.gpu.checked.live.trim': 'cpu',
        }
        command = [JDK / 'java', '-Xms8g', '-Xmx96g', '-XX:+UseParallelGC']
        command += ['-D%s=%s' % p for p in props.items()]
        command += ['-cp', str(root / 'classes') + ':' + str(root / 'frozen/tla2tools.jar'),
                    'tlc2.tool.gpu.GpuModelWorkloadProbe', 'gpu', MODEL,
                    'MultiPaxos_MC', 'MultiPaxos_MCno', '13', root / (label + '-output')]
        if profile:
            command = [CUDA / 'nvprof', '--print-gpu-trace', '--csv'] + command
        for suffix, query in [('device-before', '--query-gpu=index,uuid,memory.used,memory.free,temperature.gpu,clocks.sm,power.draw,utilization.gpu'),
                              ('processes-before', '--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory')]:
            run(root, label + '-' + suffix, ['nvidia-smi', query, '--format=csv'], env, 15)
        result = run(root, label, command, env, 300)
        run(root, label + '-device-after', ['nvidia-smi',
            '--query-gpu=index,uuid,memory.used,memory.free,temperature.gpu,clocks.sm,power.draw,utilization.gpu',
            '--format=csv'], env, 15)
        rows.append(result)
        save(root / (args.stage + '-results.json'), rows)
        if result['exit_code'] or not result['complete']:
            raise SystemExit(result['exit_code'] or 1)


if __name__ == '__main__':
    main()
