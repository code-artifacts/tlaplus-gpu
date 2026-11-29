#!/usr/bin/env python3
"""Run selected existing CPU-only JUnit methods, each in an independent JVM.

No device tests are selected. A pass here is not a GPU semantic or performance
claim. The ordinary accepted JAR and observer JAR are tested separately.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

REPO = Path(__file__).resolve().parents[2]
OLD = Path('/data/tmp/nano-recursion-20261115')
JDK = Path('/usr/local/jdk/jdk-12/bin')
TEST = REPO / 'tlatools/org.lamport.tlatools/test/tlc2/tool/gpu'

METHODS = {
    'GpuCheckedRecursiveValueTest': ['compilesFiniteRecursiveFunctions',
        'rejectsMalformedCallPackages', 'rejectsRecursiveActions'],
    'GpuCheckedViewTest': ['rejectsComplexSymmetryBeforeExecution',
        'rejectsHostIdentityForView', 'compilesRecursiveNextUsingCallFrames'],
    'GpuCsrEdgePipelineTest': ['acceptsNativeV3FairnessPacketAndPreviousV2Packet',
        'rejectsUnknownProtocolVersionsWithTheSupportedRange',
        'rejectsWideHostPacketsAtTheSingleWordNativeRing',
        'rejectsDamagedMagicRatherThanAcceptingAnyVersionThreePacket',
        'rejectsTruncatedPacketsBeforeReadingHeaderFields',
        'rejectsMismatchedNativeBufferCapacity'],
}


def run(root, output):
    output.mkdir(parents=True, exist_ok=False)
    classes = output / 'classes'
    classes.mkdir()
    accepted = OLD / 'candidate-compaction-abort/current.jar'
    oldcmd = json.loads((OLD / 'candidate-medium-performance/9-cpu/command.json').read_text())['argv']
    libraries = [p for p in oldcmd[oldcmd.index('-cp') + 1].split(':')
                 if p.startswith(str(REPO / 'tlatools/org.lamport.tlatools/lib') + '/')]
    cp = ':'.join([str(accepted)] + libraries)
    sources = [TEST / (name + '.java') for name in METHODS]
    sources += [TEST / 'AbstractGpuCheckedSimpleModelTest.java', REPO / 'tools/GpuSharedTestMethod.java']
    cmd = [str(JDK / 'javac'), '--release', '11', '-cp', cp, '-d', str(classes)] + list(map(str, sources))
    results = [dict(kind='compile', argv=cmd, cwd=str(REPO))]
    with (output / 'compile.log').open('w') as log:
        results[0]['exit_code'] = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
    (output / 'commands.json').write_text(json.dumps(results, indent=2) + '\n')
    if results[0]['exit_code']:
        return False
    env = {k: v for k, v in os.environ.items() if not k.startswith('TLC_GPU_')
           and k not in ['JAVA_TOOL_OPTIONS', 'JDK_JAVA_OPTIONS', '_JAVA_OPTIONS', 'CLASSPATH']}
    env['LC_ALL'] = 'C'
    for product, jar in [('accepted', accepted), ('observer', root / 'observer/current.jar')]:
        for cls, methods in METHODS.items():
            for method in methods:
                name = product + '-' + cls + '-' + method
                cp = ':'.join([str(classes), str(jar)] + libraries)
                cmd = [str(JDK / 'java'), '-Xms128m', '-Xmx4g', '-XX:+UseParallelGC',
                       '-cp', cp, 'tlc2.tool.gpu.GpuSharedTestMethod', 'tlc2.tool.gpu.' + cls, method]
                with (output / (name + '.log')).open('w') as log:
                    rc = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        timeout=60).returncode
                results.append(dict(name=name, argv=cmd, cwd=str(REPO), exit_code=rc,
                                    jar_sha256=hashlib.sha256(jar.read_bytes()).hexdigest(),
                                    device_methods_selected=False))
                (output / 'commands.json').write_text(json.dumps(results, indent=2) + '\n')
                print(name, rc, flush=True)
    good = all(r['exit_code'] == 0 for r in results)
    (output / 'result.json').write_text(json.dumps(dict(scope='CPU_ONLY_JUNIT_INDEPENDENT_JVMS',
                combined_suite_run=False, methods_per_product=12, products=2,
                success=good, source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                GPU_semantic_regressions='NOT_RUN_GPU_UNAVAILABLE'), indent=2) + '\n')
    return good


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    raise SystemExit(0 if run(a.root.resolve(), a.output.resolve()) else 1)
