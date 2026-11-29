#!/usr/bin/env python3
"""Isolated legacy64 experiment; never installs artifacts or runs unbounded TLC."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

from run_four_model_current import REPO, JDK, digest, save, run

SRC = REPO / 'tlatools/org.lamport.tlatools'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--prefix', default='')
    ap.add_argument('stage', choices=('prepare', 'build', 'test', 'summarize'))
    args = ap.parse_args()
    out = args.out.resolve()
    if not str(out).startswith('/data/tmp/'):
        raise ValueError('isolated /data/tmp directory required')
    env = {k: v for k, v in os.environ.items() if not k.startswith('TLC_GPU_')
           and k not in ('JAVA_TOOL_OPTIONS', 'JDK_JAVA_OPTIONS', '_JAVA_OPTIONS', 'CLASSPATH')}
    env.update(LC_ALL='C', CUDA_VISIBLE_DEVICES='1', TMPDIR=str(out),
               LD_LIBRARY_PATH='/usr/local/cuda-12.4/lib64:' + str(out / 'native'))
    if args.stage == 'summarize':
        import json
        rows = json.loads((out / (args.prefix + 'test-results.json')).read_text())
        baseline = json.loads((out.parent / 'baseline.json').read_text())
        protected = {name: dict(before=old, after=digest(name), unchanged=old == digest(name))
                     for name, old in baseline['protected'].items()}
        build = json.loads((out / 'build-manifest.json').read_text())
        source_match = all(digest(SRC / 'src' / str(Path(name).relative_to('source'))) == value
                           for name, value in build['source_hashes'].items())
        with zipfile.ZipFile(out / 'current.jar') as jar:
            classes = sorted((out / 'classes').rglob('*.class'))
            class_match = all(jar.read(str(p.relative_to(out / 'classes'))) == p.read_bytes() for p in classes)
            jar_class_count = len([n for n in jar.namelist() if n.endswith('.class')])
        def result(suffix):
            return next(r['acceptance'] for r in rows if r['name'] == args.prefix + suffix)
        representation_log = (out / (args.prefix + 'legacy-representations') / 'run.log').read_text()
        pairs = [line for line in representation_log.splitlines() if line.startswith('LEGACY_REPRESENTATION ')]
        save(out / 'status.json', dict(
            decision='EXPERIMENT_ONLY_DO_NOT_PROMOTE',
            default_finite_regression='PASS' if all(r['acceptance'] == 'PASS' for r in rows
                if 'default-' in r['name'] or 'fp64-digest-' in r['name']) else 'FAIL',
            legacy_old_algorithm_oracle=result('legacy-old-hash-oracle'),
            legacy_representation_consistency=result('legacy-representations'),
            representation_pairs=len(pairs), representation_failures=sum('identity_equal=false' in line for line in pairs),
            multipaxos_exact_1_12='NOT_VALIDATED', balanced_performance_pairs='NOT_VALIDATED',
            reason='TLC-equal representations have different legacy64 keys. Stop escalation.',
            child_counts={state: sum(r['acceptance'] == state for r in rows) for state in ('PASS', 'FAIL')},
            final_results=rows, protected_artifacts=protected,
            model_files_unchanged=all(digest(name) == value for name, value in baseline['hashes'].items()
                                      if '/experiment/simple/' in name),
            production_sources_match_frozen_build=source_match,
            java_class_count=jar_class_count, clean_compiled_class_count=len(classes),
            all_jar_classes_rebuilt=class_match and jar_class_count == len(classes),
            artifacts=build['artifact_hashes']))
        save(out / 'evidence-hashes.json', {str(p.relative_to(out)): digest(p) for p in out.rglob('*')
            if p.is_file() and (p.name in ('command.json', 'command.sh', 'result.json', 'run.log')
                               or p.suffix in ('.tsv', '.txt'))})
        save(out / 'delivery-source-hashes.json', {str(REPO / name): digest(REPO / name) for name in (
            'tools/run_legacy64_validation.py', 'tools/GpuLegacy64Checks.java')})
        print('Status:', out / 'status.json', 'legacy gate:', result('legacy-representations'),
              'source match:', source_match, 'protected:', all(p['unchanged'] for p in protected.values()))
        return
    if args.stage == 'prepare':
        out.mkdir()
        protected = [SRC / 'dist/tla2tools.jar', REPO / 'libtlc_gpu.so',
                     REPO / 'libtlc_gpu_checked_semantic.so']
        inputs = list((SRC / 'src').rglob('*')) + list((SRC / 'lib').rglob('*.jar'))
        inputs += list((REPO / 'experiment/simple/MultiPaxos-SMR').glob('*'))
        inputs += protected
        save(out / 'baseline.json', dict(
            revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
            status=subprocess.check_output(['git', 'status', '--short'], cwd=REPO, text=True),
            hashes={str(p): digest(p) for p in inputs if p.is_file()},
            protected={str(p): digest(p) for p in protected},
            protocol='Representation equality is an escalation gate; no benchmark on failure.'))
        shutil.copytree(SRC / 'src', out / 'baseline-source')
        for name, cmd in [('device', ['nvidia-smi', '-q']), ('java', [JDK / 'java', '-version']),
                          ('cuda', ['/usr/local/cuda-12.4/bin/nvcc', '--version']),
                          ('sanitizer', ['/usr/local/cuda-12.4/bin/compute-sanitizer', '--version'])]:
            run(out, name, cmd, env, 30)
        return
    if args.stage == 'build':
        shutil.copytree(SRC / 'src', out / 'source')
        shutil.copytree(REPO / 'tools', out / 'tools', ignore=shutil.ignore_patterns('__pycache__'))
        (out / 'classes').mkdir()
        (out / 'native').mkdir()
        sources = sorted((out / 'source').rglob('*.java'))
        (out / 'sources.args').write_text('\n'.join(map(str, sources)) + '\n')
        deps = sorted((SRC / 'lib').rglob('*.jar'))
        row = run(out, 'javac-production', [JDK / 'javac', '--release', '11', '-encoding', 'UTF-8',
                   '-g', '-cp', ':'.join(map(str, deps)), '-d', out / 'classes',
                   '@' + str(out / 'sources.args')], env, 240)
        if row['exit_code']:
            raise SystemExit(row['exit_code'])
        # All classes are rebuilt. Only non-class distribution resources are reused.
        with zipfile.ZipFile(SRC / 'dist/tla2tools.jar') as old, zipfile.ZipFile(out / 'current.jar', 'w', zipfile.ZIP_DEFLATED) as jar:
            for entry in old.infolist():
                if not entry.filename.endswith('.class') and not entry.filename.startswith('META-INF/'):
                    jar.writestr(entry.filename, old.read(entry.filename))
            for p in sorted((out / 'classes').rglob('*.class')):
                jar.write(p, str(p.relative_to(out / 'classes')))
            for p in sorted((out / 'source').rglob('*')):
                if p.is_file() and p.suffix not in ('.java', '.cu', '.c', '.h', '.cpp', '.class'):
                    key = str(p.relative_to(out / 'source'))
                    if key not in jar.namelist():
                        jar.write(p, key)
        row = run(out, 'nvcc', ['/usr/local/cuda-12.4/bin/nvcc', '-O3', '-lineinfo', '-std=c++17',
                   '-Xptxas=-v', '-shared', '-Xcompiler', '-fPIC',
                   '-I/usr/local/jdk/jdk-12/include', '-I/usr/local/jdk/jdk-12/include/linux',
                   out / 'source/tlc2/tool/gpu/GPUCheckedTla.cu',
                   '-o', out / 'native/libtlc_gpu_checked_semantic.so'], env, 1200)
        save(out / 'build-manifest.json', dict(
            source_hashes={str(p.relative_to(out)): digest(p) for p in (out / 'source').rglob('*') if p.is_file()},
            dependency_hashes={str(p): digest(p) for p in deps},
            artifact_hashes={str(p): digest(p) for p in [out / 'current.jar', out / 'native/libtlc_gpu_checked_semantic.so'] if p.exists()},
            java='All production Java sources rebuilt; original JAR non-class resources reused; no overlay classes.',
            native='nvcc default architecture (recorded in nvcc log); P100 JIT applies if PTX selected.'))
        raise SystemExit(row['exit_code'])
    deps = sorted((SRC / 'lib').rglob('*.jar'))
    attempt = 1
    while (out / ('test-classes-%d' % attempt)).exists():
        attempt += 1
    test_classes = out / ('test-classes-%d' % attempt)
    test_source = out / ('test-source-%d' % attempt)
    test_classes.mkdir()
    test_source.mkdir()
    helpers = ['GpuLegacy64Checks', 'GpuCurrentFrontierOracle', 'GpuModelWorkloadProbe', 'GpuSharedRuntimeChecks',
               'GpuRepairFailures', 'GpuSharedTestMethod']
    tests = ['AbstractGpuCheckedSimpleModelTest', 'GpuCheckedSemanticDeviceTest', 'GpuCheckedUnifiedDeviceTest']
    sources = [REPO / 'tools' / (name + '.java') for name in helpers]
    sources += [SRC / 'test/tlc2/tool/gpu' / (name + '.java') for name in tests]
    for p in sources:
        shutil.copy2(p, test_source / p.name)
    runtime_deps = [SRC / 'lib/junit-4.12.jar', SRC / 'lib/hamcrest-core-1.3.jar',
                    SRC / 'lib/gson/gson-2.8.6.jar']
    cp = ':'.join(map(str, [test_classes, out / 'current.jar'] + runtime_deps))
    row = run(out, 'javac-tests-%d' % attempt, [JDK / 'javac', '--release', '11', '-encoding', 'UTF-8',
               '-implicit:none', '-sourcepath', '', '-cp', cp, '-d', test_classes]
              + sorted(test_source.glob('*.java')), env, 120)
    if row['exit_code']:
        raise SystemExit(row['exit_code'])
    props = {
        'java.library.path': str(out / 'native'), 'java.io.tmpdir': str(out),
        'tlc.gpu.generic.execution.profile': 'checked-auto', 'tlc.gpu.checked.semantic.backend': 'unified',
        'tlc.gpu.generic.execution.report': 'true', 'tlc.gpu.checked.performance.report': 'false',
        'tlc.gpu.checked.test.device': 'true', 'tlc.gpu.generic.frontier': 'gpu-segmented',
        'tlc.gpu.generic.drain': 'false', 'tlc.gpu.generic.gc.enabled': 'false',
        'tlc.gpu.generic.batch.states': '1024', 'tlc.gpu.generic.frontier.segment.max.states': '1024',
        'tlc.gpu.generic.gpu.segment.accepted.max.states': '4096',
        'tlc.gpu.generic.gpu.segment.output.max.states': '1024',
        'tlc.gpu.generic.gpu.segment.output.heap.words': '1048576',
        'tlc.gpu.generic.gpu.segment.share.capacity': '4096',
        'tlc.gpu.generic.stack.bytes': '98304', 'tlc.gpu.generic.max.states': '1024',
        'tlc.gpu.generic.hash.capacity': '8192', 'tlc.gpu.generic.heap.extra.words': '1048576',
        'tlc.gpu.checked.edge.max.states': '8192', 'tlc.gpu.checked.live.direct': 'true',
        'tlc.gpu.checked.live.labels': 'auto', 'tlc.gpu.checked.live.scc': 'cpu',
        'tlc.gpu.checked.live.trim': 'cpu',
    }
    rows = []

    def case(name, mode, cls, arguments=(), overrides=None, extra_env=None, sanitizer=None,
             expected=0, required=None):
        name = args.prefix + name
        settings = dict(props, **{'tlc.gpu.checked.identity': mode})
        settings.update(overrides or {})
        child_env = dict(env, **(extra_env or {}))
        command = [JDK / 'java', '-Xms128m', '-Xmx4g', '-XX:+UseParallelGC']
        command += ['-D%s=%s' % p for p in settings.items()]
        command += ['-cp', cp, 'tlc2.tool.gpu.' + cls] + list(arguments)
        if sanitizer:
            prefix = ['/usr/local/cuda-12.4/bin/compute-sanitizer', '--tool', sanitizer, '--error-exitcode', '99']
            if sanitizer == 'memcheck':
                prefix += ['--leak-check', 'full']
            command = prefix + command
        row = run(out, name, command, child_env, 300 if sanitizer else 120)
        log = (out / name / 'run.log').read_text()
        row['acceptance'] = 'PASS' if row['exit_code'] == expected and (not required or required in log) else 'FAIL'
        row['expected_exit'] = expected
        rows.append(row)
        save(out / (args.prefix + 'test-results.json'), rows)
        return row

    original = ['config', 'experiment/simple/MultiPaxos-SMR', 'MultiPaxos_MC', 'MultiPaxos_MCno']
    case('config-valid-mcno', 'legacy64', 'GpuLegacy64Checks', original, required='LEGACY_CONFIG_ACCEPTED')
    case('config-unknown', 'typo', 'GpuLegacy64Checks', original, expected=1, required='unknown tlc.gpu.checked.identity')
    case('config-symmetry', 'legacy64', 'GpuLegacy64Checks', original[:-1] + ['MultiPaxos_MC'],
         expected=1, required='does not support SYMMETRY or VIEW')
    case('config-view', 'legacy64', 'GpuLegacy64Checks', ['config', 'gpu_generic_tests', 'GGpuView', 'GGpuView'],
         expected=1, required='does not support SYMMETRY or VIEW')
    for name, overrides in [('legacy-fast', {'tlc.gpu.generic.execution.profile': 'legacy-fast'}),
                            ('host', {'tlc.gpu.checked.semantic.backend': 'host'})]:
        case('config-reject-' + name, 'legacy64', 'GpuLegacy64Checks', original,
             overrides=overrides, expected=1, required='legacy64 requires checked-auto/unified')
    case('default-numeric-fp64', 'fp64-digest', 'GpuSharedTestMethod',
         ['tlc2.tool.gpu.GpuCheckedSemanticDeviceTest', 'deviceCanonicalizationAndSetToSeqMatchTlc'],
         required='failures=0')
    case('legacy-old-hash-oracle', 'legacy64', 'GpuLegacy64Checks',
         ['oracle', str(out / (args.prefix + 'legacy-oracle-records'))], required='LEGACY_CHECK_PASS')
    case('default-representations', 'fp64-digest', 'GpuLegacy64Checks',
         ['representations', str(out / (args.prefix + 'default-representation-records'))], required='LEGACY_CHECK_PASS')
    gate = case('legacy-representations', 'legacy64', 'GpuLegacy64Checks',
                ['representations', str(out / (args.prefix + 'legacy-representation-records'))], required='LEGACY_CHECK_PASS')
    save(out / (args.prefix + 'escalation-gate.json'), dict(representation_gate=gate['acceptance'],
        multipaxos_1_12='NOT_VALIDATED', performance_six_pairs='NOT_VALIDATED',
        reason='No larger workload is launched by this script; representation failure blocks escalation.'))
    # Small regression cases exercise mode dispatch/fail-stop; they do not increase model depth/scale.
    for mode in ('fp64-digest', 'legacy64'):
        for test in ('gpu-action', 'host-action', 'accepted', 'visited', 'fair-empty', 'fair-live'):
            case(mode + '-runtime-' + test, mode, 'GpuSharedRuntimeChecks', [test], required='SHARED_RUNTIME_PASS')
        for test in ('before', 'after', 'csr', 'accepted-capacity', 'heap'):
            hooks = {'TLC_GPU_CHECKED_TEST_HOOKS': '1', 'TLC_GPU_CHECKED_TEST_COMMIT': test} if test in ('before', 'after') else {}
            case(mode + '-failure-' + test, mode, 'GpuRepairFailures', [test], extra_env=hooks,
                 required='REPAIR_FAILURE_PASS')
    for method in ('mixedChecksAndSymmetricInitialStatesShareOneVisited',
                   'hostInvariantFailureDoesNotCommitTheFailingLayer', 'gpuInvariantFailureDoesNotFallBackToHost'):
        case('default-unified-' + method, 'fp64-digest', 'GpuSharedTestMethod',
             ['tlc2.tool.gpu.GpuCheckedUnifiedDeviceTest', method], required='failures=0')
    case('memcheck-legacy-hash', 'legacy64', 'GpuLegacy64Checks',
         ['oracle', str(out / (args.prefix + 'memcheck-oracle-records'))], sanitizer='memcheck', required='ERROR SUMMARY: 0 errors')
    for mode in ('fp64-digest', 'legacy64'):
        case('memcheck-' + mode + '-async-csr', mode, 'GpuSharedRuntimeChecks', ['fair-live'],
             sanitizer='memcheck', required='ERROR SUMMARY: 0 errors')
        case('initcheck-' + mode + '-async-csr', mode, 'GpuSharedRuntimeChecks', ['fair-live'],
             sanitizer='initcheck', required='ERROR SUMMARY: 0 errors')
    case('memcheck-legacy-csr-failure', 'legacy64', 'GpuRepairFailures', ['csr'],
         sanitizer='memcheck', required='ERROR SUMMARY: 0 errors')
    save(out / (args.prefix + 'test-source-hashes.json'), {str(p): digest(p) for p in test_source.glob('*.java')})
    print('All raw results saved; a failed semantic gate is never reclassified as success.', flush=True)


if __name__ == '__main__':
    main()
