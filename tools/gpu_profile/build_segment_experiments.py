#!/usr/bin/env python3
"""Prepare/build isolated host-only instrumentation and recursive launch experiments.

Never writes production source, default dist/native or Git. The launch experiment
is NOT an accepted optimization. GPU correctness/performance gates are separate.
"""
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import zipfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ACCEPTED = Path('/data/tmp/nano-recursion-20261115/candidate-compaction-abort')
SRC = REPO / 'tlatools/org.lamport.tlatools/src'
CU = Path('tlc2/tool/gpu/GPUCheckedTla.cu')
JAVA = Path('tlc2/tool/gpu/GpuTlaCheckedFrontier.java')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def once(s, old, new):
    assert s.count(old) == 1, (old[:120], s.count(old))
    return s.replace(old, new, 1)


def region(s, begin, end, transform):
    a = s.index(begin)
    b = s.index(end, a)
    return s[:a] + transform(s[a:b]) + s[b:]


def compaction(s, first):
    s = once(s, 'while (true) {', '''SEG_TRACE(int traceAttempt = 0;)
        while (true) {
            SEG_TRACE(segment_timeline::Record compactionTrace("compaction", "PATH",
                    gGpuComputeStream, FIRST, candidate, gGpuOutputHeapWords,
                    gGpuShareCapacity, ++traceAttempt);)'''.replace('FIRST', first)
             .replace('PATH', 'edge' if first == 'edgeFirst' else 'accepted'))
    names = ['gpuSegmentMarkAcceptedKernel', 'gpuSegmentMeasureMarkedKernel',
             'gpuSegmentAssignOffsetsKernel', 'gpuSegmentCopyMarkedKernel',
             'gpuSegmentMapAcceptedRootsKernel']
    for name, stage in zip(names, [0, 1, 3, 4, 5]):
        a = s.index(name + '<<<')
        b = s.index(';', a) + 1
        s = (s[:a] + f'SEG_TRACE(compactionTrace.beginStage({stage});)\n        '
             + s[a:b] + f'\n        SEG_TRACE(compactionTrace.endStage({stage});)' + s[b:])
    s = once(s, 'try {', 'SEG_TRACE(compactionTrace.beginStage(2); compactionTrace.scanBegin();)\n        try {')
    s = once(s, 'SEG_TRACE(compactionTrace.beginStage(3);)',
             'SEG_TRACE(compactionTrace.scanEnd(); compactionTrace.endStage(2);)\n        '
             'SEG_TRACE(compactionTrace.beginStage(3);)')
    s = once(s, 'err = cudaMemcpyAsync(gGpuPinnedControl[slot],',
             'SEG_TRACE(compactionTrace.stop();)\n        err = cudaMemcpyAsync(gGpuPinnedControl[slot],')
    s = once(s, 'if (control[0] == GPU_TLA_SUCC_STATUS_OK) break;',
             'SEG_TRACE(compactionTrace.emit(control[0], control[2]);)\n        '
             'if (control[0] == GPU_TLA_SUCC_STATUS_OK) break;')
    return s


def observe_cuda(s):
    s = once(s, '#include <limits.h>', '''#include <limits.h>
#ifdef TLC_GPU_TIMELINE_BUILD
#include "SegmentTimeline.h"
#define SEG_TRACE(...) __VA_ARGS__
#else
#define SEG_TRACE(...)
#endif''')
    s = region(s, 'static bool gpuSegmentCompactEdgeChunk(',
               'static bool gpuSegmentAppendEdges(', lambda x: compaction(x, 'edgeFirst'))
    # Accepted output loop is inside ProcessInput; generation is outside it.
    s = region(s, '    int acceptedFirst = 0;\n    while (acceptedFirst < acceptedCount)',
               '\nextern "C"\nJNIEXPORT jobjectArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_genericFrontierRunGpuSegment',
               lambda x: compaction(x, 'acceptedFirst'))

    def process(x):
        x = once(x, 'const int stateCount = rootsLen / gGenericVarCount;',
                 'const int stateCount = rootsLen / gGenericVarCount;\n'
                 '    SEG_TRACE(segment_timeline::Descriptor traceDescriptor(gGenericDepth + 1, sourceBase, stateCount);)')
        x = once(x, '    for (int begin = 0; begin < stateCount;) {',
                 '    SEG_TRACE(segment_timeline::Record generationTrace("generation", "next", gGpuComputeStream, 0, stateCount);)\n'
                 '    for (int begin = 0; begin < stateCount;) {')
        x = once(x, '    if (fusedTimer.enabled) {',
                 '    SEG_TRACE(generationTrace.stop();)\n    if (fusedTimer.enabled) {')
        x = once(x, '    if (generatedTop > gGenericPeakHeapWords)',
                 '    SEG_TRACE(generationTrace.emit(status, generatedTop, acceptedCount, edgeCount);)\n'
                 '    if (generatedTop > gGenericPeakHeapWords)')
        # Start after the existing copy-stream dependency, stop before its done
        # event; the existing FlushPending fence makes event reads safe.
        x = once(x, '        err = cudaMemcpyAsync(gGpuPinnedHeap[slot], gGpuOutputHeap[slot], payloadBytes,',
                 '        SEG_TRACE(segment_timeline::payloadBegin(slot, "accepted", gGpuCopyStream, acceptedFirst, candidate, payloadBytes);)\n'
                 '        err = cudaMemcpyAsync(gGpuPinnedHeap[slot], gGpuOutputHeap[slot], payloadBytes,')
        x = once(x, '        cudaEventRecord(gGpuCopyDone[slot], gGpuCopyStream);',
                 '        SEG_TRACE(segment_timeline::payloadStop(slot);)\n'
                 '        cudaEventRecord(gGpuCopyDone[slot], gGpuCopyStream);')
        # Last return belongs to ProcessInput, never mark an early return complete.
        i = x.rindex('    return true;')
        x = x[:i] + '    SEG_TRACE(traceDescriptor.complete = true;)\n' + x[i:]
        return x
    s = region(s, 'static bool gpuSegmentProcessInput(',
               '\nextern "C"\nJNIEXPORT jobjectArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_genericFrontierRunGpuSegment', process)

    def edge(x):
        x = once(x, '    err = cudaMemcpyAsync(gGpuPinnedHeap[slot], gGpuOutputHeap[slot],',
                 '    SEG_TRACE(segment_timeline::payloadBegin(slot, "edge", gGpuCopyStream, edgeFirst, candidate, payloadBytes);)\n'
                 '    err = cudaMemcpyAsync(gGpuPinnedHeap[slot], gGpuOutputHeap[slot],')
        x = once(x, '        cudaEventRecord(gGpuCopyDone[slot], gGpuCopyStream);',
                 '        SEG_TRACE(segment_timeline::payloadStop(slot);)\n'
                 '        cudaEventRecord(gGpuCopyDone[slot], gGpuCopyStream);')
        x = once(x, '    gTransferD2HPayloadBytes += payloadBytes;',
                 '    SEG_TRACE(segment_timeline::payloadEmit(slot);)\n'
                 '    gTransferD2HPayloadBytes += payloadBytes;')
        return x
    s = region(s, 'static bool gpuSegmentCompactEdgeChunk(', 'static bool gpuSegmentAppendEdges(', edge)

    def flush(x):
        return once(x, '    const size_t rootCount =',
                    '    SEG_TRACE(segment_timeline::payloadEmit(slot);)\n    const size_t rootCount =')
    s = region(s, 'static bool gpuSegmentFlushPending(', 'static bool gpuSegmentCompactEdgeChunk(', flush)

    def records(x):
        x = once(x, '        const cudaError_t recordErr = cudaMemcpy(',
                 '        cudaError_t recordErr;\n        {\n'
                 '        SEG_TRACE(segment_timeline::HostScope recordCopyTrace("edge_record_d2h");)\n'
                 '        recordErr = cudaMemcpy(')
        x = once(x, '        if (recordErr != cudaSuccess) {', '        }\n        if (recordErr != cudaSuccess) {')
        return x
    s = region(s, 'static bool gpuSegmentAppendEdges(', 'static jobjectArray gpuSegmentBuildJavaResult(', records)
    return s


def launch_cuda(s):
    s = once(s, '#include <limits.h>', '#include <limits.h>\n#include "RecursiveLaunchPolicy.h"\nstatic int gExperimentRecursiveLanes = 1024;')
    s = once(s, '    if (gGenericHasCalls && !gpuTlaEnsureCallScratch(env, 1024)) return false;', '''
    if (gGenericHasCalls) {
        if (gGenericGpuSegmented && !recursive_launch::lanes(
                getenv("TLC_GPU_RECURSIVE_BLOCKS"), &gExperimentRecursiveLanes)) {
            gpuCsrCycleInvalid(env, "experimental recursive blocks must be 8, 16, 32 or 64");
            return false;
        }
        const int lanes = gGenericGpuSegmented ? gExperimentRecursiveLanes : 1024;
        size_t bytes = 0;
        if (!recursive_launch::bytes((size_t) lanes, sizeof(GpuTlaCallData), &bytes)) {
            gpuCsrCycleInvalid(env, "experimental recursive arena size overflow");
            return false;
        }
        if (!gpuTlaEnsureCallScratch(env, (size_t) lanes)) return false;
    }''')
    old = '    for (int begin = 0; begin < stateCount;) {\n        const int launchCapacity = gGenericHasCalls && gGenericBatchStates > 1024 ? 1024 : gGenericBatchStates;'
    new = '''    const int launchCapacity = gGenericHasCalls
            ? std::min(gGenericBatchStates, gExperimentRecursiveLanes) : gGenericBatchStates;
    if (gGenericHasCalls) {
        int launchedLanes = 0;
        if (!recursive_launch::launchLanes(stateCount, gGenericBatchStates,
                gExperimentRecursiveLanes, &launchedLanes)) {
            gpuCsrCycleInvalid(env, "invalid experimental recursive launch shape");
            return false;
        }
        if (!gpuTlaEnsureCallScratch(env, (size_t) launchedLanes)) return false;
    }
    for (int begin = 0; begin < stateCount;) {'''
    s = once(s, old, new)
    return s


def observe_java(s):
    def method(x):
        x = once(x, 'final boolean timings = Boolean.getBoolean("tlc.gpu.checked.performance.report");',
                 'final boolean timeline = Boolean.getBoolean("tlc.gpu.checked.timeline");\n'
                 '        final boolean timings = timeline || Boolean.getBoolean("tlc.gpu.checked.performance.report");')
        x = once(x, 'long nativeNanos = 0L, checkNanos = 0L;',
                 'long nativeNanos = 0L, checkNanos = 0L, edgeNanos = 0L, commitNanos = 0L;')
        x = once(x, '                processEdgeBatches(input, edgeBatches, frontierDepth);',
                 '                final long edgeStarted = timings ? System.nanoTime() : 0L;\n'
                 '                processEdgeBatches(input, edgeBatches, frontierDepth);\n'
                 '                if (timings) edgeNanos += System.nanoTime() - edgeStarted;')
        x = once(x, '        GpuCheckedNativeBackend.genericFrontierCommitLayer((int) nextSize);',
                 '        final long commitStarted = timings ? System.nanoTime() : 0L;\n'
                 '        GpuCheckedNativeBackend.genericFrontierCommitLayer((int) nextSize);\n'
                 '        if (timings) commitNanos = System.nanoTime() - commitStarted;')
        addition = '''        if (timeline) {
            final long layerNanos = System.nanoTime() - layerStarted;
            final long otherNanos = layerNanos - nativeNanos - edgeNanos
                    - checkNanos - drainNanos - commitNanos;
            System.out.println("GPU_TIMELINE {\\"schema\\":1,\\"event\\":\\"layer\\",\\"layer\\":" + nextDepth
                    + ",\\"native_wall_ns\\":" + nativeNanos + ",\\"cpu_edge_wall_ns\\":" + edgeNanos
                    + ",\\"accepted_check_wall_ns\\":" + checkNanos + ",\\"csr_drain_wall_ns\\":" + drainNanos
                    + ",\\"commit_wall_ns\\":" + commitNanos + ",\\"layer_wall_ns\\":" + layerNanos
                    + ",\\"host_other_wall_ns\\":" + otherNanos + ",\\"accepted\\":" + nextSize
                    + ",\\"input_java_batches\\":" + inputSegments + "}");
        }
'''
        x = once(x, '        if (timings) {', addition + '        if (timings) {')
        return x
    return region(s, '    private static int stepGpuSegmented(', '\n    static void abortLayer(', method)


def build_command(out, observer):
    cmd = json.loads((ACCEPTED / 'command.json').read_text())['argv']
    cmd = [str(out / 'source' / CU) if a.endswith('/source/' + str(CU)) else
           str(out / 'native/libtlc_gpu_checked_semantic.so') if a.endswith('/native/libtlc_gpu_checked_semantic.so')
           else a for a in cmd]
    if observer:
        cmd.insert(1, '-DTLC_GPU_TIMELINE_BUILD=1')
    return cmd


def prepare(root):
    root.mkdir(exist_ok=False, parents=True)
    base = root / 'baseline'
    base.mkdir()
    for name, cmd in [('status.txt', ['git', 'status', '--short']),
                      ('dirty.patch', ['git', 'diff', '--binary']), ('head.txt', ['git', 'rev-parse', 'HEAD'])]:
        (base / name).write_bytes(subprocess.check_output(cmd, cwd=REPO))
    manifest = json.loads((ACCEPTED / 'manifest.json').read_text())
    actual = {str(p.relative_to(SRC)): sha(p) for p in SRC.rglob('*') if p.is_file()}
    assert actual == manifest['source'], 'accepted source mismatch: stop before preparation'
    assert all(sha(Path(p)) == h for p, h in manifest['artifacts'].items())
    protected = [REPO / 'tlatools/org.lamport.tlatools/dist/tla2tools.jar',
                 REPO / 'libtlc_gpu_checked_semantic.so'] + list((REPO / 'experiment/middle/Nano').glob('*'))
    (base / 'manifest.json').write_text(json.dumps(dict(source=actual,
         artifacts=manifest['artifacts'], protected={str(p): sha(p) for p in protected if p.is_file()}), indent=2))
    shutil.copytree(SRC, base / 'source')
    for product, observer, launch in [('observer', True, False), ('launch-experiment', False, True),
                                       ('launch-observer', True, True)]:
        out = root / product
        out.mkdir()
        shutil.copytree(base / 'source', out / 'source')
        (out / 'native').mkdir()
        s = (out / 'source' / CU).read_text()
        # Apply launch transformation before observer insertion because the
        # observer adds a statement immediately before the generation loop.
        if launch:
            s = launch_cuda(s)
        if observer:
            s = observe_cuda(s)
        (out / 'source' / CU).write_text(s)
        for header in ['SegmentTimeline.h', 'RecursiveLaunchPolicy.h']:
            shutil.copy2(HERE / header, out / 'source' / CU.parent / header)
        j = (out / 'source' / JAVA).read_text()
        if observer:
            j = observe_java(j)
            (out / 'source' / JAVA).write_text(j)
        else:
            shutil.copy2(ACCEPTED / 'current.jar', out / 'current.jar')
        patch = ''.join(difflib.unified_diff((base / 'source' / CU).read_text().splitlines(True), s.splitlines(True),
                                          fromfile='baseline/' + str(CU), tofile=product + '/' + str(CU)))
        patch += ''.join(difflib.unified_diff((base / 'source' / JAVA).read_text().splitlines(True), j.splitlines(True),
                                            fromfile='baseline/' + str(JAVA), tofile=product + '/' + str(JAVA)))
        (out / 'candidate.patch').write_text(patch)
        (out / 'native-command.json').write_text(json.dumps(build_command(out, observer), indent=2))
    print(root, flush=True)


def build(root, product):
    out = root / product
    if not (out / 'current.jar').exists():
        classes = out / 'classes'
        classes.mkdir(exist_ok=True)
        cmd = ['/usr/local/jdk/jdk-12/bin/javac', '--release', '11', '-cp', str(ACCEPTED / 'current.jar'),
               '-d', str(classes), str(out / 'source' / JAVA)]
        (out / 'java-command.json').write_text(json.dumps(cmd, indent=2))
        with (out / 'java-build.log').open('w') as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
        replacements = {p.relative_to(classes).as_posix(): p for p in classes.rglob('*.class')}
        with zipfile.ZipFile(ACCEPTED / 'current.jar') as old, zipfile.ZipFile(out / 'current.jar', 'w', zipfile.ZIP_DEFLATED) as new:
            for info in old.infolist():
                if info.filename not in replacements:
                    new.writestr(info, old.read(info.filename))
            for name, p in replacements.items():
                new.write(p, name)
    cmd = json.loads((out / 'native-command.json').read_text())
    assert not (out / 'native/libtlc_gpu_checked_semantic.so').exists(), 'never overwrite a build product'
    env = {k: v for k, v in os.environ.items() if k not in ['JAVA_TOOL_OPTIONS', 'JDK_JAVA_OPTIONS', '_JAVA_OPTIONS']
           and not k.startswith('TLC_GPU_')}
    env.update(LC_ALL='C', TMPDIR=str(out))
    started = time.time()
    with (out / 'native-build.log').open('w') as log:
        rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    result = dict(exit_code=rc, build_seconds=time.time() - started, observer=product != 'launch-experiment',
                  env_override={'LC_ALL': 'C', 'TMPDIR': str(out)},
                  source={str(p.relative_to(out / 'source')): sha(p) for p in (out / 'source').rglob('*') if p.is_file()},
                  artifacts={str(p): sha(p) for p in [out / 'current.jar', out / 'native/libtlc_gpu_checked_semantic.so'] if p.exists()})
    (out / 'manifest.json').write_text(json.dumps(result, indent=2))
    print(product, rc, result['build_seconds'], flush=True)
    return rc


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['prepare', 'build'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--product', choices=['observer', 'launch-experiment', 'launch-observer'])
    a = p.parse_args()
    if a.action == 'prepare':
        prepare(a.root.resolve())
    else:
        assert a.product
        raise SystemExit(build(a.root.resolve(), a.product))
