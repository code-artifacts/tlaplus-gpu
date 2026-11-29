#!/usr/bin/env python3
"""Freeze and build observation-only copies; never replaces production products."""
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / 'tlatools/org.lamport.tlatools/src'
CU = Path('tlc2/tool/gpu/GPUCheckedTla.cu')
BODY = CU.with_name('GPUCheckedTlaEvalBody.cuh')
REFERENCE = Path('/data/tmp/nano-medium-hotspots-20261116/baseline')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(('nonunique source anchor', old[:100], text.count(old)))
    return text.replace(old, new, 1)


def body(text, name, transform):
    import re
    matches = list(re.finditer(r'(?:__device__|__global__|static)\s+[^;{}]*?\b' + name + r'\([^;{}]*\)\s*\{', text))
    if len(matches) != 1:
        raise ValueError((name, len(matches)))
    a = matches[0].end()
    level, b = 1, a
    while level:
        if text[b] == '{': level += 1
        if text[b] == '}': level -= 1
        b += 1
    return text[:a] + transform(text[a:b-1]) + text[b-1:]


def hook(text, name, statement):
    return body(text, name, lambda s: '\n    FOCUSED(' + statement + ')\n' + s)


def instrument(text):
    text = once(text, '#include <limits.h>', '''#include <limits.h>
#ifndef TLC_FOCUSED_PROFILE
#define TLC_FOCUSED_PROFILE 0
#endif
#if TLC_FOCUSED_PROFILE
#include "FocusedFusedProfile.cuh"
#define FOCUSED(...) __VA_ARGS__
#else
#define FOCUSED(...)
#endif''')
    text = body(text, 'genericResidentStepKernel', lambda s: once(s,
        '    if (idx >= currentSize) return;',
        '    if (idx >= currentSize) return;\n    FOCUSED(focused_profile::Source profileSource(sourceOrdinalBase + idx);)'))
    for name in ('checkedStateFingerprint', 'checkedStateFingerprint32'):
        text = hook(text, name, 'focused_profile::Scope profileIdentity(focused_profile::IDENTITY); focused_profile::add(focused_profile::ID_CALLS);')
    for name in ('genericCheckedEvaluateSemanticInvariants', 'genericCheckedEvaluateActionProperties',
                 'genericCheckedEvaluateLivenessActions', 'genericCheckedEvaluateStateLabels'):
        # Only instrument a real definition; unexpected changes fail closed.
        if name + '(' in text:
            text = hook(text, name, 'focused_profile::Scope profileChecks(focused_profile::CHECKS);')
    text = hook(text, 'semanticValueFingerprintPair', 'focused_profile::node(semanticTag(value), depth);')
    text = hook(text, 'semanticCompare', 'focused_profile::add(focused_profile::COMPARES);')
    text = hook(text, 'gpuTlaAllocWords', 'focused_profile::allocation(words);')
    text = hook(text, 'freeSemanticRuntime', 'focused_profile::release();')
    replacements = {
        'semanticSetNext': [('for (int i = 0; i < arity; i++) {', 'SET_SCANS')],
        'semanticSetCardinality': [('for (int element = 0; element < semanticArity(set); element++) {', 'CARD_ELEMENTS'),
                                  ('for (int prior = 0; prior < element; prior++) {', 'CARD_PRIORS')],
        'semanticFunctionPair': [('for (int rank = 0; rank <= ordinal; rank++) {', 'FCN_RANKS'),
                                 ('for (int i = 0; i < arity; i++) {', 'FCN_SCANS')],
        'semanticRecordPair': [('for (int rank = 0; rank <= ordinal; rank++) {', 'RECORD_RANKS'),
                               ('for (int i = 0; i < arity; i++) {', 'RECORD_SCANS')],
    }
    for name, changes in replacements.items():
        def modify(s):
            for anchor, metric in changes:
                s = once(s, anchor, anchor + '\n        FOCUSED(focused_profile::add(focused_profile::' + metric + ');)')
            return s
        text = body(text, name, modify)
    for name, insert in [('semanticFindFingerprintLayout', False), ('semanticFindOrInsertFingerprintLayout', True)]:
        def visit(s):
            s = '\n    FOCUSED(focused_profile::Visit profileVisit(' + str(insert).lower() + ');)\n' + s
            s = once(s, '\n    }\n    ' + ('if (result < 0)' if insert else 'return result;'),
                '\n        FOCUSED(profileVisit.observe(id);)\n    }\n    ' + ('if (result < 0)' if insert else 'return result;'))
            s = once(s, '    return result;', '    FOCUSED(profileVisit.finish(probe, result, ' + ('*inserted' if insert else 'false') + ');)\n    return result;')
            return s
        text = body(text, name, visit)
    # The stage is reached once for each materialized ordinary candidate.
    text = hook(text, 'genericCheckedStageExplicitEdge', 'focused_profile::add(focused_profile::CANDIDATES);')
    text = body(text, 'genericResidentStepKernel', lambda s: once(s,
        'for (int b = 0; b < branchCount && status == GPU_TLA_SUCC_STATUS_OK; b++) {',
        'for (int b = 0; b < branchCount && status == GPU_TLA_SUCC_STATUS_OK; b++) {\n        FOCUSED(focused_profile::add(focused_profile::BRANCHES);)'))
    # Pair byte updates are work counters, never a per-byte clock.
    text = once(text, '    __device__ void byte(unsigned int value) {',
        '    __device__ void byte(unsigned int value) {\n        FOCUSED(focused_profile::add(focused_profile::FP_UPDATES); focused_profile::add(focused_profile::DIGEST_UPDATES);)')
    text = once(text, '            digest = semanticFpByte(digest, character >> 8, true);',
        '            FOCUSED(focused_profile::add(focused_profile::DIGEST_UPDATES);)\n            digest = semanticFpByte(digest, character >> 8, true);')
    text = body(text, 'gpuSegmentProcessInput', lambda s: once(s,
        '    const int stateCount = rootsLen / gGenericVarCount;',
        '    const int stateCount = rootsLen / gGenericVarCount;\n'
        '    FOCUSED(if (focused_profile::reset(gGpuComputeStream) != cudaSuccess) { gpuCsrCycleInvalid(env, "focused profile reset failed"); return false; })'))
    text = body(text, 'gpuSegmentProcessInput', lambda s: once(s,
        '    if (generatedTop > gGenericPeakHeapWords)',
        '    FOCUSED(if (focused_profile::emit(gGenericDepth + 1, sourceBase, stateCount) != cudaSuccess) { gpuCsrCycleInvalid(env, "focused profile read failed"); return false; })\n'
        '    if (generatedTop > gGenericPeakHeapWords)'))
    return text


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    target = root / 'frozen'
    target.mkdir(exist_ok=False)
    for name, argv in [('status.txt', ['git','status','--porcelain','-uall']),
                       ('dirty.patch',['git','diff','--binary']), ('staged.patch',['git','diff','--cached','--binary']),
                       ('head.txt',['git','rev-parse','HEAD'])]:
        (target/name).write_bytes(subprocess.check_output(argv,cwd=REPO))
    source = {str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*') if p.is_file()}
    reference = json.loads((REFERENCE/'manifest.json').read_text())
    if source != reference['source']:
        raise ValueError('frozen baseline source differs; rebuild baseline before measurement')
    if not all(sha(Path(p)) == digest for p,digest in reference['artifacts'].items()):
        raise ValueError('baseline artifact hash differs')
    protected = {str(p):sha(p) for p in REPO.rglob('*') if p.is_file() and
                 (str(p.relative_to(REPO)).startswith('research/') or p.name in ('tla2tools.jar','libtlc_gpu_checked_semantic.so'))}
    manifest = dict(source=source, reference_manifest=str(REFERENCE/'manifest.json'),
                    artifacts=reference['artifacts'], protected=protected,
                    metrics='SOURCES CANDIDATES BRANCHES ID_CALLS PAIR_NODES COMPARES SET_SCANS CARD_ELEMENTS CARD_PRIORS FCN_RANKS FCN_SCANS RECORD_RANKS RECORD_SCANS ALLOC_CALLS ALLOC_WORDS FIND_CALLS INSERT_CALLS ITERATIONS RESERVED ADVANCES NEW_IDS EXISTING MISSES MAX_PROBE MAX_RETRIES FP_UPDATES DIGEST_UPDATES'.split(),
                    owners=['remainder','identity','visited','checks'])
    (target/'manifest.json').write_text(json.dumps(manifest,indent=2))
    shutil.copytree(SRC,target/'source')
    shutil.copy2(REFERENCE/'current.jar',target/'current.jar')
    (target/'native').mkdir()
    shutil.copy2(REFERENCE/'native/libtlc_gpu_checked_semantic.so',target/'native/libtlc_gpu_checked_semantic.so')
    refresh(root)


def refresh(root):
    target = root/'frozen'
    out = root/'profile'; out.mkdir(exist_ok=True); (out/'native').mkdir(exist_ok=True)
    shutil.copytree(target/'source',out/'source',dirs_exist_ok=True)
    s = (target/'source'/CU).read_text(); modified=instrument(s)
    (out/'source'/CU).write_text(modified)
    b = (out/'source'/BODY).read_text()
    (out/'source'/BODY).write_text(once(b, '        const int op = (int) program[pc];',
        '        const int op = (int) program[pc];\n        FOCUSED(focused_profile::instruction();)'))
    shutil.copy2(Path(__file__).with_name('FocusedFusedProfile.cuh'),out/'source'/CU.parent/'FocusedFusedProfile.cuh')
    (out/'instrumentation.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),modified.splitlines(True),fromfile='frozen/'+str(CU),tofile='profile/'+str(CU))))
    command=['/usr/local/cuda-12.4/bin/nvcc','-O3','-lineinfo','-std=c++17','-Xptxas=-v',
             '-gencode=arch=compute_60,code=sm_60','-shared','-Xcompiler','-fPIC',
             '-DTLC_FOCUSED_PROFILE=1','-I/usr/local/jdk/jdk-12/include','-I/usr/local/jdk/jdk-12/include/linux',
             str(out/'source'/CU),'-o',str(out/'native/libtlc_gpu_checked_semantic.so')]
    (out/'command.json').write_text(json.dumps(command,indent=2))
    print('prepared',root,flush=True)


def build(root, disabled=False):
    out=root/'profile'; command=json.loads((out/'command.json').read_text())
    name='compile-off' if disabled else 'compile'
    if disabled:
        dest=root/'compile-off/native';dest.mkdir(parents=True,exist_ok=False)
        command=[x.replace('-DTLC_FOCUSED_PROFILE=1','-DTLC_FOCUSED_PROFILE=0') for x in command]
        command[-1]=str(dest/'libtlc_gpu_checked_semantic.so')
    started=time.monotonic()
    with (root/(name+'.log')).open('w') as log:
        proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:rc=proc.wait(timeout=2400)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGTERM)
            try:rc=proc.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);rc=proc.wait()
    info=dict(argv=command,exit_code=rc,seconds=time.monotonic()-started)
    if rc==0:info['artifact_sha256']=sha(Path(command[-1]))
    (root/(name+'.json')).write_text(json.dumps(info,indent=2));print(json.dumps(info),flush=True)
    if rc:raise SystemExit(rc)


def diagnostic(root, source_product):
    product='diagnostic' if source_product=='profile' else 'trace-diagnostic'
    dest=root/product/'native';dest.mkdir(parents=True,exist_ok=False)
    command=json.loads((root/source_product/'command.json').read_text())
    command=[x.replace('-Xptxas=-v','-Xptxas=-v,-O0') for x in command]
    command[-1]=str(dest/'libtlc_gpu_checked_semantic.so')
    (root/product/'command.json').write_text(json.dumps(command,indent=2))
    started=time.monotonic()
    with (root/product/'build.log').open('w') as log:
        proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:rc=proc.wait(timeout=900)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGTERM)
            try:rc=proc.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);rc=proc.wait()
    info=dict(argv=command,exit_code=rc,seconds=time.monotonic()-started,
              scope='PTXAS O0 correctness/field diagnostic only; not a production-equivalent performance measurement')
    if rc==0:info['sha256']=sha(Path(command[-1]))
    (root/product/'build-result.json').write_text(json.dumps(info,indent=2));print(json.dumps(info),flush=True)
    if rc:raise SystemExit(rc)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('action',choices=['prepare','refresh','build','build-off','diagnostic','trace-diagnostic'])
    args=parser.parse_args()
    if not str(args.root.resolve()).startswith('/data/tmp/'):raise ValueError('isolated evidence root required')
    if args.action=='prepare':prepare(args.root)
    elif args.action=='refresh':refresh(args.root)
    elif args.action in ['diagnostic','trace-diagnostic']:diagnostic(args.root,'profile' if args.action=='diagnostic' else 'trace')
    else:build(args.root,args.action=='build-off')
