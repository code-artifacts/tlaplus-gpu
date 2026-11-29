#!/usr/bin/env python3
"""Freeze and validate a single constant-space fingerprint cursor change."""
import argparse
import ctypes
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time

from qualify_focused_profile import REPO, SRC, FIXED, GPU, sha, run_bounded

CU = SRC / 'tlc2/tool/gpu/GPUCheckedTla.cu'
PRIOR = Path('/data/tmp/tlc-bounded-attribution-20261117.zjspzh7m')


def save(path, data):
    with path.open('x') as target:
        json.dump(data, target, indent=2)
        target.write('\n')


def freeze():
    root = Path(tempfile.mkdtemp(prefix='tlc-fingerprint-cursor-20261119.', dir='/data/tmp'))
    (root / 'before').mkdir()
    for name, cmd in [('head', ['git', 'rev-parse', 'HEAD']),
        ('branch', ['git', 'rev-parse', '--abbrev-ref', 'HEAD']),
        ('diff', ['git', 'diff', '--binary']), ('index', ['git', 'diff', '--cached', '--binary']),
        ('status', ['git', 'status', '--porcelain', '-uall'])]:
        (root / 'before' / (name + '.txt')).write_bytes(subprocess.check_output(cmd, cwd=REPO))
    files = subprocess.check_output(['git', 'ls-files', '-c', '-o', '--exclude-standard', '-z'], cwd=REPO).split(b'\0')
    paths = {REPO / os.fsdecode(name) for name in files if name}
    paths.update([REPO / 'libtlc_gpu.so', REPO / 'libtlc_gpu_checked_semantic.so',
        REPO / 'tlatools/org.lamport.tlatools/dist/tla2tools.jar'])
    save(root / 'before/manifest.json', dict(files={str(path): sha(path) for path in paths if path.is_file()},
        source={str(path.relative_to(SRC)): sha(path) for path in SRC.rglob('*') if path.is_file()}))
    for mode in ['baseline', 'candidate']:
        (root / mode).mkdir()
    shutil.copytree(SRC, root / 'baseline/source')
    shutil.copy2(PRIOR / 'current.jar', root / 'current.jar')
    shutil.copy2(PRIOR / 'native/libtlc_gpu_checked_semantic.so', root / 'baseline/libtlc_gpu_checked_semantic.so')
    prior_source = json.loads((PRIOR / 'before/manifest.json').read_text())['source']
    current = json.loads((root / 'before/manifest.json').read_text())['source']
    if prior_source != current:
        raise ValueError('old binary is not a current source baseline; rebuild required')
    save(root / 'plan.json', dict(fixed=FIXED, baseline_source_sha256=sha(CU),
        baseline_so_sha256=sha(root / 'baseline/libtlc_gpu_checked_semantic.so'),
        jar_sha256=sha(root / 'current.jar'),
        budgets=dict(full_candidate_o3_seconds=1200, max_full_build_attempts=1,
            fixture_compile_seconds=240, host_tests_seconds=120, gpu_fixture_seconds=120,
            model_run_seconds=180, model_max_depth=8, model_max_runs=10),
        stop='No O0 substitute. Full-build failure leaves model contrast NOT_RUN; fixture evidence remains valid.',
        timing='Counters and timed kernels separate. Warm-up then three AB/BA/AB pairs; all measurements retained.',
        constraints=['no production artifact replacement', 'no commit/push', 'no parameter search',
            'no changes to comparator, hash encoding, visited, heap/hash capacity or launch strategy']))
    print(root, flush=True)


def candidate(root):
    shutil.copytree(SRC, root / 'candidate/source')
    old = (root / 'baseline/source/tlc2/tool/gpu/GPUCheckedTla.cu').read_text()
    new = CU.read_text()
    (root / 'candidate/source.diff').write_text(''.join(difflib.unified_diff(
        old.splitlines(True), new.splitlines(True), fromfile='baseline/GPUCheckedTla.cu', tofile='candidate/GPUCheckedTla.cu')))
    save(root / 'candidate/manifest.json', dict(source_sha256=sha(CU),
        diff_sha256=sha(root / 'candidate/source.diff')))


def full_build(root, calibrated=False):
    argv = ['/usr/local/cuda-12.4/bin/nvcc', '-O3', '-lineinfo', '-std=c++17', '-Xptxas=-v',
        '-gencode=arch=compute_60,code=sm_60', '-shared', '-Xcompiler', '-fPIC',
        '-I/usr/local/jdk/jdk-12/include', '-I/usr/local/jdk/jdk-12/include/linux',
        root / 'candidate/source/tlc2/tool/gpu/GPUCheckedTla.cu',
        '-o', root / 'candidate/libtlc_gpu_checked_semantic.so']
    label='full-build-calibrated' if calibrated else 'full-build'
    seconds=2100 if calibrated else 1200
    if calibrated:
        historical=Path('/data/tmp/nano-medium-next-20261116/candidate128/manifest.json')
        baseline=json.loads(historical.read_text())
        save(root/'calibrated-build-plan.json',dict(prior_attempt='full-build/result.json',
            historical_manifest=str(historical),manifest_sha256=sha(historical),
            historical_success_seconds=baseline['build_seconds'],historical_exit_code=baseline['exit_code'],
            reason='The successful identical O3 baseline required 1471.8s, exceeding initial 1200s budget.',
            budget_seconds=seconds,max_additional_attempts=1,source_or_flags_changed=False,
            stop='No further retries or O0 substitute if this evidence-calibrated attempt fails.'))
    result = run_bounded(root / label, argv, seconds)
    if result['exit_code']:
        raise SystemExit(1)
    save(root / 'candidate/artifact.json', dict(sha256=sha(root / 'candidate/libtlc_gpu_checked_semantic.so'),build=label))


def body(text, name, transform):
    start = text.index('__device__ bool ' + name + '(')
    if text[text.index(')', start) + 1:].lstrip().startswith(';'):
        start = text.index('__device__ bool ' + name + '(', start + 1)
    begin = text.index('{', start)
    depth = 1
    end = begin + 1
    while depth:
        if text[end] == '{': depth += 1
        elif text[end] == '}': depth -= 1
        end += 1
    return text[:start] + transform(text[start:end]) + text[end:]


def fixture(root):
    # Compile the actual functions, with only count hooks and namespace isolation.
    chunks = []
    for mode in ['baseline', 'candidate']:
        text = (root / mode / 'source/tlc2/tool/gpu/GPUCheckedTla.cu').read_text()
        semantic = text[text.index('struct GpuSemanticRef {'):text.index('struct GpuTlaEvalSlot {')]
        # End precisely after the semantic state wrapper, before unrelated IR code.
        semantic = semantic[:semantic.index('\nstruct ', semantic.index('semanticCanonicalFingerprint32('))] if '\nstruct ' in semantic[semantic.index('semanticCanonicalFingerprint32('):] else semantic
        end = semantic.index('\n}', semantic.index('__device__ bool semanticCanonicalFingerprint32(')) + 2
        semantic = semantic[:end]
        norm = text[text.index('struct GpuNormalized64 {'):text.index('template<bool HasView, bool HasCalls = false>\n__device__ bool checkedStateFingerprint(')]
        for name in ['semanticFunctionPair', 'semanticRecordPair', 'semanticFunctionNext', 'semanticRecordNext']:
            if '__device__ bool ' + name + '(' not in semantic:
                continue
            semantic = body(semantic, name, lambda code: code.replace(
                'for (int i = 0; i < arity; i++) {', 'for (int i = 0; i < arity; i++) { CURSOR_COUNT(slots);'))
        semantic = body(semantic, 'semanticCompare', lambda code: code.replace(
            'int* comparison) {', 'int* comparison) { CURSOR_COUNT(compares);'))
        semantic = semantic.replace('unsigned long long id, int* token) {',
            'unsigned long long id, int* token) { CURSOR_COUNT(tokens);')
        constants = text[text.index('static const int GPU_TLA_TAG_NULL'):text.index('static const int GPU_TLA_FCN_DOMAIN_INTERVAL')]
        constants += 'static const int GPU_TLA_FCN_DOMAIN_INTERVAL = 1;\n'
        scalar = text[text.index('__host__ __device__ __forceinline__ int gpuTlaTag('):text.index('__host__ __device__ __forceinline__ long long gpuTlaHeader(')]
        signed = text[text.index('__host__ __device__ __forceinline__ int gpuTlaSignedAux('):]
        signed = signed[:signed.index('\n}') + 2]
        variables = '''
__device__ int dSemanticEnabled=1, dSemanticModelCount=2, dSemanticPermutationCount=2;
__device__ int dSemanticStringCount=40, dSemanticIdentityMode=0;
__device__ unsigned long long dSemanticFpPolynomial=0x911498ae0e66bad6ULL;
__device__ unsigned long long cSemanticFpTable[256];
__device__ int *dSemanticPermutationMap, *dSemanticModelTypes;
__device__ unsigned long long *dSemanticModelStrings, *dSemanticStringIds;
__device__ int *dSemanticStringTokens, *dSemanticStringOffsets;
__device__ unsigned short* dSemanticStringChars;
__device__ Counts counts;
'''
        chunks.append('namespace ' + mode + ' {\n' + variables + constants + scalar + signed + '\n' + semantic + '\n' + norm + '\n}\n')
    generated = '''#ifndef __CUDACC__
#define __host__
#define __device__
#define __forceinline__ inline
#endif
#ifndef CURSOR_COUNTS
#define CURSOR_COUNTS 1
#endif
struct Counts { unsigned long long slots=0, compares=0, tokens=0; };
#if CURSOR_COUNTS
#define CURSOR_COUNT(field) (++counts.field)
#else
#define CURSOR_COUNT(field) ((void)0)
#endif
''' + ''.join(chunks)
    (root / 'semantic-fixture.cuh').write_text(generated)
    save(root / 'fixture-source.json', dict(sha256=sha(root / 'semantic-fixture.cuh'),
        transform='Exact semantic functions extracted into two namespaces; isolated count hooks only. No production instrumentation.'))


def fixture_build(root, kind):
    source = root/'fixture-source/FingerprintCursorFixture.cu'
    if not source.exists():
        source.parent.mkdir()
        for name in ['FingerprintCursorFixture.cu','FingerprintCursorAdapter.cuh']:
            shutil.copy2(REPO/'tools/gpu_profile'/name,source.parent/name)
    if kind == 'host':
        argv = ['g++', '-O2', '-std=c++17', '-x', 'c++', '-I'+str(root), source, '-o', root / 'fixture-host']
    else:
        argv = ['/usr/local/cuda-12.4/bin/nvcc', '-O3', '-lineinfo', '-std=c++17', '-Xptxas=-v',
            '-gencode=arch=compute_60,code=sm_60', '-DCURSOR_COUNTS='+str(int(kind == 'count')),
            '-I'+str(root), source, '-o', root / ('fixture-'+kind)]
    result = run_bounded(root / ('fixture-build-'+kind), argv, 240)
    if result['exit_code']: raise SystemExit(1)


def revise_fixture(root):
    revised=root/'revised-fixture';revised.mkdir()
    shutil.copy2(root/'semantic-fixture.cuh',revised/'semantic-fixture.cuh')
    save(revised/'plan.json',dict(reason='Retain failed 130-frame GPU case; test host full depth and device boundary depth128 without changing stack98304. Add integrated walker scan assertions.',
        compile_budget_each_seconds=240, modes=['host','count','timing'], no_production_source_change=True))


def idle(root, label):
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name',
        '--format=csv,noheader'], text=True)
    save(root / (label+'-gpu.json'), dict(applications=apps))
    if GPU in apps: raise ValueError('GPU1 busy; do not overlap measurements')


def gpu_environment(root):
    return dict(CUDA_VISIBLE_DEVICES='1', CUDA_INJECTION64_PATH='', LD_PRELOAD='',
        LD_LIBRARY_PATH='/usr/local/cuda-12.4/lib64', LC_ALL='C',
        JAVA_TOOL_OPTIONS='', JDK_JAVA_OPTIONS='', _JAVA_OPTIONS='')


def fixture_run(root, kind, tool=None):
    label = 'fixture-'+kind+('-'+tool if tool else '-run')
    argv = [root / ('fixture-'+kind)]
    if kind != 'host': idle(root,label)
    if tool:
        argv = ['/usr/local/cuda-12.4/bin/compute-sanitizer','--tool',tool,
            '--error-exitcode','99']+argv
    result = run_bounded(root / label, argv, 120, env=gpu_environment(root))
    if result['exit_code']: raise SystemExit(1)


class MemorySampler:
    def __init__(self, gpu_uuid=GPU):
        self.lib = ctypes.CDLL('libnvidia-ml.so.1')
        self.gpu_uuid = gpu_uuid
        self.samples = []
        self.stop = threading.Event()
    def start(self):
        if self.lib.nvmlInit_v2() != 0: raise RuntimeError('NVML init')
        self.handle = ctypes.c_void_p()
        if self.lib.nvmlDeviceGetHandleByUUID(self.gpu_uuid.encode(),ctypes.byref(self.handle)) != 0:
            raise RuntimeError('NVML device')
        self.thread = threading.Thread(target=self.sample,daemon=True)
        self.thread.start()
    def sample(self):
        class Memory(ctypes.Structure):
            _fields_=[('total',ctypes.c_ulonglong),('free',ctypes.c_ulonglong),('used',ctypes.c_ulonglong)]
        start = time.monotonic()
        while not self.stop.is_set():
            memory=Memory()
            code=self.lib.nvmlDeviceGetMemoryInfo(self.handle,ctypes.byref(memory))
            self.samples.append(dict(seconds=time.monotonic()-start,code=code,used=memory.used))
            self.stop.wait(.1)
    def finish(self,path):
        self.stop.set();self.thread.join();self.lib.nvmlShutdown()
        save(path,dict(interval_seconds=.1,samples=self.samples,
            sampled_peak_device_bytes=max((row['used'] for row in self.samples if not row['code']),default=None),
            scope='Device-wide sampled high water, not exact instantaneous process allocation peak.'))


def model_compile(root, identity=False):
    if not identity:(root / 'driver').mkdir()
    files=[REPO / 'tools' / (name+'.java') for name in ['GpuModelWorkloadProbe','GpuCurrentFrontierOracle']]
    files.append(REPO/'tools/gpu_profile/GpuCursorIdentityProbe.java')
    label='identity-driver-build' if identity else 'model-driver-build'
    if identity and (root/label).exists():label='identity-driver-build-fixed-import'
    if identity and not (root/'identity-plan.json').exists():
        save(root/'identity-plan.json',dict(gpu_runs_max=6,run_seconds=180,
            order=['baseline-A','candidate-A','candidate-B','baseline-B','baseline-C','candidate-C'],
            states='At most 16 full values per each of eight MCno CPU BFS layers; exact input hashes compared.',
            observation='Existing identity validation JNI and nvprof kernel trace; separately report allocation/transfer-inclusive JNI wall. No fused phase wall inference.'))
    result=run_bounded(root / label,['/usr/local/jdk/jdk-12/bin/javac','--release','11',
        '-cp',root/'current.jar','-d',root/'driver']+files,120)
    save(root/label/'source-hashes.json',{str(path):sha(path) for path in files})
    if result['exit_code']: raise SystemExit(1)


def model_run(root, side, label, oracle=False, identity=False, depth=8, sanitizer=None,
              fingerprint_mode='fp64-digest'):
    gpu=side!='cpu'
    category = 'identity' if identity else 'model'
    if gpu:
        if side == 'candidate':
            artifact = json.loads((root/'candidate/artifact.json').read_text())
            if sha(root/'candidate/libtlc_gpu_checked_semantic.so') != artifact['sha256']:
                raise ValueError('candidate O3 artifact digest mismatch')
        idle(root, f'{category}-{label}')
    out = root / category / label
    env=gpu_environment(root)
    props={**FIXED,'tlc2.TLCGlobals.useGPU':str(gpu).lower(),
        'tlc.gpu.generic.execution.profile':'checked-auto','tlc.gpu.checked.semantic.backend':'unified',
        'tlc.gpu.generic.frontier':'gpu-segmented','tlc.gpu.generic.execution.report':'true',
        'tlc.gpu.checked.performance.report':'true','tlc.gpu.generic.stack.bytes':98304,
        'tlc.gpu.checked.identity':fingerprint_mode,
        'java.library.path':str(root/side),'java.io.tmpdir':str(root)}
    # Identical existing generation events in both libraries; no added phase timers.
    env['TLC_GPU_NORMALIZED64_EVENTS']='1'
    cp=str(root/'driver')+':'+str(root/'current.jar')+':'+str(REPO/'tlatools/org.lamport.tlatools/lib/gson/gson-2.8.6.jar')
    argv=['/usr/local/jdk/jdk-12/bin/java','-Xms2g','-Xmx8g','-XX:+UseParallelGC']+[
        '-D'+key+'='+str(value) for key,value in props.items()]+['-cp',cp,
        'tlc2.tool.gpu.'+('GpuCurrentFrontierOracle' if oracle else 'GpuModelWorkloadProbe'),
        'gpu' if gpu else 'cpu',REPO/'experiment/simple/MultiPaxos-SMR',
        'MultiPaxos_MC','MultiPaxos_MCno',str(depth),out/'output']
    if identity:
        if oracle or fingerprint_mode != 'fp64-digest':
            raise ValueError('Identity probe checks the FP64+digest validation kernel')
        argv=argv[:argv.index('tlc2.tool.gpu.GpuModelWorkloadProbe')]+[
            'tlc2.tool.gpu.GpuCursorIdentityProbe',out/'output']
        argv=['/usr/local/cuda-12.4/bin/nvprof','--print-gpu-trace','--csv']+argv
    if sanitizer:
        if not gpu or identity:
            raise ValueError('Sanitizer requires a GPU model run without nvprof')
        argv = ['/usr/local/cuda-12.4/bin/compute-sanitizer', '--tool', sanitizer,
            '--error-exitcode', '99', '--target-processes', 'application-only'] + argv
    sampler=MemorySampler() if gpu else None
    if sampler:sampler.start()
    try:result=run_bounded(out,argv,900 if sanitizer else 180,env=env,cwd=root)
    finally:
        if sampler:sampler.finish(out/'gpu-memory.json')
    if result['exit_code']:raise SystemExit(1)


def verify_source(root):
    old=(root/'baseline/source/tlc2/tool/gpu/GPUCheckedTla.cu').read_text()
    new=CU.read_text()
    checks={}
    for name in ['semanticSetNext','semanticSetCardinality','semanticFunctionPair','semanticRecordPair',
        'semanticCompare','semanticCanonicalFingerprint','normalizedShape64']:
        captured=[]
        for text in [old,new]:
            body(text,name,lambda code: captured.append(code) or code)
        checks[name+'_unchanged']=captured[0]==captured[1]
    stripped=new
    for name in ['semanticFunctionNext','semanticRecordNext']:
        stripped=body(stripped,name,lambda code:'')
    stripped=stripped.replace('// Sequential fingerprint walks retain the previous key instead of replaying ranks.','')
    for name in ['semanticValueFingerprint','semanticValueFingerprintPair','normalizedValue64']:
        old=body(old,name,lambda code:'')
        stripped=body(stripped,name,lambda code:'')
    checks['outside_fingerprint_and_helpers_unchanged']=''.join(old.split())==''.join(stripped.split())
    checks['frozen_candidate_matches_worktree']=sha(CU)==sha(root/'candidate/source/tlc2/tool/gpu/GPUCheckedTla.cu')
    manifest=json.loads((root/'before/manifest.json').read_text())
    own=REPO/'tools/gpu_profile/fingerprint_cursor_experiment.py'
    checks['other_existing_files_unchanged']=all(Path(path).is_file() and sha(path)==digest
        for path,digest in manifest['files'].items() if path not in [str(CU),str(own)])
    checks['index_unchanged']=subprocess.check_output(['git','diff','--cached','--binary'],cwd=REPO)==(root/'before/index.txt').read_bytes()
    checks['head_unchanged']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO)==(root/'before/head.txt').read_bytes()
    save(root/'source-protection.json',checks)
    print(json.dumps(checks,indent=2))
    if not all(checks.values()):raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['freeze', 'candidate', 'full-build', 'fixture', 'fixture-build',
        'fixture-run','model-compile','model-run','revise-fixture','identity-compile','verify-source'])
    parser.add_argument('root', nargs='?', type=Path)
    parser.add_argument('--kind', choices=['host','count','timing'], default='host')
    parser.add_argument('--tool', choices=['memcheck','initcheck','racecheck','synccheck'])
    parser.add_argument('--side',choices=['cpu','baseline','candidate'])
    parser.add_argument('--label')
    parser.add_argument('--oracle',action='store_true')
    parser.add_argument('--identity',action='store_true')
    parser.add_argument('--depth',type=int,choices=range(1,9),default=8)
    parser.add_argument('--fingerprint-mode', choices=['fp64-digest','normalized64'], default='fp64-digest')
    parser.add_argument('--calibrated',action='store_true')
    args = parser.parse_args()
    if args.action == 'freeze':
        freeze()
    elif args.action == 'candidate':
        candidate(args.root)
    elif args.action == 'fixture':
        fixture(args.root)
    elif args.action == 'fixture-build':
        fixture_build(args.root,args.kind)
    elif args.action == 'revise-fixture':
        revise_fixture(args.root)
    elif args.action == 'fixture-run':
        fixture_run(args.root,args.kind,args.tool)
    elif args.action == 'model-compile':
        model_compile(args.root)
    elif args.action == 'identity-compile':
        model_compile(args.root,True)
    elif args.action == 'model-run':
        model_run(args.root,args.side,args.label,args.oracle,args.identity,args.depth,args.tool,args.fingerprint_mode)
    elif args.action == 'verify-source':
        verify_source(args.root)
    else:
        full_build(args.root,args.calibrated)
