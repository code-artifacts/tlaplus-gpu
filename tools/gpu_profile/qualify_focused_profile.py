#!/usr/bin/env python3
"""Isolated, bounded qualification; never edits an existing source or report."""
import argparse
import difflib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

REPO = Path(__file__).resolve().parents[2]
SRC = REPO/'tlatools/org.lamport.tlatools/src'
HERE = Path(__file__).resolve().parent
OLD = Path('/data/tmp/tlc-focused-profile-20261116.WClXSj')
CU = Path('tlc2/tool/gpu/GPUCheckedTla.cu')
BODY = CU.with_name('GPUCheckedTlaEvalBody.cuh')
GPU = 'GPU-6f261a03-be26-9ada-9586-97a95176ce4d'
FIXED = {
    'tlc.gpu.generic.batch.states': 32768,
    'tlc.gpu.generic.frontier.segment.max.states': 32768,
    'tlc.gpu.generic.gpu.segment.accepted.max.states': 1048576,
    'tlc.gpu.generic.gpu.segment.output.max.states': 32768,
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2)+'\n')


def command(argv, cwd=REPO):
    return subprocess.check_output(argv, cwd=cwd)


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, HERE/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def snapshot():
    root = Path(tempfile.mkdtemp(prefix='tlc-profile-qualification-20261117.', dir='/data/tmp'))
    before = root/'before'; before.mkdir()
    for name, argv in [('status', ['git','status','--porcelain','-uall']),
                       ('dirty', ['git','diff','--binary']),
                       ('index', ['git','diff','--cached','--binary']),
                       ('head', ['git','rev-parse','HEAD']),
                       ('branch', ['git','rev-parse','--abbrev-ref','HEAD'])]:
        (before/(name+'.txt')).write_bytes(command(argv))
    names = command(['git','ls-files','-c','-o','--exclude-standard','-z']).split(b'\0')
    paths = {REPO/os.fsdecode(n) for n in names if n}
    paths.update([REPO/'libtlc_gpu_checked_semantic.so', REPO/'libtlc_gpu.so',
                  REPO/'tlatools/org.lamport.tlatools/dist/tla2tools.jar'])
    protected = {str(p): sha(p) for p in sorted(paths) if p.is_file()}
    sources = {str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*') if p.is_file()}
    old_manifest = json.loads((OLD/'frozen/manifest.json').read_text())
    comparison = dict(source_matches_previous=sources == old_manifest['source'],
                      source_changes=[p for p in sources if sources[p] != old_manifest['source'].get(p)],
                      production_artifacts={str(p):dict(bytes=p.stat().st_size,sha256=sha(p))
                        for p in paths if p.name in ['tla2tools.jar','libtlc_gpu.so','libtlc_gpu_checked_semantic.so'] and p.is_file()})
    save(before/'manifest.json', dict(protected=protected, source=sources,
         old_evidence=str(OLD), previous_comparison=comparison))
    env = {**os.environ, 'LC_ALL':'C'}
    for name, argv in [('gpu', ['nvidia-smi','-q']), ('processes', ['ps','-eo','pid,ppid,etimes,args']),
                       ('nvcc', ['/usr/local/cuda-12.4/bin/nvcc','--version']),
                       ('java', ['/usr/local/jdk/jdk-12/bin/java','-version'])]:
        p = subprocess.run(argv, capture_output=True, env=env)
        (before/(name+'.txt')).write_bytes(p.stdout+p.stderr)
    save(root/'qualification-plan.json', dict(fixed=FIXED,
        build_budget_seconds=1200, max_full_builds=3,
        stop='Stop full builds and performance attribution if the instrumented O3 build fails. No O0 fallback.',
        lifecycle_build_seconds=120, lifecycle_run_seconds=60,
        gpu_run_seconds=180, models=['GGpuRecursiveBoundRecords','GGpuActionWrappersSmall','MultiPaxos_MCno prefix 4'],
        calibration=dict(warmup='One fresh-process pass per mode; first descriptor excluded separately.',
                         modes=['compile-off','runtime-off','count','cycles'],
                         order=['off,count,cycles,compile-off','compile-off,cycles,count,off','off,count,cycles,compile-off'],
                         max_pairs=3, max_processes=16,
                         criteria='All correctness checks; stable windows >=100ms fused and >=1s Native; baseline range/median <=10%; each mode median overhead <=5% for fused and Native, no pair >10%; otherwise inconclusive/fail.',
                         no_workload_enlargement=True),
        no_deep_run=True, optimization_authorized=False))
    print(root, flush=True)


def run_bounded(out, argv, seconds, env=None, cwd=REPO):
    out.mkdir(parents=True, exist_ok=False)
    save(out/'command.json', dict(argv=list(map(str,argv)), budget_seconds=seconds,
                                 environment=env or {}))
    actual_env = {**os.environ, 'LC_ALL':'C', **(env or {})}
    started = time.monotonic(); timed_out = False; observations = []
    with (out/'run.log').open('w') as log:
        proc = subprocess.Popen(list(map(str,argv)), cwd=cwd, env=actual_env,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while proc.poll() is None:
            elapsed = time.monotonic()-started
            if elapsed >= seconds:
                timed_out = True; os.killpg(proc.pid, signal.SIGTERM)
                try: proc.wait(timeout=5)
                except subprocess.TimeoutExpired: os.killpg(proc.pid, signal.SIGKILL); proc.wait()
                break
            try: proc.wait(timeout=min(10,max(.1,seconds-elapsed)))
            except subprocess.TimeoutExpired: pass
            if argv and 'nvcc' in str(argv[0]):
                rows = subprocess.run(['ps','-eo','pid,ppid,pgid,etimes,pcpu,rss,args'],
                                      capture_output=True,text=True,env=actual_env).stdout
                observations.append(dict(elapsed=time.monotonic()-started,
                    processes=[line for line in rows.splitlines() if len(line.split())>=3 and line.split()[2]==str(proc.pid)]))
    if observations: save(out/'compiler-processes.json',observations)
    result = dict(exit_code=proc.returncode,timed_out=timed_out,wall_seconds=time.monotonic()-started,
                  log_sha256=sha(out/'run.log'))
    save(out/'result.json',result)
    print(json.dumps(dict(directory=str(out),**result)),flush=True)
    return result


def protect(root):
    manifest = json.loads((root/'before/manifest.json').read_text())
    changed = [p for p,h in manifest['protected'].items() if not Path(p).is_file() or sha(p)!=h]
    source = {str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*') if p.is_file()}
    own = [p for p in changed if Path(p)==Path(__file__).resolve()]
    state = dict(existing_file_count=len(manifest['protected']), existing_file_changes=[p for p in changed if p not in own], task_tool_updates=own,
                 source_unchanged=source==manifest['source'])
    for name,argv in [('head',['git','rev-parse','HEAD']), ('branch',['git','rev-parse','--abbrev-ref','HEAD']),
                      ('dirty',['git','diff','--binary']), ('index',['git','diff','--cached','--binary'])]:
        state[name+'_unchanged'] = command(argv)==(root/'before'/(name+'.txt')).read_bytes()
    save(root/'protection.json',state); print(json.dumps(state,indent=2))


def device_header():
    old = load_tool('prepare_focused_profile')
    text = (HERE/'FocusedFusedProfile.cuh').read_text().split('inline bool on() {')[0]
    text = old.once(text, '__device__ bool enabled;', '__device__ bool enabled;\n__device__ bool timing;')
    text = old.once(text, 'c.ticks[c.owner] += now-c.last; old=c.owner; c.owner=owner; c.last=now;',
                    'if(timing)c.ticks[c.owner] += now-c.last; old=c.owner; c.owner=owner; c.last=now;')
    text = text.replace('auto now=clock64();', 'auto now=timing ? clock64() : 0ULL;')
    text = old.once(text, 'c.ticks[c.owner] += now-c.last; c.owner=old; c.last=now;',
                    'if(timing)c.ticks[c.owner] += now-c.last; c.owner=old; c.last=now;')
    text = old.once(text, 'c.last=clock64();', 'c.last=timing ? clock64() : 0ULL;')
    text = old.once(text, 'c.ticks[c.owner]+=clock64()-c.last;', 'if(timing)c.ticks[c.owner]+=clock64()-c.last;')
    return text+(HERE/'QualifiedProfileRuntime.cuh').read_text()


def transform(original):
    old = load_tool('prepare_focused_profile')
    text = old.instrument(original)
    text = old.once(text, 'focused_profile::reset(gGpuComputeStream)',
                    'focused_profile::reset(gGpuComputeStream, stateCount)')
    anchor = ('    if (err == cudaSuccess) err = cudaStreamSynchronize(gGpuComputeStream);\n'
              '    if (err == cudaSuccess && fusedTimer.enabled) {')
    text = old.body(text, 'gpuSegmentProcessInput', lambda s: old.once(s, anchor,
        '    FOCUSED(if (err == cudaSuccess) err = focused_profile::enqueue(gGpuComputeStream);)\n'+anchor))
    # The emit already follows the original fence and all device data reads are gone from emit.
    text = old.once(text,
        'FOCUSED(if (focused_profile::emit(gGenericDepth + 1, sourceBase, stateCount) != cudaSuccess)',
        'FOCUSED(if (err == cudaSuccess && focused_profile::emit(gGenericDepth + 1, sourceBase, stateCount) != cudaSuccess)')
    anchor = '        allocationName = "GPU-segmented accepted staging";'
    text = old.once(text, anchor,
        '        FOCUSED(allocationName = "qualified statistics initialization";\n'
        '        if ((allocationErr = focused_profile::initialize()) != cudaSuccess) goto allocation_failed;)\n'+anchor)
    return text


def prepare(root):
    manifest = json.loads((root/'before/manifest.json').read_text())
    current = {str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*') if p.is_file()}
    if current != manifest['source']: raise ValueError('source changed since snapshot')
    previous = json.loads((OLD/'frozen/manifest.json').read_text())
    if current != previous['source']: raise ValueError('previous baseline does not match source')
    frozen = root/'frozen'
    if not frozen.exists():
        frozen.mkdir()
        shutil.copytree(SRC,frozen/'source')
        shutil.copy2(OLD/'frozen/current.jar',frozen/'current.jar')
        shutil.copytree(OLD/'frozen/native',frozen/'native')
        save(frozen/'manifest.json',dict(source=current,artifacts={str(p):sha(p) for p in
             [frozen/'current.jar',frozen/'native/libtlc_gpu_checked_semantic.so']},
             metrics=previous['metrics'],owners=previous['owners'],reuse=str(OLD/'frozen/manifest.json')))
    elif json.loads((frozen/'manifest.json').read_text())['source']!=current:
        raise ValueError('frozen source mismatch')
    out = root/'profile'
    if (out/'source-hashes.json').exists(): raise ValueError('completed product is immutable')
    out.mkdir(exist_ok=True); (out/'native').mkdir(exist_ok=True)
    if not (out/'source').exists():shutil.copytree(frozen/'source',out/'source')
    original = (frozen/'source'/CU).read_text(); modified = transform(original)
    (out/'source'/CU).write_text(modified)
    old = load_tool('prepare_focused_profile')
    b = (out/'source'/BODY).read_text()
    (out/'source'/BODY).write_text(old.once(b, '        const int op = (int) program[pc];',
        '        const int op = (int) program[pc];\n        FOCUSED(focused_profile::instruction();)'))
    (out/'source'/CU.parent/'FocusedFusedProfile.cuh').write_text(device_header())
    (out/'source.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),modified.splitlines(True))))
    save(out/'source-hashes.json',{str(p.relative_to(out/'source')):sha(p) for p in (out/'source').rglob('*') if p.is_file()})
    print('prepared',out,flush=True)


def build(root, product='profile'):
    plan=json.loads((root/'qualification-plan.json').read_text())
    source=root/'profile/source'/CU
    dest=root/product/'native';dest.mkdir(parents=True,exist_ok=True)
    keep=root/product/'keep';keep.mkdir(exist_ok=False)
    argv=['/usr/local/cuda-12.4/bin/nvcc','-O3','-lineinfo','-std=c++17','-Xptxas=-v',
          '-gencode=arch=compute_60,code=sm_60','-shared','-Xcompiler','-fPIC',
          '-DTLC_FOCUSED_PROFILE='+('0' if product=='compile-off' else '1'),
          '--verbose','--keep','--keep-dir',str(keep),
          '-I/usr/local/jdk/jdk-12/include','-I/usr/local/jdk/jdk-12/include/linux',
          str(source),'-o',str(dest/'libtlc_gpu_checked_semantic.so')]
    result=run_bounded(root/product/'build',argv,plan['build_budget_seconds'])
    if result['exit_code']==0:
        save(root/product/'artifact.json',dict(path=str(dest/'libtlc_gpu_checked_semantic.so'),
             bytes=(dest/'libtlc_gpu_checked_semantic.so').stat().st_size,sha256=sha(dest/'libtlc_gpu_checked_semantic.so')))
    return result


def component_build(root):
    out=root/'component';out.mkdir(exist_ok=False)
    shutil.copy2(HERE/'QualifiedProfileLifecycle.cu',out/'QualifiedProfileLifecycle.cu')
    (out/'FocusedFusedProfile.cuh').write_text(device_header())
    argv=['/usr/local/cuda-12.4/bin/nvcc','-O3','-lineinfo','-std=c++17','-Xptxas=-v',
          '-gencode=arch=compute_60,code=sm_60',str(out/'QualifiedProfileLifecycle.cu'),
          '-o',str(out/'lifecycle')]
    result=run_bounded(out/'build',argv,120)
    if result['exit_code']==0:save(out/'artifact.json',dict(sha256=sha(out/'lifecycle'),
        header_sha256=sha(out/'FocusedFusedProfile.cuh')))
    return result


def gpu_available(out):
    apps=command(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader']).decode()
    devices=command(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader']).decode()
    save(out,dict(applications=apps,devices=devices))
    if GPU in apps:raise RuntimeError('GPU1 busy; no concurrent experiment allowed')


def component_run(root, mode, phase, sanitizer=None):
    name='-'.join([mode,str(phase)]+([sanitizer] if sanitizer else []))
    gpu_available(root/('component-device-'+name+'.json'))
    argv=[root/'component/lifecycle',mode,str(phase)]
    if sanitizer:
        argv=['/usr/local/cuda-12.4/bin/compute-sanitizer','--tool',sanitizer,'--error-exitcode','99']+(
            ['--leak-check','full'] if sanitizer=='memcheck' else [])+argv
    result=run_bounded(root/'component/runs'/name,argv,60,
                       dict(CUDA_VISIBLE_DEVICES='1',
                            LD_LIBRARY_PATH='/usr/local/cuda-12.4/lib64',
                            QUALIFIED_FIXED_PARAMETERS=json.dumps(FIXED)))
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['snapshot','protect','prepare','build','build-off','component-build','component-run']);p.add_argument('root',nargs='?',type=Path)
    p.add_argument('--mode',choices=['off','count','cycles'],default='count');p.add_argument('--phase',type=int,default=0)
    p.add_argument('--sanitizer',choices=['memcheck','initcheck','racecheck','synccheck'])
    a=p.parse_args()
    if a.action=='snapshot':snapshot()
    elif a.action=='protect':protect(a.root)
    elif a.action=='prepare':prepare(a.root)
    elif a.action=='component-build':
        result=component_build(a.root)
        sys.exit(124 if result['timed_out'] else result['exit_code'])
    elif a.action=='component-run':
        result=component_run(a.root,a.mode,a.phase,a.sanitizer)
        sys.exit(124 if result['timed_out'] else result['exit_code'])
    else:
        result=build(a.root,'compile-off' if a.action=='build-off' else 'profile')
        sys.exit(124 if result['timed_out'] else result['exit_code'])
