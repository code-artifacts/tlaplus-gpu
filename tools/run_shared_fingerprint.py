#!/usr/bin/env python3
"""Isolated single-mechanism experiment; never replaces the production JAR/.so."""
import argparse
import difflib
import os
from pathlib import Path
import shutil
import subprocess
from run_four_model_current import REPO, JAR, JDK, PROPS, digest, run, save

SOURCE = REPO/'tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu'
OLD = '''        if (!semanticValueFingerprint(value, fp, 0, &fp)) return false;
        if (digest != NULL && !semanticValueFingerprint(value, secondary, 0,
                &secondary, true)) return false;'''
NEW = '''        if (digest != NULL) {
            GpuSemanticFingerprintPair pair = {fp, secondary};
            if (!semanticValueFingerprintPair(value, &pair, 0)) return false;
            fp = pair.fp;
            secondary = pair.digest;
        } else if (!semanticValueFingerprint(value, fp, 0, &fp)) return false;'''
INIT = '''        if (error == cudaSuccess) {
            error = cudaMemset(gSemanticVisitedDigestPageHost[page], 0,
                    (size_t) entries * sizeof(unsigned long long));
        }
'''

def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('source hook count: ' + old[:100])
    return text.replace(old, new)

def environment(root):
    env = {k:v for k,v in os.environ.items() if not k.startswith('TLC_GPU_')
           and k not in ('JAVA_TOOL_OPTIONS','JDK_JAVA_OPTIONS','_JAVA_OPTIONS','CLASSPATH')}
    env.update(CUDA_VISIBLE_DEVICES='1', LC_ALL='C', TMPDIR=str(root),
               LD_LIBRARY_PATH='/usr/local/cuda-12.4/lib64')
    return env

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--stage', choices=('prepare','replay','replay-run','build','bench','accepted','profile','sanitize'), required=True)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--source', type=Path, default=SOURCE,
                   help='unmodified baseline source for a new isolated prepare')
    p.add_argument('--tool', choices=('memcheck','initcheck','racecheck','synccheck'), default='memcheck')
    args = p.parse_args(); root = args.out.resolve()
    if not str(root).startswith('/data/tmp/'): raise ValueError('isolated root required')
    root.mkdir(exist_ok=True); env = environment(root)
    if args.stage == 'prepare':
        original = args.source.read_text()
        (root/'baseline-original.cu').write_text(original)
        fixed = once(original, '        if (error == cudaSuccess) {\n            error = cudaMalloc(&gSemanticVisitedIdPageHost[page],',
                     INIT + '        if (error == cudaSuccess) {\n            error = cudaMalloc(&gSemanticVisitedIdPageHost[page],')
        canonical = original[original.index('__device__ bool semanticCanonicalFingerprint('):original.index('__device__ bool semanticCanonicalFingerprint32(')]
        helper = (REPO/'tools/GpuSharedFingerprint.cuh').read_text()
        candidate = once(fixed, '__device__ bool semanticCanonicalFingerprint(', helper+'\n__device__ bool semanticCanonicalFingerprint(')
        candidate = once(candidate, OLD, NEW)
        for name, text in [('baseline',fixed),('candidate',candidate)]:
            build = root/name; build.mkdir()
            (build/'GPUCheckedTla.cu').write_text(text)
            (build/'reference.cuh').write_text(canonical.replace('semanticCanonicalFingerprint(', 'referenceCanonicalFingerprint('))
            (build/'source.diff').write_text(''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True))))
        subprocess.run(['git','status','--short','--branch'],cwd=REPO,stdout=(root/'git-start.txt').open('w'),check=True)
        save(root/'manifest.json',dict(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
            production_hashes={str(p):digest(p) for p in [SOURCE,JAR,REPO/'libtlc_gpu_checked_semantic.so']},
            protocol='3 AB/BA/AB independent pairs, no discarded samples, 300s timeout; bounded depth12',
            common_initialization_fix=True, properties=PROPS, noinline_in_baseline='__noinline__ bool gpuTlaNextNestedCandidate' in original))
        return
    if args.stage in ('build','replay'):
        for name in (['candidate'] if args.stage == 'replay' else ['baseline','candidate']):
            build = root/name
            cmd = ['/usr/local/cuda-12.4/bin/nvcc','-O3','-lineinfo','-std=c++17','-Xptxas=-v',
                   '-I/usr/local/jdk/jdk-12/include','-I/usr/local/jdk/jdk-12/include/linux']
            if args.stage == 'replay':
                shutil.copy2(REPO/'tools/GpuSharedFingerprintReplay.cu', build/'replay.cu')
                cmd += ['-DSYMMETRY_SOURCE="'+str(build/'GPUCheckedTla.cu')+'"',build/'replay.cu','-o',build/'replay']
            else:
                cmd += ['-shared','-Xcompiler','-fPIC',build/'GPUCheckedTla.cu','-o',build/'libtlc_gpu_checked_semantic.so']
            row = run(root,'compile-'+args.stage+'-'+name,cmd,env,600)
            if row['exit_code']: raise SystemExit(row['exit_code'])
        save(root/('hashes-'+args.stage+'.json'),{str(p):digest(p) for n in ('baseline','candidate') for p in (root/n).iterdir() if p.is_file()})
        return
    prior = Path('/data/tmp/tlc-four-model-e45f948.p4M4fp')
    if args.stage == 'replay-run':
        rows = []
        for model in ('Dijkstra','KVStore','CoffeeCan','MultiPaxos'):
            fixture = prior/('fixtures-'+model+'-01-probe')/'output/replay.bin'
            row = run(root,'shared-replay-'+model,[root/'candidate/replay',fixture,root/('replay-'+model+'.tsv'),'4'],env,300)
            rows.append(row); save(root/'replay-results.json',rows)
            if row['exit_code'] not in (0,65): raise SystemExit(row['exit_code'])
        return
    cp = str(prior/'classes')+':'+str(JAR)
    if args.stage == 'bench':
        order = [(r,n) for r in range(args.rounds) for n in (('baseline','candidate') if r%2==0 else ('candidate','baseline'))]
        save(root/'bench-protocol.json',dict(order=order,timeout_seconds=300,
            all_samples_retained=True,trace=False,sanitizer=False,resource_tracking=False,
            source_hashes={n:digest(root/n/'GPUCheckedTla.cu') for n in ('baseline','candidate')},
            library_hashes={n:digest(root/n/'libtlc_gpu_checked_semantic.so') for n in ('baseline','candidate')},
            scope='12-layer e45 bounded driver; common digest initialization fix; no noinline boundary'))
    elif args.stage == 'profile': order = [(0,'baseline'),(0,'candidate')]
    else: order = [(0,'candidate')]
    rows = []
    for round_no, name in order:
        label = '%s-%s-%02d%s'%(args.stage,name,round_no,('-'+args.tool if args.stage=='sanitize' else ''))
        props = dict(PROPS, **{'java.library.path':str(root/name), 'java.io.tmpdir':str(root),
                     'tlc.gpu.checked.performance.report':str(args.stage=='profile').lower()})
        cmd = [JDK/'java','-Xms128m','-Xmx4g','-XX:+UseParallelGC']
        cmd += ['-D%s=%s'%item for item in props.items()]
        cmd += ['-cp',cp, 'tlc2.tool.gpu.'+('GpuCurrentFrontierOracle' if args.stage=='accepted' else 'GpuModelWorkloadProbe'),
                'gpu',REPO/'experiment/simple/MultiPaxos-SMR','MultiPaxos_MC','MultiPaxos_MC',
                str(2 if args.stage=='sanitize' else 12),root/label/'output']
        if args.stage == 'profile': cmd = ['/usr/local/cuda-12.4/bin/nvprof','--print-gpu-trace','--csv'] + cmd
        if args.stage == 'sanitize': cmd = ['/usr/local/cuda-12.4/bin/compute-sanitizer','--tool',args.tool,'--error-exitcode','99'] + (['--leak-check','full'] if args.tool=='memcheck' else []) + cmd
        if args.stage == 'bench':
            run(root,label+'-device-before',['nvidia-smi','--query-gpu=index,uuid,temperature.gpu,clocks.sm,power.draw,memory.used,utilization.gpu','--format=csv'],env,15)
        row = run(root,label,cmd,env,600 if args.stage in ('profile','sanitize') else 300)
        if args.stage == 'bench':
            run(root,label+'-device-after',['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv'],env,15)
        rows.append(row); save(root/(args.stage+('-'+args.tool if args.stage=='sanitize' else '')+'-results.json'),rows)
        if row['exit_code']: raise SystemExit(row['exit_code'])

if __name__ == '__main__':
    main()
