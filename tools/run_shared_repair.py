#!/usr/bin/env python3
"""e45-only repair/optimization experiment with immutable isolated artifacts."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

from run_four_model_current import REPO, JAR, JDK, PROPS, digest, run, save
from run_shared_fingerprint import environment, OLD, NEW, once

PRIOR = Path('/data/tmp/tlc-shared-fingerprint-20261108')
CUDA = REPO/'tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu'
JAVA = CUDA.parent
RUNTIME = ['GpuCheckedAutoFrontier', 'GpuTlaCheckedFrontier', 'GpuCheckedSemanticRuntime', 'GpuCsrEdgePipeline']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--stage', choices=['freeze','reproduce','build','compile','regress','failures','coffee','coffee-profile','exact','accepted','bench','profile','sanitizer'], required=True)
    p.add_argument('--artifact', choices=['fixed','shared'], default='shared')
    p.add_argument('--tool', default='memcheck', choices=['memcheck','initcheck','racecheck','synccheck'])
    p.add_argument('--model', default='MultiPaxos', choices=['MultiPaxos','Dijkstra','KVStore'])
    p.add_argument('--depth', type=int, default=12, choices=range(1,13))
    p.add_argument('--tag', default='')
    p.add_argument('--rounds', type=int, default=4)
    p.add_argument('--case')
    a=p.parse_args(); root=a.out.resolve()
    if not str(root).startswith('/data/tmp/'): raise ValueError('isolated root required')
    env=environment(root); rows=[]
    lib=REPO/'tlatools/org.lamport.tlatools/lib'
    deps=[JAR,lib/'junit-4.12.jar',lib/'hamcrest-core-1.3.jar']
    frozen_cp=':'.join(map(str,[PRIOR/'classes',*deps]))
    cp=':'.join(map(str,[root/'runtime-classes',root/'test-classes',*deps]))
    def invoke(name,cmd,timeout=600,extra=None):
        row=run(root,name,cmd,dict(env,**(extra or {})),timeout)
        if extra: save(root/name/'extra-environment.json',extra)
        rows.append(row); save(root/('results-'+a.stage+a.tag+'.json'),rows)
        return row
    def java(artifact,main,args,classes=None,profile=False):
        props=dict(PROPS,**{'java.library.path':str(root/artifact),'java.io.tmpdir':str(root),
            'tlc.gpu.checked.performance.report':str(profile).lower(),'tlc.gpu.checked.test.device':'true'})
        return [JDK/'java','-Xms128m','-Xmx4g','-XX:+UseParallelGC']+[
            '-D%s=%s'%item for item in props.items()]+['-cp',classes or cp,'tlc2.tool.gpu.'+main]+list(args)
    if a.stage=='freeze':
        for name in ('frozen','old-shared','start','runtime-classes','test-classes'):(root/name).mkdir()
        original=subprocess.check_output(['git','show','HEAD:'+str(CUDA.relative_to(REPO))],cwd=REPO)
        (root/'frozen/GPUCheckedTla.cu').write_bytes(original)
        for name in ('GPUCheckedTla.cu','libtlc_gpu_checked_semantic.so'):
            shutil.copy2(PRIOR/'candidate'/name,root/'old-shared'/name)
        shutil.copy2(CUDA,root/'start/GPUCheckedTla.cu')
        for n in RUNTIME:shutil.copy2(JAVA/(n+'.java'),root/'start'/(n+'.java'))
        hashes=json.loads((PRIOR/'final-provenance.json').read_text())['protected']
        for row in hashes:
            if digest(row['path'])!=row['sha256']:raise ValueError('protected mismatch '+row['path'])
        save(root/'start-manifest.json',dict(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
            protected=hashes,files={str(f):digest(f) for f in (root/'start').iterdir()},properties=PROPS,
            baseline_original_sha256=digest(root/'frozen/GPUCheckedTla.cu'),
            old_shared_sha256=digest(root/'old-shared/libtlc_gpu_checked_semantic.so')))
        build=root/'frozen'
        command=['/usr/local/cuda-12.4/bin/nvcc','-O3','-lineinfo','-std=c++17','-Xptxas=-v','-shared','-Xcompiler','-fPIC',
            '-I/usr/local/jdk/jdk-12/include','-I/usr/local/jdk/jdk-12/include/linux',build/'GPUCheckedTla.cu','-o',build/'libtlc_gpu_checked_semantic.so']
        result=invoke('build-frozen',command)
        raise SystemExit(result['exit_code'])
    if a.stage=='reproduce':
        for artifact in ('frozen','old-shared'):
            invoke('repro-fp64-'+artifact,java(artifact,'GpuSharedTestMethod',[
                'tlc2.tool.gpu.GpuCheckedSemanticDeviceTest','deviceCanonicalizationAndSetToSeqMatchTlc'],frozen_cp))
            for case in ('gpu-action','fair-empty'):
                invoke('repro-'+case+'-'+artifact,java(artifact,'GpuSharedRuntimeChecks',[case],frozen_cp))
            args=['gpu',REPO/'experiment/simple/KVStore','MCKVsnap','MCKVsnap','2',root/('repro-kv-'+artifact+'-output')]
            invoke('repro-kv-initcheck-'+artifact,['/usr/local/cuda-12.4/bin/compute-sanitizer','--tool','initcheck','--error-exitcode','99']+
                java(artifact,'GpuModelWorkloadProbe',args,frozen_cp))
        return
    if a.stage=='build':
        source=CUDA.read_text(); pair=source[source.index('// Share semantic ordering'):source.index('__device__ bool semanticCanonicalFingerprint(')]
        fixed=once(once(source,pair,''),NEW,OLD)
        for name,text in [('fixed',fixed),('shared',source)]:
            build=root/name;build.mkdir();(build/'GPUCheckedTla.cu').write_text(text)
            command=['/usr/local/cuda-12.4/bin/nvcc','-O3','-lineinfo','-std=c++17','-Xptxas=-v','-shared','-Xcompiler','-fPIC',
                '-I/usr/local/jdk/jdk-12/include','-I/usr/local/jdk/jdk-12/include/linux',build/'GPUCheckedTla.cu','-o',build/'libtlc_gpu_checked_semantic.so']
            result=invoke('build-'+name,command)
            if result['exit_code']:raise SystemExit(result['exit_code'])
        save(root/'native-hashes.json',{str(f):digest(f) for n in ('fixed','shared','frozen','old-shared')
            for f in (root/n).iterdir() if f.suffix in ('.cu','.so')})
        return
    if a.stage=='compile':
        inputs=[JAVA/(n+'.java') for n in RUNTIME]
        result=invoke('compile-runtime'+a.tag,[JDK/'javac','-source','8','-target','8','-implicit:none','-sourcepath','',
            '-cp',str(JAR),'-d',root/'runtime-classes']+inputs)
        if result['exit_code']:raise SystemExit(result['exit_code'])
        tests=[REPO/'tools'/(n+'.java') for n in ('GpuSharedRuntimeChecks','GpuSharedTestMethod','GpuSharedCandidateOracle',
            'GpuCurrentFrontierOracle','GpuModelWorkloadProbe')]
        tests += list((REPO/'tools').glob('GpuRepair*.java'))
        tests += [REPO/'tlatools/org.lamport.tlatools/test/tlc2/tool/gpu'/(n+'.java') for n in
            ('AbstractGpuCheckedSimpleModelTest','GpuCheckedUnifiedDeviceTest','GpuCheckedSemanticDeviceTest',
             'GpuCheckedSemanticRuntimeTest','GpuCsrEdgePipelineTest')]
        result=invoke('compile-tests'+a.tag,[JDK/'javac','-source','8','-target','8','-implicit:none','-sourcepath','',
            '-cp',cp,'-d',root/'test-classes']+tests)
        save(root/('java-hashes'+a.tag+'.json'),dict(inputs={str(f):digest(f) for f in inputs+tests},
            dependencies={str(f):digest(f) for f in deps},classes={str(f):digest(f) for n in ('runtime-classes','test-classes') for f in (root/n).rglob('*.class')},
            scope='four runtime classes and test/helper classes rebuilt; dependency JAR unchanged, not full Java build'))
        raise SystemExit(result['exit_code'])
    if a.stage=='regress':
        methods=['mixedChecksAndSymmetricInitialStatesShareOneVisited','cpuLabelsAndCpuSccConsumeTheCanonicalGraph',
            'mixedHostActionAndLiveChecksIncludeSyntheticStuttering','hostInvariantFailureDoesNotCommitTheFailingLayer','gpuInvariantFailureDoesNotFallBackToHost']
        for method in methods:invoke('regress-'+a.artifact+'-'+method+a.tag,java(a.artifact,'GpuSharedTestMethod',['tlc2.tool.gpu.GpuCheckedUnifiedDeviceTest',method]))
        invoke('regress-fp64-'+a.artifact+a.tag,java(a.artifact,'GpuSharedTestMethod',['tlc2.tool.gpu.GpuCheckedSemanticDeviceTest','deviceCanonicalizationAndSetToSeqMatchTlc']))
        for case in ('gpu-action','host-action','accepted','visited','fair-empty','fair-live'):
            invoke('regress-'+case+'-'+a.artifact+a.tag,java(a.artifact,'GpuSharedRuntimeChecks',[case]))
        return
    if a.stage=='exact':
        trace=root/('exact-traces'+a.tag);trace.mkdir()
        result=invoke('exact'+a.tag,java('trace','GpuSharedCandidateOracle',[str(a.depth),root/('exact-output'+a.tag)]),extra={'TLC_SHARED_TRACE_DIR':str(trace)})
        raise SystemExit(result['exit_code'])
    if a.stage=='failures':
        for case in ('before','after','csr','accepted-capacity','heap'):
            extra={'TLC_GPU_CHECKED_TEST_HOOKS':'1','TLC_GPU_CHECKED_TEST_COMMIT':case} if case in ('before','after') else {}
            result=invoke('failure-'+a.artifact+'-'+case+a.tag,java(a.artifact,'GpuRepairFailures',[case]),extra=extra)
            if result['exit_code']:raise SystemExit(result['exit_code'])
        return
    if a.stage in ('coffee','coffee-profile'):
        for r in range(a.rounds):
            for artifact in (('fixed','shared') if r%2==0 else ('shared','fixed')):
                label=a.stage+'-'+artifact+'-%02d'%r+a.tag
                command=java(artifact,'GpuRepairCoffeeSlice',[root/(label+'-output')],profile=a.stage=='coffee-profile')
                if a.stage=='coffee-profile':command=['/usr/local/cuda-12.4/bin/nvprof','--print-gpu-trace','--csv']+command
                result=invoke(label,command)
                if result['exit_code']:raise SystemExit(result['exit_code'])
        return
    folder,module={'MultiPaxos':('MultiPaxos-SMR','MultiPaxos_MC'),'Dijkstra':('Dijkstra','MC'),'KVStore':('KVStore','MCKVsnap')}[a.model]
    if a.stage in ('bench','profile'):
        order=[(r,n) for r in range(a.rounds) for n in (('fixed','shared') if r%2==0 else ('shared','fixed'))]
        save(root/('protocol-'+a.stage+a.tag+'.json'),dict(order=order,timeout=300,properties=PROPS,all_samples_retained=True,
            model=a.model,depth=a.depth,trace=False,sanitizer=False,detail_timers=a.stage=='profile'))
        for r,artifact in order:
            label='%s-%s-%s-%02d%s'%(a.stage,a.model,artifact,r,a.tag)
            command=java(artifact,'GpuModelWorkloadProbe',['gpu',REPO/'experiment/simple'/folder,module,module,str(a.depth),root/(label+'-output')],profile=a.stage=='profile')
            if a.stage=='profile':command=['/usr/local/cuda-12.4/bin/nvprof','--print-gpu-trace','--csv']+command
            if a.stage=='bench':
                invoke(label+'-device-before',['nvidia-smi','--query-gpu=index,uuid,temperature.gpu,clocks.sm,power.draw,memory.used,utilization.gpu','--format=csv'],30)
            result=invoke(label,command,300)
            if a.stage=='bench':
                invoke(label+'-device-after',['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv'],30)
            if result['exit_code']:raise SystemExit(result['exit_code'])
        return
    if a.stage=='accepted':
        for mode in ('cpu','gpu'):
            label='accepted-'+a.model+'-'+mode+a.tag
            result=invoke(label,java(a.artifact,'GpuCurrentFrontierOracle',[mode,REPO/'experiment/simple'/folder,module,module,str(a.depth),root/(label+'-output')]))
            if result['exit_code']:raise SystemExit(result['exit_code'])
        return
    if a.stage=='sanitizer':
        label='%s-%s-%s-%02d%s'%(a.tool,a.model,a.artifact,a.depth,a.tag)
        command=java(a.artifact,'GpuModelWorkloadProbe',['gpu',REPO/'experiment/simple'/folder,module,module,str(a.depth),root/(label+'-output')])
        if a.case:command=java(a.artifact,'GpuRepairFailures' if a.case=='csr' else 'GpuSharedRuntimeChecks',[a.case])
        result=invoke(label,['/usr/local/cuda-12.4/bin/compute-sanitizer','--tool',a.tool,'--error-exitcode','99']+
            (['--leak-check','full'] if a.tool=='memcheck' else [])+command)
        raise SystemExit(result['exit_code'])


if __name__=='__main__':main()
