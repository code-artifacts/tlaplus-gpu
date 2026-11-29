#!/usr/bin/env python3
"""Isolated normalized64 visited-layout experiment; never launches unbounded TLC."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile
import statistics
import re
import time
import threading
import csv

from run_four_model_current import REPO, JDK, PROPS, digest, save, run

SRC = REPO / 'tlatools/org.lamport.tlatools'
BASE = Path('/data/tmp/tlc-normalized64-20261112/final-sm60')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('stage', choices=('freeze', 'build', 'layout', 'init-failure', 'crossmodels', 'perf', 'capacity', 'capacity-release', 'capacity-control', 'summary'))
    a = ap.parse_args()
    out = a.out.resolve()
    if not str(out).startswith('/data/tmp/'):
        raise ValueError('isolated /data/tmp required')
    env = {k: v for k, v in os.environ.items() if not k.startswith('TLC_GPU_')
           and k not in ('JAVA_TOOL_OPTIONS', 'JDK_JAVA_OPTIONS', '_JAVA_OPTIONS', 'CLASSPATH',
                         'CUDA_LAUNCH_BLOCKING','CUDA_INJECTION64_PATH','CUDA_PROFILE','LD_PRELOAD',
                         'TLC_SHARED_TRACE_DIR','TLC_VISITED_ALLOCATION_LOG')}
    env.update(LC_ALL='C', CUDA_VISIBLE_DEVICES='1', TMPDIR=str(out))
    if a.stage == 'freeze':
        out.mkdir()
        shutil.copytree(SRC/'src', out/'before-source')
        protected = [SRC/'dist/tla2tools.jar', REPO/'libtlc_gpu.so', REPO/'libtlc_gpu_checked_semantic.so',
                     BASE/'current.jar', BASE/'native/libtlc_gpu_checked_semantic.so']
        inputs = list((SRC/'lib').rglob('*.jar')) + list((REPO/'experiment/simple').rglob('*.tla'))
        inputs += list((REPO/'experiment/simple').rglob('*.cfg'))
        save(out/'baseline.json', dict(head=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
             status=subprocess.check_output(['git','status','--short','--branch'], text=True),
             protected={str(p):digest(p) for p in protected}, inputs={str(p):digest(p) for p in inputs},
             baseline=str(BASE), protocol='No full exploration. Six AB/BA balanced pairs per admitted workload. '
             'No sample exclusion. Regression: paired median >3% AND all six pairs regress; '
             'otherwise require upper one-sided 95% paired bootstrap bound <=3% for no-regression. '
             'Insufficient precision is NOT_VALIDATED. Timeout600s, failure stops escalation.'))
        (out/'before.diff').write_bytes(subprocess.check_output(['git','diff','--binary']))
        for name, cmd in [('device',['nvidia-smi','-q']),('java',[JDK/'java','-version']),
                          ('cuda',['/usr/local/cuda-12.4/bin/nvcc','--version']),
                          ('sanitizer',['/usr/local/cuda-12.4/bin/compute-sanitizer','--version'])]:
            run(out,name,cmd,env,30)
        return
    build=out/'candidate'
    if a.stage not in ('freeze','build'):
        experiment(out,build,env,a.stage)
        return
    build.mkdir()
    shutil.copytree(SRC/'src',build/'source')
    (build/'classes').mkdir(); (build/'native').mkdir()
    sources=sorted((build/'source').rglob('*.java'))
    (build/'sources.args').write_text('\n'.join(map(str,sources))+'\n')
    deps=sorted((SRC/'lib').rglob('*.jar'))
    r=run(build,'javac-production',[JDK/'javac','--release','11','-encoding','UTF-8','-g',
          '-cp',':'.join(map(str,deps)),'-d',build/'classes','@'+str(build/'sources.args')],env,240)
    if r['exit_code']: raise SystemExit(r['exit_code'])
    with zipfile.ZipFile(BASE/'current.jar') as old, zipfile.ZipFile(build/'current.jar','w',zipfile.ZIP_DEFLATED) as jar:
        for e in old.infolist():
            if not e.filename.endswith('.class') and not e.filename.startswith('META-INF/'):
                jar.writestr(e.filename,old.read(e.filename))
        for p in sorted((build/'classes').rglob('*.class')): jar.write(p,str(p.relative_to(build/'classes')))
    r=run(build,'nvcc',['/usr/local/cuda-12.4/bin/nvcc','-O3','-lineinfo','-std=c++17','-Xptxas=-v',
          '-gencode=arch=compute_60,code=sm_60','-shared','-Xcompiler','-fPIC',
          '-I/usr/local/jdk/jdk-12/include','-I/usr/local/jdk/jdk-12/include/linux',
          build/'source/tlc2/tool/gpu/GPUCheckedTla.cu','-o',build/'native/libtlc_gpu_checked_semantic.so'],env,1200)
    save(build/'build-manifest.json',dict(source_hashes={str(p.relative_to(build)):digest(p) for p in (build/'source').rglob('*') if p.is_file()},
         artifact_hashes={str(p):digest(p) for p in (build/'current.jar',build/'native/libtlc_gpu_checked_semantic.so') if p.exists()},
         native_result=r, dependencies={str(p):digest(p) for p in deps}))
    raise SystemExit(r['exit_code'])


def experiment(out,build,env,stage):
    deps=[SRC/'lib'/p for p in ('junit-4.12.jar','hamcrest-core-1.3.jar','gson/gson-2.8.6.jar')]
    rows=[]
    settings=dict(PROPS,**{'tlc.gpu.checked.performance.report':'false','tlc.gpu.checked.test.device':'true'})
    small={'tlc.gpu.generic.batch.states':'1024','tlc.gpu.generic.frontier.segment.max.states':'1024',
           'tlc.gpu.generic.gpu.segment.accepted.max.states':'4096','tlc.gpu.generic.gpu.segment.output.max.states':'1024',
           'tlc.gpu.generic.gpu.segment.output.heap.words':'1048576','tlc.gpu.generic.gpu.segment.share.capacity':'4096',
           'tlc.gpu.generic.max.states':'1024','tlc.gpu.generic.hash.capacity':'8192','tlc.gpu.generic.heap.extra.words':'1048576',
           'tlc.gpu.checked.edge.max.states':'8192'}

    def case(name,cls,args=(),artifact=build,mode='fp64-digest',overrides=None,extra=None,expected=0,required=None,tool=None,sample=False):
        previous=out/name/'result.json'
        if previous.exists():
            r=json.loads(previous.read_text()); log=(previous.parent/'run.log').read_text()
            r.update(acceptance='PASS' if r['exit_code']==expected and (not required or required in log) else 'FAIL',
                     artifact=str(artifact),mode=mode,expected_exit=expected,reused_unchanged_run=True)
            rows.append(r);save(out/(stage+'-results.json'),rows)
            if r['acceptance']!='PASS':raise SystemExit('STOP: existing failed run '+name)
            return r
        # Never run a second compute process on the selected device.
        processes=subprocess.check_output(['nvidia-smi','-i','1','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
        if processes: raise SystemExit('GPU1 busy: '+processes)
        props=dict(settings,**{'java.library.path':str(artifact/'native'),'java.io.tmpdir':str(out),
                              'tlc.gpu.checked.identity':mode}); props.update(overrides or {})
        cp=':'.join(map(str,[build/'extra-classes',build/'test-classes',artifact/'current.jar']+deps))
        childenv=dict(env,LD_LIBRARY_PATH='/usr/local/cuda-12.4/lib64:'+str(artifact/'native'),**(extra or {}))
        cmd=[JDK/'java','-Xms128m','-Xmx4g','-XX:+UseParallelGC']+['-D%s=%s'%p for p in props.items()]+['-cp',cp,'tlc2.tool.gpu.'+cls]+list(args)
        if tool: cmd=['/usr/local/cuda-12.4/bin/compute-sanitizer','--tool',tool,'--error-exitcode','99']+(['--leak-check','full'] if tool=='memcheck' else [])+cmd
        samples=[];finished=threading.Event()
        def observe():
            while not finished.is_set():
                smi=subprocess.run(['nvidia-smi','-i','1','--query-gpu=uuid,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw,clocks.sm',
                                    '--format=csv,noheader,nounits'],capture_output=True,text=True)
                proc=subprocess.run(['nvidia-smi','-i','1','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True)
                samples.append(dict(time=time.monotonic(),device=smi.stdout.strip(),processes=proc.stdout.strip(),exit_code=smi.returncode))
                finished.wait(.2)
        t=threading.Thread(target=observe) if sample else None
        if t:t.start()
        try:r=run(out,name,cmd,childenv,600)
        finally:
            finished.set()
            if t:t.join()
        if sample:
            smi=subprocess.run(['nvidia-smi','-i','1','--query-gpu=uuid,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw,clocks.sm',
                                '--format=csv,noheader,nounits'],capture_output=True,text=True)
            proc=subprocess.run(['nvidia-smi','-i','1','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True)
            samples.append(dict(time=time.monotonic(),phase='post-exit',device=smi.stdout.strip(),
                                processes=proc.stdout.strip(),exit_code=smi.returncode))
        command_file=out/name/'command.json'
        command=json.loads(command_file.read_text())
        command['environment'].update(extra or {})
        save(command_file,command)
        log=(out/name/'run.log').read_text()
        r.update(acceptance='PASS' if r['exit_code']==expected and (not required or required in log) else 'FAIL',
                 artifact=str(artifact),mode=mode,expected_exit=expected)
        rows.append(r);save(out/(stage+'-results.json'),rows)
        if samples:save(out/name/'gpu-samples.json',samples)
        if r['acceptance']!='PASS':raise SystemExit('STOP: '+name+' failed, no escalation')
        return r

    def require(stage_name):
        path=out/(stage_name+'-results.json')
        if not path.exists():path=build/(stage_name+'-results.json')
        rs=json.loads(path.read_text())
        if not rs or any(r['acceptance']!='PASS' for r in rs):raise SystemExit('prerequisite '+stage_name+' failed')

    if stage=='layout':
        (build/'extra-classes').mkdir(exist_ok=True)
        cp=':'.join(map(str,[build/'test-classes',build/'current.jar']+deps))
        compile_result=out/'javac-extra-r2/result.json'
        r=json.loads(compile_result.read_text()) if compile_result.exists() else run(out,'javac-extra-r2',[JDK/'javac','--release','11','-encoding','UTF-8','-implicit:none','-sourcepath','',
              '-cp',cp,'-d',build/'extra-classes',REPO/'tools/GpuVisitedLayoutChecks.java',REPO/'tools/GpuRepairCoffeeSlice.java',
              REPO/'tools/GpuVisitedResourceProbe.java'],env,120)
        if r['exit_code']:raise SystemExit(r['exit_code'])
        for test in ('cycles','full'):
            case('layout-'+test,'GpuVisitedLayoutChecks',[test],required='VISITED_LAYOUT_PASS')
        for point in (0,1,2,3,4,5,6):
            case('layout-partial-'+str(point),'GpuVisitedLayoutChecks',['partial'],required='VISITED_LAYOUT_PASS',
                 extra={'TLC_GPU_CHECKED_TEST_HOOKS':'1','TLC_GPU_CHECKED_TEST_VISITED_ALLOC_FAIL_AFTER':str(point)})
        case('mixed-new-jar-old-so-r2','GpuVisitedLayoutChecks',['abi'],overrides={'java.library.path':str(BASE/'native')},
             expected=1,required='UnsatisfiedLinkError')
        case('mixed-old-jar-new-so','GpuLegacy64Checks',['oracle',str(out/'mixed-old-records')],artifact=BASE,mode='legacy64',
             overrides=dict(small,**{'java.library.path':str(build/'native')}),expected=1,required='identity/layout ABI v1')
        for tool in ('memcheck','initcheck','racecheck','synccheck'):
            summary='RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)' if tool=='racecheck' else 'ERROR SUMMARY: 0 errors'
            case('layout-'+tool,'GpuVisitedLayoutChecks',['cycles'],required=summary,tool=tool)
        case('layout-partial-memcheck','GpuVisitedLayoutChecks',['partial'],required='ERROR SUMMARY: 0 errors',tool='memcheck',
             extra={'TLC_GPU_CHECKED_TEST_HOOKS':'1','TLC_GPU_CHECKED_TEST_VISITED_ALLOC_FAIL_AFTER':'5'})
        return
    if stage=='crossmodels':
        for s in ('gates','layout','exact','regress','sanitizer'):require(s)
        for label,model,module,cfg,depth in [('Dijkstra','Dijkstra','MC','MC',12),('KVStore','KVStore','MCKVsnap','MCKVsnap',8)]:
            args=['gpu',str(REPO/'experiment/simple'/model),module,cfg,str(depth)]
            for tag,artifact in [('baseline',BASE),('candidate',build)]:
                case('directed-'+label+'-'+tag,'GpuCurrentFrontierOracle',args+[str(out/(label+'-'+tag))],artifact=artifact,required='ACCEPTED_VALUES_COMPLETE')
            equal=all((out/(label+'-baseline')/('accepted-%02d.states'%d)).read_bytes()==
                      (out/(label+'-candidate')/('accepted-%02d.states'%d)).read_bytes() for d in range(depth+1))
            if not equal:raise SystemExit(label+' accepted values differ')
        for tag,artifact in [('baseline',BASE),('candidate',build)]:
            case('directed-coffee-init-quota-'+tag,'GpuModelWorkloadProbe',['gpu',str(REPO/'experiment/simple/CoffeeCan'),
                 'CoffeeCan','CoffeeCan3000Beans','1',str(out/('coffee-quota-'+tag))],artifact=artifact,
                 expected=1,required='INIT_DIAGNOSTIC_BUDGET_4096')
            case('directed-coffee-slice-'+tag,'GpuRepairCoffeeSlice',[str(out/('coffee-'+tag))],artifact=artifact,required='COFFEE_SLICE_PASS')
            case('directed-kv-initcheck-'+tag,'GpuModelWorkloadProbe',['gpu',str(REPO/'experiment/simple/KVStore'),'MCKVsnap','MCKVsnap','2',str(out/('kv-initcheck-'+tag))],
                 artifact=artifact,tool='initcheck',required='ERROR SUMMARY: 0 errors')
        return
    if stage=='init-failure':
        cp=':'.join(map(str,[build/'extra-classes',build/'test-classes',build/'current.jar']+deps))
        compiled=out/'javac-init-failure/result.json'
        r=json.loads(compiled.read_text()) if compiled.exists() else run(out,'javac-init-failure',[JDK/'javac','--release','11','-implicit:none','-sourcepath','',
              '-cp',cp,'-d',build/'extra-classes',REPO/'tools/GpuVisitedInitFailure.java'],env,120)
        if r['exit_code']:raise SystemExit(r['exit_code'])
        for tool in (None,'memcheck'):
            case('initialization-failstop-'+str(tool),'GpuVisitedInitFailure',mode='normalized64',overrides=small,
                 extra={'TLC_GPU_CHECKED_TEST_HOOKS':'1','TLC_GPU_CHECKED_TEST_VISITED_ALLOC_FAIL_AFTER':'1'},
                 required='VISITED_INIT_FAILSTOP_PASS' if tool is None else 'ERROR SUMMARY: 0 errors',tool=tool)
        return
    if stage=='perf':
        for s in ('gates','layout','exact','regress','sanitizer','crossmodels'):require(s)
        workloads=[('mcno-default','MultiPaxos-SMR','MultiPaxos_MC','MultiPaxos_MCno',12,'fp64-digest'),
                   ('mcno-normalized','MultiPaxos-SMR','MultiPaxos_MC','MultiPaxos_MCno',12,'normalized64'),
                   ('dijkstra','Dijkstra','MC','MC',12,'fp64-digest'),('kv','KVStore','MCKVsnap','MCKVsnap',8,'fp64-digest'),
                   ('coffee-slice',None,None,None,4,'fp64-digest')]
        save(out/'perf-protocol.json',dict(order=['AB','BA']*3,pairs=6,workloads=workloads,timeout=600,
             sampling=False,diagnostics=False,regression_protocol=json.loads((out/'baseline.json').read_text())['protocol'],
             coffee_scope='32 original Init states, four steps, exact accepted regression; original full Init NOT_VALIDATED'))
        for label,model,module,cfg,depth,mode in workloads:
            for pair in range(6):
                for tag,artifact in ([('A',BASE),('B',build)] if pair%2==0 else [('B',build),('A',BASE)]):
                    name='perf-%s-%d-%s'%(label,pair,tag)
                    if model:
                        cls='GpuModelWorkloadProbe';args=['gpu',str(REPO/'experiment/simple'/model),module,cfg,str(depth),str(out/(name+'-output'))]; required='WORKLOAD_BOUNDED_COMPLETE'
                    else:
                        cls='GpuRepairCoffeeSlice';args=[str(out/(name+'-output'))]; required='COFFEE_SLICE_PASS'
                    case(name,cls,args,artifact=artifact,mode=mode,required=required)
        return
    if stage in ('capacity','capacity-release','capacity-control'):
        for s in ('gates','layout','exact','regress','sanitizer'):require(s)
        if stage=='capacity-control':
            case('capacity-oldlayout-268435456-preflight','GpuModelWorkloadProbe',['gpu',str(REPO/'experiment/simple/MultiPaxos-SMR'),
                 'MultiPaxos_MC','MultiPaxos_MCno','1',str(out/'capacity-control-output')],artifact=BASE,mode='normalized64',
                 overrides={'tlc.gpu.generic.hash.capacity':'268435456','tlc.gpu.generic.heap.extra.words':'67108864'},
                 expected=1,required='initialization requires at least',sample=True,
                 extra={'LD_PRELOAD':str(out/'allocation-observer.so'),'TLC_VISITED_ALLOCATION_LOG':str(out/'allocation-preflight-control.jsonl')})
            return
        if stage=='capacity-release':
            case('capacity-baseline-134217728-depth8-release','GpuModelWorkloadProbe',['gpu',str(REPO/'experiment/simple/MultiPaxos-SMR'),
                 'MultiPaxos_MC','MultiPaxos_MCno','8',str(out/'capacity-baseline-release-output')],artifact=BASE,mode='normalized64',
                 overrides={'tlc.gpu.generic.hash.capacity':'134217728','tlc.gpu.generic.heap.extra.words':'67108864'},
                 required='WORKLOAD_NATIVE_CLEANUP_COMPLETE',sample=True,
                 extra={'LD_PRELOAD':str(out/'allocation-observer.so'),'TLC_VISITED_ALLOCATION_LOG':str(out/'allocation-baseline-release.jsonl')})
            for capacity in (134217728,268435456):
                name='capacity-%d-depth8-release'%(capacity)
                case(name,'GpuVisitedResourceProbe',['8'],mode='normalized64',
                     overrides={'tlc.gpu.generic.hash.capacity':str(capacity),'tlc.gpu.generic.heap.extra.words':'67108864',
                                'tlc.gpu.checked.visited.layout.report':'true'},required='WORKLOAD_NATIVE_CLEANUP_COMPLETE',sample=True,
                     extra={'LD_PRELOAD':str(out/'allocation-observer.so'),'TLC_VISITED_ALLOCATION_LOG':str(out/(name+'-allocation.jsonl'))})
            return
        case('allocation-observer-smoke','GpuVisitedLayoutChecks',['cycles'],required='VISITED_LAYOUT_PASS',
             extra={'LD_PRELOAD':str(out/'allocation-observer.so'),'TLC_VISITED_ALLOCATION_LOG':str(out/'allocation-smoke.jsonl')})
        allocations=[json.loads(line) for line in (out/'allocation-smoke.jsonl').read_text().splitlines()][1:]
        if not allocations or any(r['unmatched'] for r in allocations) or allocations[-1]['device_live']!=0:
            raise SystemExit('allocation observer incomplete/unbalanced')
        case('capacity-baseline-134217728-depth1','GpuModelWorkloadProbe',['gpu',str(REPO/'experiment/simple/MultiPaxos-SMR'),
             'MultiPaxos_MC','MultiPaxos_MCno','1',str(out/'capacity-baseline-output')],artifact=BASE,mode='normalized64',
             overrides={'tlc.gpu.generic.hash.capacity':'134217728','tlc.gpu.generic.heap.extra.words':'67108864'},
             required='WORKLOAD_NATIVE_CLEANUP_COMPLETE',sample=True,
             extra={'LD_PRELOAD':str(out/'allocation-observer.so'),'TLC_VISITED_ALLOCATION_LOG':str(out/'allocation-baseline.jsonl')})
        for capacity in (134217728,268435456):
            for depth in (1,8):
                name='capacity-%d-depth%d'%(capacity,depth)
                case(name,'GpuVisitedResourceProbe',[str(depth)],mode='normalized64',
                     overrides={'tlc.gpu.generic.hash.capacity':str(capacity),'tlc.gpu.generic.heap.extra.words':'67108864',
                                'tlc.gpu.checked.visited.layout.report':'true'},required='WORKLOAD_NATIVE_CLEANUP_COMPLETE',sample=True,
                     extra={'LD_PRELOAD':str(out/'allocation-observer.so'),'TLC_VISITED_ALLOCATION_LOG':str(out/(name+'-allocation.jsonl'))})
        return
    if stage=='summary':
        import random
        rng=random.Random(20261113);statistics_rows=[]
        path=out/'perf-results.json'
        if path.exists():
            samples=json.loads(path.read_text())
            for r in samples:
                if 'coffee-slice' in r['name'] and not r['layers']:
                    log=(out/r['name']/'run.log').read_text();previous=32;distinct=32
                    for depth,generated,accepted,wall in re.findall(r'COFFEE_SLICE_LAYER depth=(\d+) generated=(\d+) accepted=(\d+) wall_ms=([\d.]+)',log):
                        distinct+=int(accepted)
                        r['layers'].append(dict(depth=int(depth),sources=previous,generated=int(generated),accepted=int(accepted),distinct=distinct,wall_ms=float(wall)))
                        previous=int(accepted)
                    r['layer_source']='Existing exact 32-Init slice logs; sources=prior exact accepted count, distinct=32+sum accepted'
            save(path,samples)
        if path.exists():
            samples=json.loads(path.read_text());labels=sorted(set(r['name'].rsplit('-',2)[0] for r in samples))
            for label in labels:
                rs=[r for r in samples if r['name'].rsplit('-',2)[0]==label]
                aa=[r for r in rs if r['name'].endswith('-A')];bb=[r for r in rs if r['name'].endswith('-B')]
                ratios=[b['wall_seconds']/a['wall_seconds']-1 for a,b in zip(aa,bb)]
                med=statistics.median(ratios)
                bootstrap=sorted(statistics.median(rng.choices(ratios,k=len(ratios))) for _ in range(10000))
                upper=bootstrap[9499]
                result='FAIL' if med>.03 and all(x>0 for x in ratios) else 'PASS' if len(ratios)>=6 and upper<=.03 else 'NOT_VALIDATED'
                signature=lambda r:[(l['depth'],l['sources'],l['generated'],l['accepted'],l['distinct']) for l in r['layers']]
                signatures_ok=all(signature(r)==signature(rs[0]) for r in rs)
                if not signatures_ok:result='FAIL'
                statistics_rows.append(dict(workload=label,paired_relative=ratios,paired_median=med,upper95=upper,regression_gate=result,
                     workload_signatures_match=signatures_ok,
                     A_layers_median=statistics.median(sum(l['wall_ms'] for l in r['layers'])/1000 for r in aa),
                     B_layers_median=statistics.median(sum(l['wall_ms'] for l in r['layers'])/1000 for r in bb),
                     A_median=statistics.median(r['wall_seconds'] for r in aa),B_median=statistics.median(r['wall_seconds'] for r in bb),
                     A_range=[min(r['wall_seconds'] for r in aa),max(r['wall_seconds'] for r in aa)],
                     B_range=[min(r['wall_seconds'] for r in bb),max(r['wall_seconds'] for r in bb)],all_samples=rs))
        save(out/'performance-summary.json',statistics_rows)
        if path.exists():
            flat=[];layers=[]
            for r in json.loads(path.read_text()):
                flat.append(dict(name=r['name'],artifact=r['artifact'],mode=r['mode'],exit_code=r['exit_code'],
                     process_seconds=r['wall_seconds'],layers_seconds=sum(l['wall_ms'] for l in r['layers'])/1000))
                for l in r['layers']:layers.append(dict(name=r['name'],mode=r['mode'],**l))
            for filename,data in [('performance-samples.csv',flat),('performance-layers.csv',layers)]:
                if data:
                    with (out/filename).open('w',newline='') as f:
                        writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
        capacity=[]
        for directory in sorted(out.glob('capacity-*-depth*')):
            if not directory.is_dir():continue
            log=(directory/'run.log').read_text(); phases=[]
            for phase,raw in re.findall(r'VISITED_RESOURCE phase=(\S+) layout=(\[[^\n]+\])',log):
                q=json.loads(raw);free=q[17]/2**20
                phases.append(dict(phase=phase,layout=q,cuda_free_mib=free,visited_actual_mib=q[14]/2**20,
                     after_planning_reserve_mib=free-2440.388,after_reserve_and_growth_mib=free-2440.388-512))
            ledger=out/(directory.name+'-allocation.jsonl') if 'baseline' not in directory.name else out/('allocation-baseline-release.jsonl' if 'release' in directory.name else 'allocation-baseline.jsonl')
            allocations=[json.loads(line) for line in ledger.read_text().splitlines()][1:]
            device_peak=max(r['device_peak'] for r in allocations);pinned_peak=max(r['pinned_peak'] for r in allocations)
            samples=json.loads((directory/'gpu-samples.json').read_text())
            device=[];process=[]
            for row in samples:
                fields=row['device'].split(', ')
                if len(fields)>2:device.append((int(fields[1]),int(fields[2])))
                for proc in row['processes'].splitlines():
                    if ',' in proc:process.append(int(proc.split(',')[-1].strip()))
            capacity.append(dict(name=directory.name,phases=phases,device_explicit_peak_bytes=device_peak,
                 pinned_explicit_peak_bytes=pinned_peak,final_device_live=allocations[-1]['device_live'],
                 final_pinned_live=allocations[-1]['pinned_live'],unmatched_allocations=sum(r['unmatched'] for r in allocations),
                 sampled_device_peak_mib=max(x[0] for x in device),sampled_device_min_free_mib=min(x[1] for x in device),
                 sampled_process_peak_mib=max(process) if process else None,last_sample=samples[-1],
                 post_exit_sample=next((r for r in samples if r.get('phase')=='post-exit'),None),
                 limits='sampled peaks are lower bounds; phase free and allocation callbacks are different scopes'))
        save(out/'capacity-summary.json',capacity)
        base=json.loads((out/'baseline.json').read_text())
        save(out/'protected-check.json',{p:dict(before=h,after=digest(p),unchanged=h==digest(p)) for p,h in base['protected'].items()})
        save(out/'delivery-hashes.json',{str(p):digest(p) for p in (build/'current.jar',build/'native/libtlc_gpu_checked_semantic.so',
             SRC/'src/tlc2/tool/gpu/GPUCheckedTla.cu',SRC/'src/tlc2/tool/gpu/GPUCheckedKernel.java',SRC/'src/tlc2/tool/gpu/GpuTlaCheckedFrontier.java')})
        with zipfile.ZipFile(build/'current.jar') as jar:
            classes=sorted((build/'classes').rglob('*.class'))
            java_ok=all(jar.read(str(p.relative_to(build/'classes')))==p.read_bytes() for p in classes)
            java_ok &= len(classes)==len([n for n in jar.namelist() if n.endswith('.class')])
        manifest=json.loads((build/'build-manifest.json').read_text())
        source_ok=all(digest(SRC/'src'/str(Path(p).relative_to('source')))==h for p,h in manifest['source_hashes'].items())
        save(out/'build-verification.json',dict(all_jar_classes_rebuilt=java_ok,class_count=len(classes),
             sources_match=source_ok,model_dependencies_unchanged=all(digest(p)==h for p,h in base['inputs'].items())))
        tools_to_freeze=['run_normalized64_nodigest.py','GpuVisitedLayoutChecks.java','GpuVisitedResourceProbe.java',
                         'GpuVisitedInitFailure.java','visited_allocation_observer.cpp','GpuRepairCoffeeSlice.java',
                         'run_normalized64_validation.py','run_four_model_current.py','build_shared_trace.py']
        frozen=out/'delivery-tools';frozen.mkdir(exist_ok=True)
        for name in tools_to_freeze:shutil.copy2(REPO/'tools'/name,frozen/name)
        save(out/'test-tool-hashes.json',{str(p):digest(p) for directory in (frozen,build/'test-classes',build/'extra-classes')
             for p in directory.rglob('*') if p.is_file()})
        stages={}
        for name,expected in [('gates',10),('layout',16),('exact',4),('regress',29),('sanitizer',7),('crossmodels',10),('init-failure',2)]:
            f=out/(name+'-results.json')
            if not f.exists():f=build/(name+'-results.json')
            rs=json.loads(f.read_text()) if f.exists() else []
            stages[name]=dict(result='FAIL' if any(r['acceptance']!='PASS' for r in rs) else
                 'PASS' if len(rs)==expected else 'NOT_VALIDATED',cases=len(rs),results=rs)
        save(out/'status.json',dict(decision='EXPERIMENT_ONLY_NO_ENABLE_COMMAND',full_multipaxos='NO_GO',
             correctness=stages,visited_storage_reduction='PASS',performance=statistics_rows,
             reason='normalized MCno and Coffee slice non-regression confidence gates NOT_VALIDATED; '
                    'full Coffee Init budget unvalidated. P100 2^28 depth8 free967.125MiB leaves '
                    '-1985.263MiB after fixed2440.388MiB reserve and512MiB growth allowance.',
             scope='Finite MCno1..12 exact, directed models and allocation probes only; 64-bit collision risk unchanged.'))
        save(out/'command-index.json',[dict(path=str(p),command=json.loads(p.read_text()),
             result=json.loads((p.parent/'result.json').read_text()) if (p.parent/'result.json').exists() else None)
             for p in out.rglob('command.json')])
        save(out/'evidence-hashes.json',{str(p.relative_to(out)):digest(p) for p in out.rglob('*')
             if p.is_file() and (p.name in ('command.json','command.sh','result.json','run.log')
                 or p.suffix in ('.records','.states','.sorted','.bin','.le64'))})


if __name__ == '__main__': main()
