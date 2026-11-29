#!/usr/bin/env python3
"""Bounded fixed-parameter observation checks. Results do not authorize an optimization."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

REPO = Path(__file__).resolve().parents[2]
JAVA = '/usr/local/jdk/jdk-12/bin/java'
FIXED = {
    'tlc.gpu.generic.batch.states':32768,
    'tlc.gpu.generic.frontier.segment.max.states':32768,
    'tlc.gpu.generic.gpu.segment.accepted.max.states':1048576,
    'tlc.gpu.generic.gpu.segment.output.max.states':32768,
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_driver(root):
    classes=root/'driver';classes.mkdir(exist_ok=False)
    sources=[REPO/'tools'/name for name in ['GpuCurrentFrontierOracle.java','GpuModelWorkloadProbe.java']]
    sources.extend(Path(__file__).with_name(name) for name in
                   ['FocusedProfileDriver.java', 'FocusedTraceOracle.java'])
    argv=['/usr/local/jdk/jdk-12/bin/javac','--release','11','-cp',str(root/'frozen/current.jar'),'-d',str(classes)]+list(map(str,sources))
    result=subprocess.run(argv,capture_output=True,text=True,timeout=120)
    (root/'driver-build.json').write_text(json.dumps(dict(argv=argv,exit_code=result.returncode,output=result.stdout+result.stderr),indent=2))
    if result.returncode:raise RuntimeError(result.stderr)


def run(root,name,product='profile',enabled=False,model='GGpuRecursiveBoundRecords',layers=3,cpu=False,sanitizer=None,phase=0,config=None,model_dir=None):
    out=root/'runs'/name;out.mkdir(parents=True,exist_ok=False)
    (out/'tmp').mkdir();(out/'trace').mkdir()
    device=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader'],text=True)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'],text=True)
    (out/'device-before.json').write_text(json.dumps(dict(devices=device,applications=apps),indent=2))
    if not cpu and 'GPU-6f261a03-be26-9ada-9586-97a95176ce4d' in apps:
        raise RuntimeError('GPU1 in use; do not interfere with the existing task')
    env={k:v for k,v in os.environ.items() if not k.startswith('TLC_') and k not in
         ['JAVA_TOOL_OPTIONS','JDK_JAVA_OPTIONS','_JAVA_OPTIONS','CLASSPATH','LD_PRELOAD','CUDA_INJECTION64_PATH']}
    env.update(LC_ALL='C',CUDA_VISIBLE_DEVICES='1',
               LD_LIBRARY_PATH='/usr/local/cuda-12.4/lib64:'+str(root/product/'native'),
               TLC_FOCUSED_PROFILE='1' if enabled else '0',TLC_FOCUSED_PROFILE_PHASE=str(phase),
               TLC_GPU_NORMALIZED64_EVENTS='1',TLC_FOCUSED_TRACE_DIR=str(out/'trace'))
    props={**FIXED,'tlc2.TLCGlobals.useGPU':'true','tlc.gpu.generic.execution.profile':'checked-auto',
           'tlc.gpu.checked.semantic.backend':'unified','tlc.gpu.generic.frontier':'gpu-segmented',
           'tlc.gpu.generic.execution.report':'true','tlc.gpu.checked.performance.report':'true',
           'tlc.gpu.generic.stack.bytes':98304,'java.library.path':root/product/'native',
           'java.io.tmpdir':out/'tmp'}
    argv=[JAVA,'-Xms2g','-Xmx8g','-XX:+UseParallelGC']+['-D'+k+'='+str(v) for k,v in props.items()]+[
        '-cp',str(root/'driver')+':'+str(root/'frozen/current.jar')+':'+str(REPO/'tlatools/org.lamport.tlatools/lib/gson/gson-2.8.6.jar'),
        'tlc2.tool.gpu.FocusedProfileDriver','cpu' if cpu else 'gpu',str(model_dir or REPO/'gpu_generic_tests'),model,config or model,str(layers),str(out/'values')]
    if sanitizer:
        flags=['--leak-check','full'] if sanitizer=='memcheck' else []
        argv=['/usr/local/cuda-12.4/bin/compute-sanitizer','--tool',sanitizer,'--error-exitcode','99']+flags+argv
    gson=REPO/'tlatools/org.lamport.tlatools/lib/gson/gson-2.8.6.jar'
    command=dict(argv=argv,environment={k:env[k] for k in ['LC_ALL','CUDA_VISIBLE_DEVICES','LD_LIBRARY_PATH','TLC_FOCUSED_PROFILE','TLC_FOCUSED_PROFILE_PHASE','TLC_GPU_NORMALIZED64_EVENTS','TLC_FOCUSED_TRACE_DIR']},
                 fixed=FIXED,jar_sha256=sha(root/'frozen/current.jar'),
                 so_sha256=sha(root/product/'native/libtlc_gpu_checked_semantic.so'),budget_seconds=180,
                 dependency_sha256={str(gson):sha(gson)},
                 input_sha256={str(p):sha(p) for p in Path(model_dir or REPO/'gpu_generic_tests').glob('*') if p.is_file() and p.suffix in ['.tla','.cfg']})
    (out/'command.json').write_text(json.dumps(command,indent=2))
    started=time.monotonic();timedout=False
    with (out/'run.log').open('w') as log:
        proc=subprocess.Popen(argv,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:rc=proc.wait(timeout=180)
        except subprocess.TimeoutExpired:
            timedout=True;os.killpg(proc.pid,signal.SIGTERM)
            try:rc=proc.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);rc=proc.wait()
    text=(out/'run.log').read_text(errors='replace')
    rows=[]
    for line in text.splitlines():
        if line.startswith('FOCUSED_PROFILE '):rows.append(json.loads(line.split(' ',1)[1]))
    result=dict(model=model,config=config or model,model_dir=str(model_dir or REPO/'gpu_generic_tests'),layers=layers,cpu=cpu,exit_code=rc,timed_out=timedout,wall_seconds=time.monotonic()-started,
                observation_requested=enabled,observation_records_present=bool(rows),
                accepted_complete='ACCEPTED_VALUES_COMPLETE' in text,
                value_hashes={p.name:sha(p) for p in (out/'values').glob('*.states')},
                library_maps=[line for line in text.splitlines() if line.startswith('FOCUSED_LIBRARY_MAP')],
                event_ms=[float(x) for x in re.findall(r'NORMALIZED_FUSED_EVENT .*?ms=([0-9.]+)',text)],
                samples=rows,sanitizer_summary=[line for line in text.splitlines() if 'SUMMARY:' in line])
    (out/'result.json').write_text(json.dumps(result,indent=2));print(name,rc,result['wall_seconds'],flush=True)
    return result


def summarize(root):
    result={p.parent.name:json.loads(p.read_text()) for p in (root/'runs').glob('*/result.json')}
    for name,row in result.items():
        refs=[v for v in result.values() if v.get('cpu') and v['exit_code']==0 and v['accepted_complete'] and
              v.get('model')==row.get('model') and v.get('config',v.get('model'))==row.get('config',row.get('model')) and v.get('layers')==row.get('layers')]
        reference=refs[0]['value_hashes'] if refs else None
        row['accepted_values_match_cpu']=bool(reference) and row['exit_code']==0 and row['accepted_complete'] and row['value_hashes']==reference
        if row['samples']:
            for descriptor in row['samples']:
                ids=[s['source'] for s in descriptor['samples']]
                if len(ids)!=len(set(ids)) or any(x<0 or x>=descriptor['sources'] for x in ids):
                    raise ValueError(('invalid source sample coverage',name,ids))
    (root/'results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({n:{k:v for k,v in x.items() if k not in ['samples','library_maps','value_hashes']} for n,x in result.items()},indent=2))


def oracle(root,name,model,config=None,model_dir=None):
    out=root/'runs'/name
    tmp=out/'oracle-tmp';tmp.mkdir(exist_ok=True)
    argv=[JAVA,'-Xmx2g','-Djava.io.tmpdir='+str(tmp),'-cp',str(root/'driver')+':'+str(root/'frozen/current.jar')+':'+str(REPO/'tlatools/org.lamport.tlatools/lib/gson/gson-2.8.6.jar'),
          'tlc2.tool.gpu.FocusedTraceOracle',str(model_dir or REPO/'gpu_generic_tests'),model,config or model,str(out/'trace'),str(out/'digests.tsv')]
    with (out/'oracle.log').open('w') as log:
        result=subprocess.run(argv,cwd=out,stdout=log,stderr=subprocess.STDOUT,timeout=60)
    text=(out/'oracle.log').read_text()
    info=dict(argv=argv,exit_code=result.returncode,marker=[line for line in text.splitlines() if line.startswith('FOCUSED_TRACE_ORACLE_PASS')])
    if (out/'digests.tsv').is_file():info['digest_output_sha256']=sha(out/'digests.tsv')
    (out/'oracle-result.json').write_text(json.dumps(info,indent=2));print(json.dumps(info),flush=True)
    if result.returncode:raise SystemExit(result.returncode)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('action',choices=['driver','run','summarize','oracle']);p.add_argument('--name')
    p.add_argument('--product',default='profile');p.add_argument('--enabled',action='store_true');p.add_argument('--cpu',action='store_true')
    p.add_argument('--model',default='GGpuRecursiveBoundRecords');p.add_argument('--layers',type=int,default=3)
    p.add_argument('--phase',type=int,default=0);p.add_argument('--sanitizer',choices=['memcheck','initcheck','racecheck','synccheck'])
    p.add_argument('--config');p.add_argument('--model-dir',type=Path)
    a=p.parse_args()
    if a.action=='driver':compile_driver(a.root)
    elif a.action=='summarize':summarize(a.root)
    elif a.action=='oracle':oracle(a.root,a.name,a.model,a.config,a.model_dir)
    else:
        if not a.name:raise ValueError('name required')
        result=run(a.root,a.name,a.product,a.enabled,a.model,a.layers,a.cpu,a.sanitizer,a.phase,a.config,a.model_dir)
        raise SystemExit(result['exit_code'])
