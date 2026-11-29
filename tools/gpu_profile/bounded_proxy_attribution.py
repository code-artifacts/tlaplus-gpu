#!/usr/bin/env python3
"""Bounded O3 complex-value proxy diagnosis; never a historical visited replay."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from qualify_focused_profile import REPO, SRC, FIXED, GPU, sha, run_bounded
from inspect_qualified_inputs import TRACE

OLD = Path('/data/tmp/tlc-profile-qualification-20261117.2l76hhi1')
PC = Path('/data/tmp/nano-medium-hotspots-20261116/libnano_pc_v2.so')


def save(path, value):
    with path.open('x') as target:
        json.dump(value,target,indent=2);target.write('\n')


def snapshot():
    root=Path(tempfile.mkdtemp(prefix='tlc-bounded-attribution-20261117.',dir='/data/tmp'))
    before=root/'before';before.mkdir()
    for name,argv in [('head',['git','rev-parse','HEAD']),('branch',['git','rev-parse','--abbrev-ref','HEAD']),
        ('diff',['git','diff','--binary']),('index',['git','diff','--cached','--binary']),
        ('status',['git','status','--porcelain','-uall'])]:
        (before/(name+'.txt')).write_bytes(subprocess.check_output(argv,cwd=REPO))
    paths=subprocess.check_output(['git','ls-files','-c','-o','--exclude-standard','-z'],cwd=REPO).split(b'\0')
    protected={str(REPO/os.fsdecode(p)):sha(REPO/os.fsdecode(p)) for p in paths if p and (REPO/os.fsdecode(p)).is_file()}
    source={str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*') if p.is_file()}
    if source!=json.loads((OLD/'before/manifest.json').read_text())['source']:
        raise ValueError('current source changed; re-audit before using old O3 baseline')
    save(before/'manifest.json',dict(protected=protected,source=source))
    (root/'native').mkdir();(root/'input').mkdir()
    for name in ['current.jar','native/libtlc_gpu_checked_semantic.so']:
        shutil.copy2(OLD/'frozen'/name,root/name)
    shutil.copy2(PC,root/'libpc.so')
    save(root/'plan.json',dict(scope='Bounded proxy only, no deep MCno visited replay',fixed=FIXED,
        baseline=str(OLD/'frozen'),artifacts={str(root/n):sha(root/n) for n in
            ['current.jar','native/libtlc_gpu_checked_semantic.so','libpc.so']},
        budgets=dict(compile_seconds=120,run_seconds=180,max_gpu_runs=8,sources_max=15,steps=1),
        order=['plain-warmup','pc-smoke','plain-A','pc-A','pc-B','plain-B','plain-C','pc-C'],
        sampling=dict(period_log2=12, warning='CUPTI legacy PC sampling serializes kernels; no wall percentages or deep ranking.'),
        gates='Full source round-trip and accepted value parity required before PC interpretation. Any overhead >5% median/>10% pair or absent stable window => no timing qualification.',
        forbidden=['production edits','heap/hash/launch changes','full BFS','O0 fallback','algorithm changes']))
    print(root,flush=True)


def extract(root):
    manifest=[]
    for path in sorted(TRACE.glob('gpu-trace-*.bin')):
        with path.open('rb') as source:
            raw=source.read(88);h=struct.unpack('<11q',raw)
            magic,version,_,variables,perms,models,count,width,words,status,overflow=h
            if magic!=0x4750555452433031 or version!=1 or status or overflow or width!=8+2*variables+3*perms:
                raise ValueError('trace header')
            source.seek(88+perms*models*8);model_registry=source.read(16*models)
            record_start=8*(11+perms*models+2*models);heap_start=record_start+count*width*8
            if heap_start+words*8!=path.stat().st_size:raise ValueError('trace length')
            for index in sorted({0,count//2,count-1}):
                source.seek(record_start+index*width*8);record=struct.unpack('<'+'q'*width,source.read(width*8))
                if record[2]!=4 or record[4] not in [0,1] or record[5]<=0:raise ValueError('candidate not complete')
                cache={};mapping={};active=set();out=[]
                def word(offset):
                    if offset<0 or offset>=words:raise ValueError('word out of bounds')
                    if offset not in cache:
                        if len(cache)>262144:raise ValueError('read budget')
                        source.seek(heap_start+offset*8);cache[offset]=struct.unpack('<q',source.read(8))[0]
                    return cache[offset]
                def copy(offset,depth=0):
                    if offset in active or depth>128:raise ValueError('cycle/depth')
                    if offset in mapping:return mapping[offset]
                    header=word(offset);unsigned=header&((1<<64)-1)
                    tag=unsigned>>56;n=(unsigned>>32)&0xffffff;aux=unsigned&0xffffffff
                    if n>1048576:raise ValueError('arity')
                    if tag in [0,1,2]:size,refs=1,[]
                    elif tag==3:size,refs=3,[]
                    elif tag==9:size,refs=2,[]
                    elif tag==8:size,refs=3,[]
                    elif tag in [4,5]:size,refs=1+n,range(1,1+n)
                    elif tag==7:size,refs=1+2*n,range(1+n,1+2*n)
                    elif tag==6 and aux==1:size,refs=3+n,range(3,3+n)
                    elif tag==6 and aux==0:size,refs=1+2*n,range(1,1+2*n)
                    else:raise ValueError('unsupported compact object')
                    start=len(out);mapping[offset]=start;active.add(offset)
                    out.extend(word(offset+i) for i in range(size))
                    for i in refs:out[start+i]=copy(word(offset+i),depth+1)
                    active.remove(offset)
                    return start
                roots=[copy(offset) for offset in record[8:8+2*variables]]
                dest=root/'input'/f'{path.stem}-row-{index:07d}.bin'
                header=[0x4250524f58593031,1,variables,len(out),models,index,record[4],record[5]]
                with dest.open('xb') as target:
                    target.write(struct.pack('<8q',*header));target.write(model_registry)
                    target.write(struct.pack('<'+'q'*len(roots),*roots))
                    target.write(struct.pack('<'+'q'*len(out),*out))
                manifest.append(dict(path=str(dest),sha256=sha(dest),old_trace=str(path),old_header_sha256=hashlib.sha256(raw).hexdigest(),
                    row=index,compact_words=len(out),original_heap_words=words,actual_heap_read_bytes=len(cache)*8,
                    warning='Offsets remapped; old identity/visited results are metadata, not new MCno oracle.'))
    if len(manifest)!=15:raise ValueError('expected 15 selected candidates')
    save(root/'inputs.json',manifest);print('extracted',len(manifest),'compact candidate pairs',flush=True)


def driver(root):
    dest=root/'driver';dest.mkdir()
    files=[REPO/'tools/gpu_profile/ComplexProxyAttribution.java',REPO/'tools/GpuCurrentFrontierOracle.java',REPO/'tools/GpuModelWorkloadProbe.java']
    result=run_bounded(root/'driver-build',['/usr/local/jdk/jdk-12/bin/javac','--release','11','-cp',root/'current.jar','-d',dest]+files,120)
    if result['exit_code']:raise SystemExit(1)


def run(root,name,pc=False):
    if len(list((root/'runs').glob('*/result.json')))>=8:raise ValueError('run budget exhausted')
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'],text=True)
    if GPU in apps:raise ValueError('GPU1 busy')
    save(root/(name+'-gpu.json'),dict(applications=apps))
    out=root/'runs'/name
    env=dict(CUDA_VISIBLE_DEVICES='1',LD_LIBRARY_PATH='/usr/local/cuda-12.4/lib64:'+str(root/'native'),
        TLC_GPU_NORMALIZED64_EVENTS='1',LC_ALL='C')
    if pc:env.update(CUDA_INJECTION64_PATH=str(root/'libpc.so'),NANO_PC_PERIOD='12',NANO_PC_OUTPUT=str(out/'pc.tsv'))
    props={**FIXED,'tlc2.TLCGlobals.useGPU':'true','tlc.gpu.generic.execution.profile':'checked-auto',
        'tlc.gpu.checked.semantic.backend':'unified','tlc.gpu.generic.frontier':'gpu-segmented',
        'tlc.gpu.generic.execution.report':'true','tlc.gpu.checked.performance.report':'true',
        'tlc.gpu.generic.stack.bytes':98304,'java.library.path':str(root/'native'),'java.io.tmpdir':str(root)}
    argv=['/usr/local/jdk/jdk-12/bin/java','-Xms2g','-Xmx8g','-XX:+UseParallelGC']+['-D'+k+'='+str(v) for k,v in props.items()]+[
        '-cp',str(root/'driver')+':'+str(root/'current.jar')+':'+str(REPO/'tlatools/org.lamport.tlatools/lib/gson/gson-2.8.6.jar'),
        'tlc2.tool.gpu.ComplexProxyAttribution',str(root/'input'),str(out)]
    result=run_bounded(out,argv,180,env=env)
    if result['exit_code']:raise SystemExit(1)


def binary(root):
    result=run_bounded(root/'binary-extract',['/usr/local/cuda-12.4/bin/cuobjdump','--extract-elf','all',
        root/'native/libtlc_gpu_checked_semantic.so'],60,cwd=root)
    if result['exit_code']:raise SystemExit(1)
    for number,path in enumerate(sorted(root.glob('*.cubin'))):
        symbols=subprocess.check_output(['readelf','--wide','--symbols',str(path)],text=True)
        save(root/f'binary-symbols-{number}.json',dict(path=str(path),sha256=sha(path),symbols=symbols))
        rows=[line.split() for line in symbols.splitlines() if
              '_Z25genericResidentStepKernelILb0ELb0EE' in line and 'FUNC' in line]
        if rows:
            ids=','.join(row[0].rstrip(':') for row in rows)
            result=run_bounded(root/f'disassembly-{number}',['/usr/local/cuda-12.4/bin/nvdisasm','-c','-gi','-ndf','-fun',ids,path],60)
            if result['exit_code']:raise SystemExit(1)


def finalize(root):
    before=json.loads((root/'before/manifest.json').read_text())
    own=REPO/'tools/gpu_profile/bounded_proxy_attribution.py'
    changes=[path for path,digest in before['protected'].items()
        if not Path(path).is_file() or sha(path)!=digest]
    state=dict(protected_file_count=len(before['protected']),
        existing_file_changes=[path for path in changes if Path(path)!=own],
        task_tool_updates=[path for path in changes if Path(path)==own],
        source_unchanged=before['source']=={str(path.relative_to(SRC)):sha(path)
            for path in SRC.rglob('*') if path.is_file()})
    for name,argv in [('head',['git','rev-parse','HEAD']),('branch',['git','rev-parse','--abbrev-ref','HEAD']),
        ('diff',['git','diff','--binary']),('index',['git','diff','--cached','--binary'])]:
        state[name+'_unchanged']=subprocess.check_output(argv,cwd=REPO)==(root/'before'/(name+'.txt')).read_bytes()
    plan=json.loads((root/'plan.json').read_text())
    state['frozen_artifacts_unchanged']=all(sha(path)==digest for path,digest in plan['artifacts'].items())
    prior=json.loads((OLD/'before/manifest.json').read_text())
    production=[REPO/'tlatools/org.lamport.tlatools/dist/tla2tools.jar',
        REPO/'libtlc_gpu.so',REPO/'libtlc_gpu_checked_semantic.so']
    state['production_artifacts']={str(path):dict(sha256=sha(path),
        reference='current before/manifest' if str(path) in before['protected'] else str(OLD/'before/manifest.json'),
        unchanged=sha(path)==before['protected'].get(str(path),prior['protected'].get(str(path))))
        for path in production}
    original=Path('/data/tmp/nano-medium-next-20261116/candidate128')
    state['o3_provenance']=dict(build_argv=json.loads((original/'native-command.json').read_text()),
        native_exact_match=sha(original/'native/libtlc_gpu_checked_semantic.so')==sha(root/'native/libtlc_gpu_checked_semantic.so'),
        source_exact_matches={name:sha(original/'source/tlc2/tool/gpu'/name)==sha(SRC/'tlc2/tool/gpu'/name)
            for name in ['GPUCheckedTla.cu','GPUCheckedTlaEvalBody.cuh']})
    state['compact_inputs_unchanged']=all(sha(row['path'])==row['sha256']
        for row in json.loads((root/'inputs.json').read_text()))
    runs={}
    for path in sorted((root/'runs').iterdir()):
        argv=json.loads((path/'command.json').read_text())['argv']
        runs[path.name]=dict(fixed_parameters_preserved=all('-D'+key+'='+str(value) in argv
            for key,value in FIXED.items()),result=json.loads((path/'result.json').read_text()))
    state['runs']=runs
    state['task_deliverable_hashes']={str(path):sha(path) for path in [
        own,REPO/'tools/gpu_profile/ComplexProxyAttribution.java',
        REPO/'tools/gpu_profile/analyze_bounded_attribution.py',
        REPO/'tools/gpu_profile/test_analyze_bounded_attribution.py',
        REPO/'research/Bounded_Complex_Proxy_Attribution_20261117.md',
        REPO/'research/Measured_Hotspot_Optimization_Plan_20261117.md']}
    save(root/'final-protection.json',state)
    passed=(not state['existing_file_changes'] and state['source_unchanged']
        and all(state[name+'_unchanged'] for name in ['head','branch','diff','index'])
        and state['frozen_artifacts_unchanged'] and state['compact_inputs_unchanged']
        and all(row['unchanged'] for row in state['production_artifacts'].values())
        and len(runs)==8 and all(row['fixed_parameters_preserved'] and row['result']['exit_code']==0
            and not row['result']['timed_out'] for row in runs.values()))
    print(json.dumps(dict(protection_pass=passed,existing_file_changes=state['existing_file_changes'],
        head_unchanged=state['head_unchanged'],branch_unchanged=state['branch_unchanged'],gpu_runs=len(runs)),indent=2))
    if not passed:raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['snapshot','extract','driver','run','binary','finalize']);p.add_argument('root',nargs='?',type=Path);p.add_argument('--name');p.add_argument('--pc',action='store_true');a=p.parse_args()
    if a.action=='snapshot':snapshot()
    elif a.action=='extract':extract(a.root)
    elif a.action=='driver':driver(a.root)
    elif a.action=='binary':binary(a.root)
    elif a.action=='finalize':finalize(a.root)
    else:run(a.root,a.name,a.pc)
