#!/usr/bin/env python3
"""Exact comparisons, paired timings and provenance for the e45 repair experiment."""
import argparse
import csv
import io
import json
from pathlib import Path
import re
import statistics
import subprocess

from run_four_model_current import REPO, JAR, digest, save
from summarize_shared_fingerprint import distribution, exact_file
from run_shared_fingerprint import once, OLD, NEW


def benchmarks(root, model, rounds):
    rows={}
    suffix='' if model=='MultiPaxos' else '-'+model
    for name in ('fixed','shared'):
        rows[name]=[json.loads((root/('bench-%s-%s-%02d%s/result.json'%(model,name,r,suffix))).read_text())
                    for r in range(rounds)]
        if any(x['exit_code'] or not x['complete'] for x in rows[name]):
            raise ValueError('benchmark incomplete '+model)
    pairs=[]
    for r in range(rounds):
        left,right=rows['fixed'][r],rows['shared'][r]
        if len(left['layers'])!=len(right['layers']):raise ValueError('layer count')
        for a,b in zip(left['layers'],right['layers']):
            if any(a[k]!=b[k] for k in ('depth','sources','generated','accepted','distinct')):
                raise ValueError('benchmark semantics/counts differ')
        pairs.append(dict(pair=r,fixed_s=left['wall_seconds'],shared_s=right['wall_seconds'],
            saved_s=left['wall_seconds']-right['wall_seconds'],
            reduction=1-right['wall_seconds']/left['wall_seconds']))
    layers=[]
    for i in range(len(rows['fixed'][0]['layers'])):
        layer={k:rows['fixed'][0]['layers'][i][k] for k in ('depth','sources','generated','accepted','distinct')}
        for name in rows:
            values=[row['layers'][i]['wall_ms'] for row in rows[name]]
            layer[name+'_wall_ms']=distribution(values)
            layer[name+'_candidates_s']=distribution([layer['generated']*1000/x for x in values])
        layers.append(layer)
    return dict(pairs=pairs,layers=layers,wall={n:distribution([x['wall_seconds'] for x in v]) for n,v in rows.items()})


def profile(root,name,round_no,coffee=False):
    directory=root/(('coffee-profile-%s-%02d' if coffee else 'profile-MultiPaxos-%s-%02d')%(name,round_no))
    text=(directory/'run.log').read_text();start=text.index('"Start","Duration"')
    reader=csv.DictReader(io.StringIO(text[start:]));units=next(reader)
    scale={'s':1.,'ms':.001,'us':.000001}.get(units['Duration'])
    if scale is None:raise ValueError('unexpected nvprof units')
    activities=[];fused=[]
    for row in reader:
        if not row.get('Name'):continue
        try:duration=float(row['Duration'])*scale
        except (ValueError,TypeError):continue
        activities.append((row['Name'],duration))
        if row['Name'].startswith('genericResidentStepKernel('):
            fused.append(dict(duration_s=duration,grid_x=row['Grid X'],block_x=row['Block X'],registers=row['Registers Per Thread']))
    if len(fused)!=(5 if coffee else 12):raise ValueError('missing fused launches '+name)
    java=[]
    for line in text.splitlines():
        if line.startswith('GPU checked layer timing: '):
            java.append({k:float(v) for k,v in re.findall(r'(\w+)=([\d.Ee+-]+)',line)})
    if len(java)!=(4 if coffee else 12):raise ValueError('missing Java timing')
    return dict(process_s=json.loads((directory/'result.json').read_text())['wall_seconds'],
        fused=fused,fused_sum_s=sum(x['duration_s'] for x in (fused[1:] if coffee else fused)),java=java,
        init_metadata_fused_s=fused[0]['duration_s'] if coffee else None,
        h2d_s=sum(t for n,t in activities if n=='[CUDA memcpy HtoD]'),
        d2h_s=sum(t for n,t in activities if n=='[CUDA memcpy DtoH]'),
        scope='separate nvprof process; durations are device activities, not nested phase sums')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();root=args.out.resolve()
    if not str(root).startswith('/data/tmp/'):raise ValueError('isolated evidence root')
    summary={}
    for model,rounds in [('MultiPaxos',4),('Dijkstra',4),('KVStore',4)]:
        summary[model]=benchmarks(root,model,rounds)
    summary['profile']={n:[profile(root,n,r) for r in range(4)] for n in ('fixed','shared')}
    summary['profile_pairs']=[dict(pair=r,
        fixed_fused_s=summary['profile']['fixed'][r]['fused_sum_s'],
        shared_fused_s=summary['profile']['shared'][r]['fused_sum_s'],
        saved_s=summary['profile']['fixed'][r]['fused_sum_s']-summary['profile']['shared'][r]['fused_sum_s'])
        for r in range(4)]
    exact=[]
    for depth in range(1,13):
        a=root/'exact-output'/('cpu-%02d.records'%depth);b=a.with_name('gpu-%02d.records'%depth)
        exact_file(a,b);exact.append(dict(depth=depth,bytes=a.stat().st_size,sha256=digest(a),status='PASS'))
    summary['exact_records']=exact
    accepted={}
    for model,depths in [('MultiPaxos',12),('Dijkstra',12),('KVStore',8)]:
        accepted[model]=[]
        for depth in range(depths+1):
            a=root/('accepted-%s-cpu-output'%model)/('accepted-%02d.states'%depth)
            b=root/('accepted-%s-gpu-output'%model)/a.name
            exact_file(a,b);accepted[model].append(dict(depth=depth,bytes=a.stat().st_size,sha256=digest(a),status='PASS'))
    summary['accepted_values']=accepted
    coffee={n:[] for n in ('fixed','shared')}
    for r in range(4):
        for n in coffee:
            directory=root/('coffee-%s-%02d'%(n,r));text=(directory/'run.log').read_text()
            if 'COFFEE_SLICE_PASS' not in text:raise ValueError('coffee regression failed')
            layers=[dict(depth=int(d),ms=float(v)) for d,v in re.findall(r'COFFEE_SLICE_LAYER depth=(\d+).*wall_ms=([\d.]+)',text)]
            coffee[n].append(dict(round=r,process_s=json.loads((directory/'result.json').read_text())['wall_seconds'],layers=layers))
    summary['coffee_32_init_4_steps']=coffee
    summary['coffee_profile']={n:[profile(root,n,r,coffee=True) for r in range(4)] for n in coffee}
    gates={}
    methods=['mixedChecksAndSymmetricInitialStatesShareOneVisited','cpuLabelsAndCpuSccConsumeTheCanonicalGraph',
        'mixedHostActionAndLiveChecksIncludeSyntheticStuttering','hostInvariantFailureDoesNotCommitTheFailingLayer',
        'gpuInvariantFailureDoesNotFallBackToHost']
    for artifact in ('fixed','shared'):
        for method in methods:gates['regress-'+artifact+'-'+method]=None
        for case in ('fp64','gpu-action','host-action','accepted','visited','fair-empty','fair-live'):
            gates['regress-'+case+'-'+artifact]=None
        for case in ('before','after','csr','accepted-capacity','heap'):
            gates['failure-'+artifact+'-'+case+('-stats' if artifact=='shared' else '')]='REPAIR_FAILURE_PASS'
    for name in ['exact','trace-numeric-fp64-configured','ownership-proof','runtime-unit','header-regression','host-pair-test',
                 'evidence-unit-tests','diff-check']:
        gates[name]=None
    sanitizers=['memcheck-MultiPaxos-shared-08-final','memcheck-MultiPaxos-shared-02-csr-normal',
        'memcheck-MultiPaxos-shared-02-csr-failure','initcheck-MultiPaxos-shared-02-final',
        'initcheck-KVStore-fixed-02-fixed','initcheck-KVStore-shared-02-shared',
        'racecheck-MultiPaxos-shared-01-final','synccheck-MultiPaxos-shared-01-final']
    for name in sanitizers:gates[name]='0 errors'
    for name,marker in gates.items():
        result=json.loads((root/name/'result.json').read_text())
        if result['exit_code']:raise ValueError('required gate failed '+name)
        if marker and marker not in (root/name/'run.log').read_text():raise ValueError('missing pass marker '+name)
    controls={}
    for artifact in ('frozen','old-shared'):
        controls[artifact]={}
        for case,code in [('fp64',1),('gpu-action',1),('fair-empty',1),('kv-initcheck',99)]:
            result=json.loads((root/('repro-'+case+'-'+artifact)/'result.json').read_text())
            if result['exit_code']!=code:raise ValueError('unexpected reproduction '+str(result))
            controls[artifact][case]=dict(exit_code=code,attribution='BASELINE_EXISTING')
    summary['required_gates']={name:'PASS' for name in gates}
    summary['historical_controls']=controls
    save(root/'summary-repair.json',summary)
    for model in ('MultiPaxos','Dijkstra','KVStore'):
        with (root/('layers-'+model+'.csv')).open('w') as f:
            writer=csv.writer(f);writer.writerow(['depth','sources','generated','accepted','identities','fixed_ms','shared_ms','fixed_fused_s','shared_fused_s'])
            for i,layer in enumerate(summary[model]['layers']):
                fused=[statistics.median(x['fused'][i]['duration_s'] for x in summary['profile'][n])
                       for n in ('fixed','shared')] if model=='MultiPaxos' else ['UNKNOWN','UNKNOWN']
                writer.writerow([layer[k] for k in ('depth','sources','generated','accepted','distinct')]+
                                [layer[n+'_wall_ms']['median'] for n in ('fixed','shared')]+fused)
    protected=[]
    for item in json.loads((root/'start-manifest.json').read_text())['protected']:
        actual=digest(item['path']);expected=item['sha256']
        if actual!=expected:raise ValueError('protected file changed '+item['path'])
        protected.append(dict(path=item['path'],sha256=actual,unchanged=True))
    source=REPO/'tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu'
    text=(root/'shared/GPUCheckedTla.cu').read_text()
    pair=text[text.index('// Share semantic ordering'):text.index('__device__ bool semanticCanonicalFingerprint(')]
    if once(once(text,pair,''),NEW,OLD)!=(root/'fixed/GPUCheckedTla.cu').read_text():
        raise ValueError('A/B differ beyond shared traversal')
    if source.read_text()!=text:raise ValueError('CUDA source differs from tested shared')
    runtime=['GpuCheckedAutoFrontier','GpuTlaCheckedFrontier','GpuCheckedSemanticRuntime','GpuCsrEdgePipeline']
    javabuild=json.loads((root/'java-hashes-ownership-proof.json').read_text())
    oldclasses=json.loads((root/'java-hashes-clean-cp.json').read_text())['classes']
    changed=[path for path,expected in oldclasses.items() if digest(path)!=expected]
    if any(not path.endswith('/GpuRepairOwnership.class') for path in changed):
        raise ValueError('previously tested workload/runtime classes changed')
    for path,expected in javabuild['inputs'].items():
        if digest(path)!=expected:raise ValueError('Java source changed '+path)
    commands=[]
    for p in sorted(root.glob('*/command.json')):
        result=p.with_name('result.json');log=p.with_name('run.log');extra=p.with_name('extra-environment.json')
        if not result.is_file():raise ValueError('unfinished child '+str(p))
        commands.append(dict(name=p.parent.name,command=json.loads(p.read_text()),result=json.loads(result.read_text()),
            additional_environment=json.loads(extra.read_text()) if extra.is_file() else {},
            log=str(log),log_sha256=digest(log)))
    save(root/'command-index.json',commands)
    save(root/'failed-attempts.json',[x for x in commands if x['result']['exit_code']])
    files=[source]+[source.with_name(n+'.java') for n in runtime]
    files+=list((REPO/'tools').glob('*shared*.py'))+list((REPO/'tools').glob('*Shared*'))+list((REPO/'tools').glob('GpuRepair*'))
    files+=list((REPO/'gpu_generic_tests').glob('GGpuRepair*'))+list((REPO/'gpu_generic_tests').glob('GGpuShared*'))
    files+=list((REPO/'docs/performance').glob('Unified_GPU_Shared_Fingerprint*'))
    for name in ('frozen','old-shared','fixed','shared','trace'):
        files+=[root/name/'GPUCheckedTla.cu',root/name/'libtlc_gpu_checked_semantic.so']
    files+=list((root/'runtime-classes').rglob('*.class'))+list((root/'test-classes').rglob('*.class'))
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    if head!=json.loads((root/'start-manifest.json').read_text())['head']:raise ValueError('HEAD changed')
    save(root/'final-provenance.json',dict(head=head,
        protected=protected,hashes={str(f):digest(f) for f in sorted(set(files)) if f.is_file()},
        java_scope='four runtime classes plus test/helper classes rebuilt from current sources; unchanged dependency JAR; not full Java build',
        source_matches_shared=True,optimization_isolated=True,
        class_changes_since_device_validation=changed,
        class_change_scope='Only CPU ownership-test worker assertion propagation; runtime/workload classes byte-identical.'))
    save(root/'status.json',dict(decision='PROMOTE_E45_CANDIDATE_WITH_COMMON_REPAIRS',
        installed_to_production=False,full_MultiPaxos_exploration='NO_GO / NOT_RUN',layer_13='NOT_VALIDATED / NOT_RUN',
        historical_failure_attribution=controls,required_gates=summary['required_gates'],
        candidate_multiset_1_12='PASS: exact full records, canonical/permutation, accepted and run-local stable IDs',
        native_target_numeric_fp64='PASS: 44044 targets against independent TLC value fingerprints',
        accepted_values='PASS: MultiPaxos/Dijkstra 0-12, KVStore 0-8, Coffee32 Init/four-step slice',
        shared_walk_is_only_AB_source_difference=True,
        architecture='e45; same four Java repairs in A/B; 98304-byte requested stack, 1048576 visited; no later noinline',
        performance=summary['MultiPaxos']['wall'],
        limitations=['Finite workloads; pair collisions can merge states; no structural exactness.',
            'Not a full Java build, no production artifact overwritten.',
            'No universal stack/concurrency/recovery/full-model claims.',
            'KVStore pair process-time regressions and Coffee tiny-slice variation retained; no stable speedup claimed for them.',
            'No new effective stack measurement inside ordinary processes; no full Coffee Init/temporal decision.',
            'Cold first-use JIT is outside the predeclared ordinary benchmark series.']))
    print(json.dumps({m:summary[m]['wall'] for m in ('MultiPaxos','Dijkstra','KVStore')},indent=2))


if __name__=='__main__':main()
