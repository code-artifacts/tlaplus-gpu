#!/usr/bin/env python3
"""Exact gate inventory and paired bounded performance; never infers full model correctness."""
import argparse
import csv
import json
from pathlib import Path
import random
import re
import statistics as st
from run_four_model_current import save, digest


def distribution(values):
    return dict(samples=values,median=st.median(values),minimum=min(values),maximum=max(values),
                population_stddev=st.pstdev(values))


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();p=a.out
    result={}
    for stage in ('gates','exact','regress','sanitizer'):
        f=p/(stage+'-results.json');rows=json.loads(f.read_text()) if f.exists() else []
        failed=any(r['acceptance']!='PASS' for r in rows)
        complete=len(rows)=={'gates':10,'exact':4,'regress':29,'sanitizer':7}[stage]
        result[stage]=dict(result='FAIL' if failed else 'PASS' if complete else 'NOT_VALIDATED',rows=rows)
    perf=p/'perf-results.json'
    if perf.exists():
        rows=json.loads(perf.read_text())
        if len(rows)!=12 or any(r['acceptance']!='PASS' or len(r['layers'])!=12 for r in rows):
            result['performance']=dict(result='NOT_VALIDATED',rows=rows)
        else:
            signature=lambda r:[(x['depth'],x['sources'],x['generated'],x['accepted'],x['distinct']) for x in r['layers']]
            if not all(signature(r)==signature(rows[0]) for r in rows):raise ValueError('performance workload mismatch')
            groups={m:[r for r in rows if r['mode']==m] for m in ('fp64-digest','normalized64')}
            paired=[]
            for i in range(0,12,2):
                pair={r['mode']:r for r in rows[i:i+2]};base=pair['fp64-digest'];new=pair['normalized64']
                paired.append(dict(pair=i//2+1,order=[r['mode'] for r in rows[i:i+2]],
                     baseline_seconds=base['wall_seconds'],candidate_seconds=new['wall_seconds'],
                     candidate_minus_baseline_seconds=new['wall_seconds']-base['wall_seconds'],
                     improvement_percent=100*(1-new['wall_seconds']/base['wall_seconds'])))
            modes={m:dict(process=distribution([r['wall_seconds'] for r in data]),
                         sum_layers_seconds=distribution([sum(x['wall_ms'] for x in r['layers'])/1000 for r in data])) for m,data in groups.items()}
            layers=[]
            for i in range(12):
                row=dict(rows[0]['layers'][i]);row.pop('wall_ms')
                row['modes']={m:dict(wall_ms=distribution([r['layers'][i]['wall_ms'] for r in data]),
                        generated_per_second=distribution([row['generated']*1000/r['layers'][i]['wall_ms'] for r in data])) for m,data in groups.items()}
                layers.append(row)
            # Small-N descriptive interval, not an assumption that six observations prove general speedup.
            rng=random.Random(6412);improvements=[r['improvement_percent'] for r in paired]
            boot=sorted(st.median(rng.choices(improvements,k=6)) for _ in range(10000))
            benefit=all(x>0 for x in improvements) and st.median(improvements)>2 and boot[250]>0
            result['performance']=dict(result='RELIABLE_BOUNDED_BENEFIT' if benefit else 'NO_RELIABLE_BOUNDED_BENEFIT',
                  rows=rows,modes=modes,layers=layers,paired=paired,
                  paired_improvement_percent=distribution(improvements),paired_median_bootstrap95=[boot[250],boot[9749]],
                  criterion='All six pairs improve, paired median >2%, descriptive bootstrap interval >0; finite workload only.',
                  note='No samples excluded. Process includes startup/teardown. Layer sum excludes initialization. Not CPU speedup.')
            write_csv(p/'perf-samples.csv', [dict(name=r['name'], mode=r['mode'],
                process_seconds=r['wall_seconds'],
                sum_layers_seconds=sum(x['wall_ms'] for x in r['layers'])/1000,
                exit_code=r['exit_code']) for r in rows])
            write_csv(p/'perf-pairs.csv', [dict(r, order='/'.join(r['order'])) for r in paired])
            write_csv(p/'perf-layers.csv', [dict(name=r['name'], mode=r['mode'], **layer,
                generated_per_second=layer['generated']*1000/layer['wall_ms'])
                for r in rows for layer in r['layers']])
    profile=p/'profile-results.json'
    if profile.exists():
        reports=[]
        for r in json.loads(profile.read_text()):
            log=(p/r['name']/'run.log').read_text()
            events=[dict(mode=int(x[0]),base=int(x[1]),sources=int(x[2]),ms=float(x[3])) for x in re.findall(
                r'NORMALIZED_FUSED_EVENT mode=(\d+) source_base=(\d+) sources=(\d+) ms=([\d.]+)',log)]
            cursor=0;layers=[]
            for layer in r['layers']:
                covered=0;times=[];local_end=0
                while covered<layer['sources']:
                    if cursor>=len(events):raise ValueError('missing fused event')
                    e=events[cursor];cursor+=1
                    # Native sourceBase resets at every JNI host batch, including
                    # multiple 64MiB target batches within a single Java layer.
                    if e['base'] not in (0,local_end):raise ValueError('event batch source coverage mismatch')
                    local_end=e['base']+e['sources']
                    covered+=e['sources'];times.append(e['ms'])
                if covered!=layer['sources']:raise ValueError('event source overflow')
                layers.append(dict(depth=layer['depth'],fused_ms=sum(times),wall_ms=layer['wall_ms'],event_count=len(times)))
            if cursor!=len(events):raise ValueError('extra fused events')
            reports.append(dict(name=r['name'],mode=r['mode'],process_seconds=r['wall_seconds'],layers=layers,
                                fused_ms=sum(x['fused_ms'] for x in layers)))
        result['attribution']=dict(reports=reports,method='CUDA events bracket fused launches on existing compute stream, read after existing fence.',
             scopes='Fused includes Next, GPU invariants, identity and visited; excludes accepted compaction, copies, host checks, commit.',
             concurrent_intervals='Do not add this nested interval to inclusive JNI or layer wall.')
        if 'performance' in result and 'modes' in result['performance']:
            result['attribution']['observed_on_off_wall_shift_percent']={m:100*(st.median([r['process_seconds'] for r in reports if r['mode']==m])/
                result['performance']['modes'][m]['process']['median']-1) for m in ('fp64-digest','normalized64')}
            result['attribution']['perturbation_caveat']='Two on vs six off observations per mode; shift includes noise, logging and order. Not pure timer overhead.'
        write_csv(p/'profile-layers.csv', [dict(name=r['name'], mode=r['mode'], **layer)
            for r in reports for layer in r['layers']])
    all_correct=all(result[s]['result']=='PASS' for s in ('gates','exact','regress','sanitizer'))
    result['decision']='VALIDATED_BOUNDED_MCNO_ONLY' if all_correct and result.get('performance',{}).get('result')=='RELIABLE_BOUNDED_BENEFIT' else 'EXPERIMENT_ONLY_DO_NOT_ENABLE'
    result['full_multipaxos']='NO_GO'
    result['artifact_hashes']={str(f):digest(f) for f in (p/'current.jar',p/'native/libtlc_gpu_checked_semantic.so')}
    save(p/'analysis.json',result)
    # Index every retained attempt, not only the accepted final artifact's runs.
    commands=[]
    for command in sorted(p.parent.rglob('command.json')):
        outcome=command.parent/'result.json'
        commands.append(dict(directory=str(command.parent.relative_to(p.parent)),
            command=json.loads(command.read_text()),
            result=json.loads(outcome.read_text()) if outcome.exists() else None))
    save(p/'command-index.json',commands)
    # Complete evidence file hashes, including raw full normalized records and failed attempts.
    save(p/'evidence-hashes.json',{str(f.relative_to(p)):digest(f) for f in p.rglob('*')
         if f.is_file() and f.name not in ('evidence-hashes.json',)})
    print(result['decision'])


if __name__=='__main__':main()
