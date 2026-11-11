#!/usr/bin/env python3
"""Summarize raw evidence, preserving failed correctness gates and profiler units."""
import argparse
import csv
import filecmp
import json
from pathlib import Path
import re
import statistics as stats
import subprocess
from collections import defaultdict
from run_four_model_current import MODELS, REPO, digest, save


def distribution(values):
    values = sorted(values)
    return dict(n=len(values), min=min(values), median=stats.median(values),
                p90=values[int(.9*(len(values)-1))], p99=values[int(.99*(len(values)-1))],
                max=max(values), mean=stats.mean(values))


def trace(path):
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('"Start","Duration"'))
    header = next(csv.reader([lines[start]]))
    units = next(csv.reader([lines[start+1]]))
    scale = {'s':1., 'ms':.001, 'us':.000001, 'ns':1e-9}[units[1]]
    rows = []
    for line in lines[start+2:]:
        fields = next(csv.reader([line]))
        if len(fields) != len(header):
            continue
        try:
            row = dict(zip(header, fields))
            row['seconds'] = float(row['Duration']) * scale
            rows.append(row)
        except ValueError:
            continue
    return dict(duration_unit=units[1], rows=rows)


def replay_completed(path):
    result = path.parent / 'result.json'
    log = path.parent / 'run.log'
    return (result.is_file() and json.loads(result.read_text())['exit_code'] == 0
            and log.is_file() and 'REPLAY_PASS samples=' in log.read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    root = args.out.resolve()
    answer = dict(models={}, identity='TLC FP64 vs GPU (FP64,digest)', full_model=False,
                  exact_previsited_candidates='NOT_VALIDATED on current e45f948 binary',
                  current_sanitizer_gate='FAIL: initcheck, see individual logs')
    timed = json.loads((root/'bench-results.json').read_text())
    for model, (_, _, _, depth) in MODELS.items():
        item = {}
        fixture = root/('fixtures-'+model+'-01-probe/output')
        profile = list(csv.DictReader((fixture/'profile.tsv').open(), delimiter='\t'))
        sources = list(csv.DictReader((fixture/'sources.tsv').open(), delimiter='\t'))
        item['workload'] = []
        for layer in profile:
            d = int(layer['depth'])
            candidates = int(layer['generated'])
            item['workload'].append(dict(depth=d, sources=int(layer['sources']), candidates=candidates,
                accepted=int(layer['accepted']), duplicate_fraction=1-int(layer['accepted'])/candidates,
                independent_encoded_bytes=int(layer['bytes']), bytes_per_candidate=int(layer['bytes'])/candidates,
                max_value_depth=int(layer['max_depth']), value_types=layer['value_types'],
                candidates_per_source=distribution([int(s['candidates']) for s in sources if int(s['depth'])==d])))
        item['timing'] = {}
        for mode in ('cpu', 'gpu'):
            selected = [r for r in timed if r['name'].startswith('bench-'+model+'-') and r['name'].endswith('-'+mode) and r['complete']]
            item['timing'][mode] = dict(samples=[r['wall_seconds'] for r in selected],
                distribution=distribution([r['wall_seconds'] for r in selected]) if selected else None,
                layer_wall_sum_seconds=[sum(l['wall_ms'] for l in r['layers'])/1000 for r in selected],
                layers={str(d):dict(
                    wall_ms=distribution([r['layers'][d-1]['wall_ms'] for r in selected]),
                    sources=selected[0]['layers'][d-1]['sources'],
                    generated=selected[0]['layers'][d-1]['generated'],
                    accepted=selected[0]['layers'][d-1]['accepted'],
                    distinct=selected[0]['layers'][d-1]['distinct'],
                    generated_per_second=distribution([r['layers'][d-1]['generated']*1000/r['layers'][d-1]['wall_ms'] for r in selected])
                ) for d in range(1, depth+1)} if selected else {})
        if model!='CoffeeCan':
            prof = trace(root/('nvprof-'+model+'-01-gpu/run.log'))
            groups = defaultdict(float)
            for row in prof['rows']:
                groups[row['Name'].split('(')[0]] += row['seconds']
            fused = [r for r in prof['rows'] if r['Name'].startswith('genericResidentStepKernel(')]
            width = 2 if model=='Dijkstra' else 1
            if len(fused)!=depth*width:
                raise ValueError('Unexpected fused call count '+model)
            item['device'] = dict(unit=prof['duration_unit'], totals_seconds=dict(groups), fused_layers=[])
            for d in range(1, depth+1):
                calls = fused[(d-1)*width:d*width]
                work = item['workload'][d-1]
                seconds = sum(float(r['seconds']) for r in calls)
                item['device']['fused_layers'].append(dict(depth=d, seconds=seconds,
                    grid_blocks=[int(r['Grid X']) for r in calls], threads_per_block=[int(r['Block X']) for r in calls],
                    registers=[int(r['Registers Per Thread']) for r in calls],
                    microseconds_per_source=seconds*1e6/work['sources'],
                    microseconds_per_candidate=seconds*1e6/work['candidates'],
                    nanoseconds_per_logical_byte=seconds*1e9/work['independent_encoded_bytes']))
            comparisons=[]
            for d in range(depth+1):
                a=root/(f'accepted-values-final-{model}-01-cpu/output/accepted-{d:02d}.states')
                b=root/(f'accepted-values-final-{model}-02-gpu/output/accepted-{d:02d}.states')
                comparisons.append(dict(depth=d,equal=filecmp.cmp(a,b,shallow=False),bytes=a.stat().st_size))
            item['full_accepted_value_comparison']=comparisons
        item['canonical_replay'] = {}
        events=defaultdict(list)
        sample_rows=[]
        for path in sorted(root.glob('canonical-'+model+'-[123]-[01]/rows.tsv')):
            # A failed replay may have written valid earlier layers. None of
            # that process is admitted as a completed performance sample.
            if not replay_completed(path):
                continue
            observe=int(path.parent.name[-1]); spans=defaultdict(list)
            for row in csv.DictReader(path.open(),delimiter='\t'):
                key=(int(row['depth']),int(row['repeat']),row['mode'])
                spans[key].append(row)
                if observe and int(row['depth'])==int(profile[-1]['depth']) and row['mode']=='full':
                    sample_rows.append(row)
            for (d, repeat, mode), records in spans.items():
                if len(records)!=512 or len({r['index'] for r in records})!=512:
                    raise ValueError('Missing/duplicate replay rows '+str(path))
                if len({r['event_ms'] for r in records})!=1:
                    raise ValueError('Inconsistent event records')
                events[(d,mode,observe)].append(float(records[0]['event_ms']))
            expected={(d, r, m) for d in range(1, int(profile[-1]['depth'])+1)
                      for r in range(4) for m in ('full', 'identity')}
            if set(spans)!=expected:
                raise ValueError('Incomplete replay layers/modes '+str(path))
        final=int(profile[-1]['depth'])
        for mode in ('full','identity'):
            for observe in (0,1):
                samples=events[(final,mode,observe)]
                item['canonical_replay'][mode+'_'+str(observe)]=distribution(samples) if samples else None
        if sample_rows:
            item['canonical_replay']['calls']=distribution([int(r['compare_calls']) for r in sample_rows])
            item['canonical_replay']['fp_calls']=distribution([int(r['fp_compares']) for r in sample_rows])
            item['canonical_replay']['digest_calls']=distribution([int(r['digest_compares']) for r in sample_rows])
            item['canonical_replay']['depth']=distribution([int(r['max_depth']) for r in sample_rows])
            item['canonical_replay']['phase_cycle_fraction']={
                name:distribution([int(r[field])/max(1,int(r['cycles'])) for r in sample_rows])
                for name,field in [('selection','selection_cycles'),('fp','fp_cycles'),('digest','digest_cycles')]}
            item['canonical_replay']['cycles']=distribution([int(r['cycles']) for r in sample_rows])
            cost=stats.median(events[(final,'full',0)])
            sample_meta=list(csv.DictReader((fixture/'samples.tsv').open(),delimiter='\t'))
            lookup={r['id']:int(r['bytes']) for r in sample_meta if int(r['depth'])==final}
            # Fixed-grid repetition is explicit; use the exact repeated byte denominator.
            selected=sample_rows[:512]
            item['canonical_replay']['microseconds_per_candidate']=cost*1000/512
            item['canonical_replay']['nanoseconds_per_repeated_logical_byte']=cost*1e6/sum(lookup[r['id']] for r in selected)
            item['canonical_replay']['observation_overhead_fraction']=stats.median(events[(final,'full',1)])/cost-1
        answer['models'][model]=item
    commands=[]
    for path in sorted(root.glob('*/command.json')):
        result=path.parent/'result.json'
        commands.append(dict(command=str(path),sha256=digest(path),result=json.loads(result.read_text()) if result.is_file() else None))
    save(root/'command-index.json',commands)
    save(root/'analysis-current.json',answer)
    initial=json.loads((root/'manifest.json').read_text())['hashes']
    protected=[p for p in initial if p.endswith(('.jar','.so','.cfg','.tla')) or '/src/' in p]
    save(root/'protected-input-verification.json',dict(checked=len(protected),mismatches=[p for p in protected if digest(p)!=initial[p]]))
    files=list((REPO/'tools').glob('*Current*'))+list((REPO/'tools').glob('*four_model_current.py'))
    files += list((REPO/'tools').glob('GpuModel*.java'))
    files += [REPO/'tools/run_four_model_current.py',REPO/'tools/run_current_canonical_replay.py',REPO/'tools/build_current_canonical_replay.py']
    save(root/'final-tool-hashes.json',{str(p):digest(p) for p in set(files) if p.is_file()})
    environment={}
    for name,cmd in {
        'gpu':['nvidia-smi','--query-gpu=index,name,uuid,driver_version,memory.total,memory.free,compute_cap,temperature.gpu,clocks.sm,power.draw','--format=csv'],
        'processes':['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv'],
        'java':['/usr/local/jdk/jdk-12/bin/java','-version'],
        'git':['git','status','--short']}.items():
        result=subprocess.run(cmd,cwd=REPO,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        environment[name]=dict(argv=cmd,exit_code=result.returncode,output=result.stdout)
    save(root/'environment-final.json',environment)
    print('Summarized',len(commands),'commands')
    for m,item in answer['models'].items():
        print(m,'timings', {k:v['samples'] for k,v in item['timing'].items()},'canonical',item['canonical_replay'])


if __name__=='__main__':
    main()
