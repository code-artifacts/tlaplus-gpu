#!/usr/bin/env python3
"""Keep complete pairs and exact comparisons separate from failed admission gates."""
import argparse
import csv
import json
import statistics as stats
from pathlib import Path
from run_four_model_current import save, digest

def distribution(values):
    center=stats.median(values)
    return dict(samples=values,median=center,minimum=min(values),maximum=max(values),
                mad=stats.median(abs(x-center) for x in values))

def exact_file(a,b):
    with a.open('rb') as left,b.open('rb') as right:
        while True:
            x,y=left.read(1048576),right.read(1048576)
            if x!=y: raise ValueError('exact comparison failed: '+str(a))
            if not x:return

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();root=a.out.resolve()
    raw=json.loads((root/'bench-results.json').read_text())
    if len(raw)!=8 or any(r['exit_code'] or not r['complete'] or len(r['layers'])!=12 for r in raw):
        raise ValueError('missing/failed benchmark; no partial success')
    byname={r['name']:r for r in raw};pairs=[];layer_rows=[]
    for i in range(4):
        baseline=byname['bench-baseline-%02d'%i];candidate=byname['bench-candidate-%02d'%i]
        for x,y in zip(baseline['layers'],candidate['layers']):
            if any(x[k]!=y[k] for k in ('depth','sources','generated','accepted','distinct')):
                raise ValueError('benchmark count mismatch')
        pairs.append(dict(pair=i,baseline_s=baseline['wall_seconds'],candidate_s=candidate['wall_seconds'],
            saved_s=baseline['wall_seconds']-candidate['wall_seconds'],
            reduction=1-candidate['wall_seconds']/baseline['wall_seconds']))
    for d in range(12):
        row={k:raw[0]['layers'][d][k] for k in ('depth','sources','generated','accepted','distinct')}
        for name in ('baseline','candidate'):
            values=[byname['bench-%s-%02d'%(name,i)]['layers'][d]['wall_ms'] for i in range(4)]
            row[name+'_wall_ms']=distribution(values)
            row[name+'_candidates_per_s']=distribution([row['generated']*1000/v for v in values])
        layer_rows.append(row)
    replay={}
    for model in ('Dijkstra','KVStore','CoffeeCan','MultiPaxos'):
        rows=list(csv.DictReader((root/('replay-'+model+'.tsv')).open(),delimiter='\t'))
        depth=max(int(r['layer']) for r in rows);selected=[r for r in rows if int(r['layer'])==depth and r['index']=='0']
        reference=[float(r['event_ms']) for r in selected if r['mode']=='reference']
        shared=[float(r['event_ms']) for r in selected if r['mode']=='shared']
        replay[model]=dict(depth=depth,reference_ms=distribution(reference),shared_ms=distribution(shared),
            reduction=1-stats.median(shared)/stats.median(reference),outputs=len(rows),
            cpu_fp64_mismatches=sum(r['cpu_equal']=='0' for r in rows))
    exact=[]
    for d in range(1,13):
        left=root/'exact-12-output-v2'/('cpu-%02d.records'%d)
        right=root/'exact-12-output-v2'/('gpu-%02d.records'%d)
        exact_file(left,right)
        exact.append(dict(depth=d,status='PASS',cpu=str(left),gpu=str(right),bytes=left.stat().st_size,
                          sha256=digest(left)))
    summary=dict(pairs=pairs,layers=layer_rows,replay=replay,exact_candidate_records=exact,
        wall={name:distribution([byname['bench-%s-%02d'%(name,i)]['wall_seconds'] for i in range(4)])
              for name in ('baseline','candidate')},
        decision='EXPERIMENT_ONLY: independent numeric FP64 and pre-existing FAILED/terminal-layer gates fail',
        scope='e45 12 layers; 96KiB requested; no noinline boundary; not production TLC ratio')
    save(root/'summary-shared.json',summary)
    with (root/'layers-shared.csv').open('w') as file:
        writer=csv.writer(file);writer.writerow(['depth','sources','candidates','accepted','identities','baseline_ms','candidate_ms','baseline_candidates_s','candidate_candidates_s'])
        for r in layer_rows:writer.writerow([r['depth'],r['sources'],r['generated'],r['accepted'],r['distinct'],
            r['baseline_wall_ms']['median'],r['candidate_wall_ms']['median'],
            r['baseline_candidates_per_s']['median'],r['candidate_candidates_per_s']['median']])
    print(json.dumps(summary['wall'],indent=2));print('EXACT_CANDIDATE_RECORDS_PASS',len(exact))

if __name__=='__main__':main()
