#!/usr/bin/env python3
"""Keep operation counts, component device events and model wall separate."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_counts(run):
    return [{key: value for key, value in layer.items() if key != 'wall_ms'} for layer in run['layers']]


def medians(baseline, candidate):
    base_median, candidate_median = map(statistics.median, (baseline, candidate))
    return dict(baseline=baseline, candidate=candidate, baseline_median=base_median,
        candidate_median=candidate_median, median_ratio=base_median / candidate_median)


def main(root, output, require_model):
    fixture=root/'revised-fixture'
    log=(fixture/'fixture-count-run/run.log').read_text()
    timing=(fixture/'fixture-timing-run/run.log').read_text()
    summary=dict(evidence=str(root),source_protection=json.loads((root/'source-protection.json').read_text()),
        count_pass=next(line for line in log.splitlines() if line.startswith('CURSOR_PASS')),
        counts=[dict(name=name,mode=int(mode),side=side,slots=int(slots),compares=int(compares),tokens=int(tokens))
            for name,mode,side,slots,compares,tokens in re.findall(
                r'WALK_SCAN name=(\S+) mode=(\d+) side=(\S+) slots=(\d+) compares=(\d+) tokens=(\d+)',log)],
        fixtures={},model={},identity={},artifacts={})
    for path in root.rglob('result.json'):
        summary['artifacts'][str(path.relative_to(root))]=json.loads(path.read_text())
    for name,mode,pair,side,ms in re.findall(
        r'FP_EVENT root=(\S+) mode=(\d+) pair=(\d+) side=(\S+) repeats=8 lanes=128 ms=([\d.]+)',timing):
        row=summary['fixtures'].setdefault(name+'/'+mode,{'baseline':[],'cursor':[]})
        row[side].append(float(ms))
    for row in summary['fixtures'].values():
        row['baseline_median_ms']=statistics.median(row['baseline'])
        row['cursor_median_ms']=statistics.median(row['cursor'])
        row['median_ratio']=row['baseline_median_ms']/row['cursor_median_ms']
        row['scope']='8 launches of 128 identical synthetic values; count hooks compiled out; not model wall.'
    for directory in sorted((root/'model').glob('*')):
        text=(directory/'run.log').read_text()
        layers=[dict(depth=int(d),sources=int(s),generated=int(g),accepted=int(a),distinct=int(n),wall_ms=float(t))
            for d,s,g,a,n,t in re.findall(r'WORKLOAD_LAYER depth=(\d+) sources=(\d+) generated=(\d+) accepted=(\d+) distinct=(\d+) wall_ms=([\d.]+)',text)]
        values={path.name:sha(path) for path in (directory/'output').glob('accepted-*.states')}
        row=dict(result=json.loads((directory/'result.json').read_text()),layers=layers,accepted_value_hashes=values,
            layer_total_ms=sum(x['wall_ms'] for x in layers),
            fused_total_ms=sum(map(float,re.findall(r'NORMALIZED_FUSED_EVENT .*? ms=([\d.]+)',text))),
            completed=bool(re.search(r'^(WORKLOAD_BOUNDED_COMPLETE|ACCEPTED_VALUES_COMPLETE)\b', text, re.M)))
        if (directory/'gpu-memory.json').exists():
            row['sampled_peak_device_bytes']=json.loads((directory/'gpu-memory.json').read_text())['sampled_peak_device_bytes']
        summary['model'][directory.name]=row
    for directory in sorted((root/'identity').glob('*')):
        text=(directory/'run.log').read_text()
        events=[]
        unit = None
        for row in csv.reader(text.splitlines()):
            if len(row) == 20 and row[0] == row[1] and row[1] in ('s', 'ms', 'us', 'ns'):
                unit = row[1]
            if len(row) == 20 and 'gpuSemanticValidationIdentityKernel' in row[-2]:
                if unit is None:
                    raise ValueError('nvprof trace missing time unit')
                events.append(float(row[1]) * {'s': 1000, 'ms': 1, 'us': .001, 'ns': .000001}[unit])
        summary['identity'][directory.name]=dict(result=json.loads((directory/'result.json').read_text()),
            jni_wall_ms=[float(x) for x in re.findall(r'^IDENTITY_ONLY repeat=-?\d+ .*?jni_wall_ms=([\d.]+)',text,re.M)],
            device_trace_ms=events,
            output_hashes={path.name:sha(path) for path in (directory/'output').glob('*.tsv')},
            completed='IDENTITY_PROBE_PASS' in text)
    if require_model:
        model = summary['model']
        oracle = {name: digest for name, digest in model['cpu-values']['accepted_value_hashes'].items()
            if name <= 'accepted-07.states'}
        assert sorted(oracle) == [f'accepted-{depth:02}.states' for depth in range(8)]
        for name in ('baseline-values', 'candidate-values', 'baseline-normalized-values', 'candidate-normalized-values'):
            assert model[name]['accepted_value_hashes'] == oracle, name
            if name != 'baseline-values':
                assert model[name]['completed'] and model[name]['result']['exit_code'] == 0, name
        reference_counts = model_counts(model['cpu-counts'])[:7]
        assert len(reference_counts) == 7
        groups = [[model[side+'-'+pair] for pair in 'ABC'] for side in ('baseline', 'candidate')]
        for row in groups[0] + groups[1]:
            assert row['completed'] and row['result']['exit_code'] == 0
            assert model_counts(row) == reference_counts
        summary['model_parity'] = dict(accepted_layers=list(oracle), layer_counts=reference_counts)
        summary['paired'] = {key: medians(*([row[key] for row in group] for group in groups))
            for key in ('layer_total_ms', 'fused_total_ms', 'sampled_peak_device_bytes')}
        summary['paired']['process_seconds'] = medians(*([row['result']['wall_seconds'] for row in group] for group in groups))
        replay = summary['identity']
        groups = [[replay[side+'-'+pair] for pair in 'ABC'] for side in ('baseline', 'candidate')]
        hashes = replay['baseline-A']['output_hashes']
        assert hashes.keys() == {'input-values.tsv', 'cpu-fp.tsv', 'fp-digest.tsv'}
        for row in groups[0] + groups[1]:
            assert row['completed'] and row['result']['exit_code'] == 0 and row['output_hashes'] == hashes
            assert len(row['device_trace_ms']) == len(row['jni_wall_ms']) == 4
        summary['identity_parity'] = hashes
        for key in ('device_trace_ms', 'jni_wall_ms'):
            summary['paired']['identity_'+key] = medians(*([statistics.median(row[key][1:]) for row in group] for group in groups))
    with (root/output).open('x') as target:
        json.dump(summary,target,indent=2);target.write('\n')
    print(json.dumps({key:summary[key] for key in ['count_pass','fixtures','paired'] if key in summary},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--output', default='cursor-results.json')
    parser.add_argument('--require-model', action='store_true')
    args = parser.parse_args()
    main(args.root, args.output, args.require_model)
