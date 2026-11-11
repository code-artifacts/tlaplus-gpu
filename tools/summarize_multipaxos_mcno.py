#!/usr/bin/env python3
"""Attribute recorded MCno timings; keep GPU activity separate from host wall."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import re
import statistics


def layers(path):
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith('GPU checked layer timing:'):
            row = dict(re.findall(r'(\w+)=([\d.E+-]+)', line))
            rows.append({k: float(v) for k, v in row.items()})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.out
    raw = Path('/data/multipaxos-gpu-highmem.v0EtZo/run.log').read_text()
    timings = layers(Path('/data/multipaxos-gpu-highmem.v0EtZo/run.log'))
    progress = [dict(re.findall(r'(\w+)=([\d.E+-]+)', line))
                for line in raw.splitlines() if line.startswith('GPU progress:')]
    if len(timings) != 18 or len(progress) != 18:
        raise ValueError('expected the complete recorded 18-layer prefix')
    if [int(x['depth']) for x in timings] != list(range(1, 19)) or \
       [int(x['depth']) for x in progress] != list(range(1, 19)):
        raise ValueError('duplicate, missing or unordered original layer')
    original = []
    prev = dict(generated=0, distinct=1, frontier=1, h2dBytes=0,
                d2hPayloadBytes=0, h2dCalls=0, d2hCalls=0, segmentHeaders=0)
    for timer, p in zip(timings, progress):
        p = {k: int(float(v)) for k, v in p.items()}
        n, accepted, sources = p['generated']-prev['generated'], p['distinct']-prev['distinct'], prev['frontier']
        original.append(dict(depth=p['depth'], sources=sources, generated=n, accepted=accepted,
            native_s=timer['nativeWallMs']/1000, check_s=timer['acceptedCheckWallMs']/1000,
            wall_s=timer['layerWallMs']/1000, native_us_candidate=timer['nativeWallMs']*1000/n,
            native_ms_source=timer['nativeWallMs']/sources, candidates_source=n/sources,
            nonnew_fraction=1-accepted/n, h2d_bytes_source=(p['h2dBytes']-prev['h2dBytes'])/sources,
            d2h_bytes_accepted=(p['d2hPayloadBytes']-prev['d2hPayloadBytes'])/accepted,
            minimum_full_segments=math.ceil(sources/32768),
            logical_input_segments_inferred=1 if p['depth']==1 else (p['h2dCalls']-prev['h2dCalls'])//2,
            average_input_segment_fill=sources/(32768*(1 if p['depth']==1 else
                                       (p['h2dCalls']-prev['h2dCalls'])//2)),
            output_segments=p['segmentHeaders']-prev['segmentHeaders'],
            heap_peak_mib=p['heapPeakWords']*8/1048576,
            jni_calls=timer['segments']))
        prev = p
    save(root / 'original-derived.json', original)
    with (root / 'original-derived.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=original[0].keys()); writer.writeheader(); writer.writerows(original)

    profile_file = root / 'profile-00-32768/run.log'
    text = profile_file.read_text()
    start = text.index('"Start","Duration"')
    activities = list(csv.DictReader(io.StringIO(text[start:])))[1:]
    fused = [a for a in activities if a.get('Name', '').startswith('genericResidentStepKernel(')]
    groups = {}
    for a in activities:
        if not a.get('Duration') or not a.get('Name'):
            continue
        name = a['Name']
        group = ('fused' if name.startswith('genericResidentStepKernel(') else
                 'H2D' if name == '[CUDA memcpy HtoD]' else
                 'D2H' if name == '[CUDA memcpy DtoH]' else
                 'D2D' if name == '[CUDA memcpy DtoD]' else
                 'memset' if 'memset' in name else 'other_kernels')
        group_row = groups.setdefault(group, dict(seconds=0, calls=0))
        group_row['seconds'] += float(a['Duration']); group_row['calls'] += 1
    profile_layers = []
    index = 0
    for row in original[:13]:
        count = math.ceil(row['sources']/32768)
        events = fused[index:index+count]; index += count
        if len(events) != count:
            raise ValueError('missing fused activities')
        timer = layers(profile_file)[row['depth']-1]
        seconds = sum(float(a['Duration']) for a in events)
        profile_layers.append(dict(depth=row['depth'], sources=row['sources'], generated=row['generated'],
            fused_s=seconds, kernel_count=count,
            fused_us_candidate=seconds*1e6/row['generated'],
            fused_ms_source=seconds*1000/row['sources'],
            fused_ns_h2d_byte=seconds*1e9/(row['h2d_bytes_source']*row['sources']),
            native_s=timer['nativeWallMs']/1000, check_s=timer['acceptedCheckWallMs']/1000,
            wall_s=timer['layerWallMs']/1000, fused_native_ratio=seconds*1000/timer['nativeWallMs'],
            fused_layer_ratio=seconds*1000/timer['layerWallMs'],
            event_durations_s=[float(a['Duration']) for a in events],
            grids=[int(a['Grid X']) for a in events],
            registers=[int(a['Registers Per Thread']) for a in events]))
    if index != len(fused):
        raise ValueError('unexpected extra fused launches')
    save(root / 'profile-summary.json', dict(groups=groups, layers=profile_layers,
        timing_scope='GPU activity durations; overlapping streams are not added into elapsed wall.',
        per_byte_scope='H2D encoded input byte; not full logical candidate bytes',
        dropped='No dropped-activity warning in log; lack of warning is not a completeness proof.'))
    second = root / 'profile-00-65536'
    if (second / 'result.json').exists():
        status = json.loads((second / 'result.json').read_text())
        if not status['complete'] or status['exit_code']:
            raise ValueError('second profile did not complete')
        log = (second / 'run.log').read_text()
        begin = log.index('"Start","Duration"')
        b_events = [a for a in list(csv.DictReader(io.StringIO(log[begin:])))[1:]
                    if a.get('Name', '').startswith('genericResidentStepKernel(')]
        shape = lambda events: [[a[k] for k in ('Grid X', 'Grid Y', 'Grid Z',
                 'Block X', 'Block Y', 'Block Z', 'Registers Per Thread')] for a in events]
        if shape(fused) != shape(b_events):
            raise ValueError('changed launch geometry: investigate before interpreting batch hypothesis')
        save(root / 'profile-batch-comparison.json', dict(
            same_fused_geometry=True, launches=len(fused), shape=shape(fused),
            a_durations_s=[float(a['Duration']) for a in fused],
            b_durations_s=[float(a['Duration']) for a in b_events],
            a_fused_sum_s=sum(float(a['Duration']) for a in fused),
            b_fused_sum_s=sum(float(a['Duration']) for a in b_events),
            conclusion='Input/output descriptors still limit the effective GPU batch to 32768. '
                       'This does not prove that the two requested parameter values have no other effect.',
            profile_repetitions_per_configuration=1))
    bench = []
    for directory in sorted(root.glob('bench-??-*')):
        if not (directory / 'result.json').exists():
            continue
        row = json.loads((directory / 'result.json').read_text())
        if not re.fullmatch('bench-\d\d-\d+', row['name']):
            continue
        times = layers(directory / 'run.log')
        if row['complete']:
            if [int(x['depth']) for x in times] != list(range(1, 14)):
                raise ValueError('incomplete successful timing sample')
            for original_row, measured in zip(original[:13], row['layers']):
                for key in ('depth', 'sources', 'generated', 'accepted'):
                    if original_row[key] != measured[key]:
                        raise ValueError('different bounded workload: '+row['name']+' '+key)
        row['layer_sum_s'] = sum(t['layerWallMs'] for t in times)/1000
        row['native_sum_s'] = sum(t['nativeWallMs'] for t in times)/1000
        row['check_sum_s'] = sum(t['acceptedCheckWallMs'] for t in times)/1000
        row['timings'] = times
        bench.append(row)
    summary = {}
    for batch in (32768, 65536):
        valid = [r for r in bench if r['name'].endswith(str(batch)) and r['complete']]
        if valid:
            summary[batch] = {metric: dict(samples=[r[metric] for r in valid],
                median=statistics.median(r[metric] for r in valid),
                minimum=min(r[metric] for r in valid), maximum=max(r[metric] for r in valid))
                for metric in ('wall_seconds', 'layer_sum_s', 'native_sum_s', 'check_sum_s')}
    pairs = []
    for r in range(3):
        pair = {int(x['name'].rsplit('-', 1)[1]): x for x in bench
                if x['name'].startswith('bench-%02d-' % r) and x['complete']}
        if len(pair) == 2:
            pairs.append(dict(round=r, seconds=pair[65536]['wall_seconds']-pair[32768]['wall_seconds'],
                relative=pair[65536]['wall_seconds']/pair[32768]['wall_seconds']-1))
    save(root / 'bench-summary.json', dict(samples=bench, groups=summary, pairs=pairs,
        scope='Counts corroborate timing only; no new exact candidate or stable-ID correctness claim.'))
    print(json.dumps(dict(profile=groups, bench=summary, pairs=pairs), indent=2))


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


if __name__ == '__main__':
    main()
