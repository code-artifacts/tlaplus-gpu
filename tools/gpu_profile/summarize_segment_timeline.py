#!/usr/bin/env python3
"""Validate observer records before summarizing. Never add nested/overlap times.

CUDA events are stream timestamp intervals, not sampled kernel-active cycles.
In particular scan can include host allocation/submission gaps. Payload runs on
another stream and is always kept separate from the compute-stream denominator.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def union_ns(intervals):
    total, limit = 0, None
    for start, end in sorted(intervals):
        require(end >= start, 'negative host interval')
        total += max(0, end - max(start, limit if limit is not None else start))
        limit = max(end, limit if limit is not None else end)
    return total


def summarize(records, expected_layers=None, full_edges=True):
    require(bool(records), 'no observer records')
    layers, by_layer = {}, defaultdict(list)
    for row in records:
        require(row.get('schema') == 1, 'unsupported timeline schema')
        require(row.get('valid', True), 'invalid/incomplete CUDA observation')
        require(row['event'] not in ['incomplete', 'slot_overwrite'], 'incomplete/overwritten observer record')
        require(row['event'] in ['descriptor', 'generation', 'compaction', 'payload', 'payload_bytes', 'host', 'layer'],
                'unknown observer event')
        if 'stream_interval_ms' in row:
            require(row['stream_interval_ms'] >= 0, 'negative device interval')
        layer = row['layer']
        require(layer > 0, 'invalid layer')
        if row['event'] == 'layer':
            require(layer not in layers, 'duplicate commit/layer record')
            layers[layer] = row
        else:
            by_layer[layer].append(row)
    require(layers.keys() == by_layer.keys(), 'native records without a committed Java layer or vice versa')
    require(sorted(layers) == list(range(1, len(layers) + 1)), 'missing layer')
    if expected_layers is not None:
        require(len(layers) == expected_layers, 'wrong number of complete layers')
    result = []
    for depth, layer in sorted(layers.items()):
        host_fields = ['native_wall_ns', 'cpu_edge_wall_ns', 'accepted_check_wall_ns',
                       'csr_drain_wall_ns', 'commit_wall_ns', 'host_other_wall_ns']
        require(all(layer[k] >= 0 for k in host_fields), 'negative host accounting')
        require(sum(layer[k] for k in host_fields) == layer['layer_wall_ns'], 'host partition does not close')
        rows = by_layer[depth]
        groups = defaultdict(list)
        for row in rows:
            groups[row['descriptor']].append(row)
        compute = dict(generation=0.0, successful_compaction=0.0, failed_compaction=0.0)
        stage_ms = [0.0] * 6
        compaction_groups = {}
        scan_host_ns = payload_ms = accepted = sources = edges = attempts = failures = 0
        intervals = []
        for descriptor, entries in groups.items():
            desc = [r for r in entries if r['event'] == 'descriptor']
            gen = [r for r in entries if r['event'] == 'generation']
            require(len(desc) == len(gen) == 1, 'descriptor must have exactly one generation and completion')
            require(desc[0]['complete'] and gen[0]['status'] == 0, 'descriptor/generation failed')
            require(desc[0]['sources'] == gen[0]['count'] and gen[0]['count'] > 0, 'source count mismatch')
            require(gen[0]['edges'] >= gen[0]['accepted'] >= 0, 'invalid generation totals')
            sources += gen[0]['count']
            accepted += gen[0]['accepted']
            edges += gen[0]['edges']
            compute['generation'] += gen[0]['stream_interval_ms']
            intervals.append((gen[0]['host_begin_ns'], gen[0]['host_end_ns']))
            chunks = defaultdict(list)
            for r in entries:
                if r['event'] == 'compaction':
                    chunks[r['path'], r['first']].append(r)
                elif r['event'] == 'host':
                    intervals.append((r['host_begin_ns'], r['host_end_ns']))
            successes = {}
            for key, sequence in chunks.items():
                sequence.sort(key=lambda r: r['attempt'])
                require([r['attempt'] for r in sequence] == list(range(1, len(sequence) + 1)),
                        'missing/duplicate attempt')
                for i, r in enumerate(sequence):
                    require(r['count'] > 0, 'empty candidate chunk')
                    require(r['status'] == 0 or (r['status'] in [5, 6] and r['count'] > 1),
                            'nonretryable failure or exhausted single-state capacity')
                    require(r['demand_complete'] == (r['status'] == 0), 'mislabelled demand completeness')
                    require(r['scan_host_ns'] >= 0, 'negative scan host interval')
                    if i:
                        previous = sequence[i - 1]
                        require(previous['status'] != 0, 'attempt after success')
                        require(r['count'] == (previous['count'] + 1) // 2, 'retry is not the original halving policy')
                    require(len(r['stage_stream_ms']) == 6 and all(v >= 0 for v in r['stage_stream_ms']),
                            'invalid stage intervals')
                    require(sum(r['stage_stream_ms']) <= r['stream_interval_ms'] + 0.01,
                            'stage intervals exceed enclosing compute interval')
                    kind = 'successful_compaction' if r['status'] == 0 else 'failed_compaction'
                    group_key = r['path'] + ':' + ('OK' if r['status'] == 0 else
                                                  'HEAP_OVERFLOW' if r['status'] == 5 else 'SHARE_OVERFLOW')
                    group = compaction_groups.setdefault(group_key, dict(attempts=0, candidate_roots=0,
                        stream_interval_ms=0.0, scan_host_ns_nested=0, stage_stream_ms=[0.0] * 6))
                    group['attempts'] += 1
                    group['candidate_roots'] += r['count']
                    group['stream_interval_ms'] += r['stream_interval_ms']
                    group['scan_host_ns_nested'] += r['scan_host_ns']
                    group['stage_stream_ms'] = [a + b for a, b in zip(group['stage_stream_ms'], r['stage_stream_ms'])]
                    compute[kind] += r['stream_interval_ms']
                    attempts += 1
                    failures += r['status'] != 0
                    scan_host_ns += r['scan_host_ns']
                    stage_ms = [a + b for a, b in zip(stage_ms, r['stage_stream_ms'])]
                    intervals.append((r['host_begin_ns'], r['host_end_ns']))
                require(sequence[-1]['status'] == 0, 'committed descriptor has an unfinished chunk')
                successes[key] = sequence[-1]['count']
            for path, count in [('accepted', gen[0]['accepted']), ('edge', gen[0]['edges'])]:
                if path == 'edge' and not full_edges:
                    continue
                cursor = 0
                for (_, first), size in sorted((k, n) for k, n in successes.items() if k[0] == path):
                    require(first == cursor, 'missing/overlapping compacted candidates')
                    cursor += size
                require(cursor == count, 'success chunks do not cover generation roots')
            for event in ['payload', 'payload_bytes']:
                payloads = [r for r in entries if r['event'] == event]
                mapped = {(r['path'], r['first']): r['count'] for r in payloads}
                require(len(mapped) == len(payloads) and mapped == successes, 'missing/duplicate payload')
                if event == 'payload':
                    payload_ms += sum(r['stream_interval_ms'] for r in payloads)
                else:
                    require(all(r['bytes'] > 0 for r in payloads), 'invalid payload byte count')
        require(accepted == layer['accepted'], 'accepted total disagrees with Java commit')
        covered = union_ns(intervals)
        require(covered <= layer['native_wall_ns'], 'native host intervals exceed JNI wall budget')
        denominator = sum(compute.values())
        result.append(dict(layer=depth, sources=sources, generated_edges=edges, accepted=accepted,
                           attempts=attempts, failed_attempts=failures,
                           compaction_by_path_and_status=compaction_groups,
                           compute_stream_intervals_ms=compute,
                           covered_compute_fractions={k: (v / denominator if denominator else None)
                                                      for k, v in compute.items()},
                           compaction_stage_stream_ms=dict(zip(['mark', 'measure', 'scan', 'assign', 'copy', 'map'], stage_ms)),
                           scan_host_ns_nested=scan_host_ns,
                           payload_stream_ms_separate=payload_ms,
                           host_partition_ns={k: layer[k] for k in host_fields},
                           covered_native_host_union_ns=covered,
                           native_unexplained_host_ns=layer['native_wall_ns'] - covered,
                           layer_wall_ns=layer['layer_wall_ns']))
    for previous, current in zip(result, result[1:]):
        require(current['sources'] == previous['accepted'], 'source frontier does not match previous commit')
    return dict(schema=1, layers=result,
                denominator='covered compute stream intervals only; excludes other kernels, payload and host',
                cautions=['stream intervals can include host submission/idle gaps; scan is not kernel-active time',
                          'scan host time is nested in attempt host time; never add it again',
                          'payload uses another stream and can overlap compute; never add it to compute shares',
                          'host and device times are separate accounts; no combined total',
                          'observer overhead and full semantic oracle must pass before accepting an optimization'])


def load(path):
    rows = []
    for line in path.read_text(errors='replace').splitlines():
        if line.startswith('GPU_TIMELINE '):
            rows.append(json.loads(line[len('GPU_TIMELINE '):]))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('log', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--layers', type=int)
    p.add_argument('--compact-edges', action='store_true')
    a = p.parse_args()
    result = summarize(load(a.log), a.layers, not a.compact_edges)
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(a.output)
