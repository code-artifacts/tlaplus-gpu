#!/usr/bin/env python3
"""Analyze bounded PC observations without treating sample shares as wall time."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1048576), b''):
            digest.update(chunk)
    return digest.hexdigest()


def pc_read(path):
    functions, sources, kernels, info, records = {}, {}, {}, {}, []
    activity_drops = 0
    with path.open() as source:
        for line in source:
            row = line.rstrip('\n').split('\t')
            if row[0] == 'F':
                functions[int(row[1])] = row[4]
            elif row[0] == 'S':
                sources[int(row[1])] = (Path(row[3]).name, int(row[2]))
            elif row[0] == 'K':
                kernels[int(row[1])] = dict(start=int(row[2]), end=int(row[3]),
                    grid=int(row[4]), block=int(row[5]), registers=int(row[6]),
                    local_per_thread=int(row[7]), local_total=int(row[8]), name=row[9])
            elif row[0] == 'I':
                info[int(row[1])] = dict(total=int(row[2]), dropped=int(row[3]), period=int(row[4]))
            elif row[0] == 'P':
                records.append(tuple(map(int, row[1:])))
            elif row[0] == 'D':
                activity_drops += int(row[2])
    selected = {corr for corr, kernel in kernels.items() if 'genericResidentStepKernel' in kernel['name']}
    return dict(functions=functions, sources=sources, kernels=kernels, info=info,
        records=[row for row in records if row[0] in selected], selected=selected,
        activity_drops=activity_drops)


def disassembly_map(path, wanted):
    source_pattern = re.compile(r'//## File "([^"]+)", line (\d+)(?: inlined at "([^"]+)", line (\d+))?')
    instruction_pattern = re.compile(r'^\s*/\*([0-9a-f]+)\*/')
    pending, chain, last_source, result = [], (), False, {}
    with path.open() as source:
        for line in source:
            match = source_pattern.search(line)
            if match:
                if not last_source:
                    pending = []
                pending.append((Path(match[1]).name, int(match[2])))
                last_source = True
                continue
            match = instruction_pattern.match(line)
            if match:
                if last_source:
                    chain = tuple(pending)
                last_source = False
                offset = int(match[1], 16)
                if offset in wanted:
                    if offset in result:
                        raise ValueError('ambiguous instruction offset across sections')
                    result[offset] = chain
    return result


def context(chain):
    # Only explicit retained inline origins qualify. Recursive helper roots
    # without a caller are intentionally left unattributed.
    cu_lines = [line for file, line in chain if file == 'GPUCheckedTla.cu']
    if any(2198 <= line <= 2314 or 5424 <= line <= 5446 for line in cu_lines):
        return 'explicit_identity_inline_origin'
    if any(file == 'GPUCheckedTlaEvalBody.cuh' for file, line in chain):
        return 'explicit_ir_inline_origin_not_separated_by_next_vs_checks'
    if any(5177 <= line <= 5252 for line in cu_lines):
        return 'explicit_visited_inline_origin'
    if chain and all(file == 'GPUCheckedTla.cu' and 1600 <= line <= 2314 for file, line in chain):
        return 'shared_semantic_helper_caller_not_retained'
    return 'other_or_unresolved'


def pc_summary(data, mapping):
    by_line, stalls, by_root, by_context, by_chain = (Counter() for _ in range(5))
    string_by_context = Counter()
    total = unknown = unmapped = locator_mismatch = record_inclusive = 0
    for corr, function, locator, offset, stall, samples, latency in data['records']:
        total += samples
        location = data['sources'].get(locator, ('UNKNOWN', 0))
        by_line[location] += samples
        stalls[stall] += samples
        chain = mapping.get(offset, ())
        if locator not in data['sources']:
            unknown += samples
        if not chain:
            unmapped += samples
        elif location not in chain:
            locator_mismatch += samples
        by_root[chain[-1] if chain else ('UNKNOWN', 0)] += samples
        by_context[context(chain)] += samples
        by_chain[chain] += samples
        if location[0] == 'GPUCheckedTla.cu' and 1633 <= location[1] <= 1643:
            string_by_context[context(chain)] += samples
        if any(file == 'GPUCheckedTla.cu' and 1840 <= line <= 1874 for file, line in chain):
            record_inclusive += samples
    string = sum(count for (file, line), count in by_line.items()
        if file == 'GPUCheckedTla.cu' and 1633 <= line <= 1643)
    record = sum(count for (file, line), count in by_line.items()
        if file == 'GPUCheckedTla.cu' and 1840 <= line <= 1874)
    selected_info = [data['info'][corr] for corr in data['selected'] if corr in data['info']]
    return dict(retained_samples=total, reported_samples=sum(row['total'] for row in selected_info),
        hardware_drops=sum(row['dropped'] for row in selected_info), activity_drops=data['activity_drops'],
        effective_periods=sorted({row['period'] for row in selected_info}),
        unknown_source_samples=unknown, unmapped_instruction_samples=unmapped,
        source_locator_not_in_inline_chain_samples=locator_mismatch,
        semantic_string_index_samples=string, semantic_string_index_share=string / total,
        semantic_record_pair_direct_samples=record, semantic_record_pair_direct_share=record / total,
        semantic_record_pair_inclusive_samples=record_inclusive,
        semantic_record_pair_inclusive_share=record_inclusive / total,
        semantic_string_index_by_explicit_context=dict(string_by_context),
        by_source_line=[dict(file=file, line=line, samples=count) for (file, line), count in by_line.most_common(50)],
        by_outermost_retained_line=[dict(file=file, line=line, samples=count) for (file, line), count in by_root.most_common(35)],
        by_explicit_inline_context=dict(by_context),
        top_inline_chains=[dict(chain=chain, samples=count) for chain, count in by_chain.most_common(25)],
        stalls_numeric=dict(stalls),
        fused_kernels=[data['kernels'][corr] for corr in sorted(data['selected'])],
        scope='Serialized CUPTI scheduler PC/stall samples; shares are not time fractions or historical deep attribution.')


def main(root, output='bounded-analysis-v2.json'):
    result = dict(runs={}, paired={}, pc={}, input_manifest_sha256=sha(root / 'inputs.json'))
    data = {path.parent.name: pc_read(path) for path in sorted((root / 'runs').glob('*/pc.tsv'))}
    wanted = {record[3] for item in data.values() for record in item['records']}
    mapping = disassembly_map(root / 'disassembly-0/run.log', wanted)
    for name, item in data.items():
        result['pc'][name] = pc_summary(item, mapping)
    for run in sorted((root / 'runs').iterdir()):
        log = (run / 'run.log').read_text()
        timing = re.search(r'nativeWallMs=([\d.E+-]+), acceptedCheckWallMs=([\d.E+-]+), csrWaitWallMs=([\d.E+-]+), layerWallMs=([\d.E+-]+)', log)
        if not timing or 'COMPLEX_PROXY_PASS' not in log:
            raise ValueError('missing completed proxy run')
        metrics = dict(zip(['native_ms', 'accepted_checks_ms', 'csr_wait_ms', 'layer_ms'], map(float, timing.groups())))
        events = [(int(base), int(count), float(ms)) for base, count, ms in re.findall(
            r'NORMALIZED_FUSED_EVENT mode=0 source_base=(\d+) sources=(\d+) ms=([\d.]+)', log)]
        if len(events) != 2 or [row[1] for row in events] != [1, 14]:
            raise ValueError('unexpected descriptor layout')
        metrics.update(first_descriptor_ms=events[0][2], later_descriptor_ms=events[1][2],
            fused_ms=sum(row[2] for row in events),
            step_ms=float(re.search(r'step_wall_ms=([\d.]+)', log)[1]),
            process_seconds=json.loads((run / 'result.json').read_text())['wall_seconds'],
            full_value_files={name: sha(run / name) for name in [
                'sources.states', 'cpu-candidates.states', 'expected.states', 'accepted-01.states']},
            command_sha256=sha(run / 'command.json'), log_sha256=sha(run / 'run.log'),
            pass_line=next(line for line in log.splitlines() if line.startswith('COMPLEX_PROXY_PASS')))
        result['runs'][run.name] = metrics
    files = ['sources.states', 'cpu-candidates.states', 'expected.states', 'accepted-01.states']
    result['all_eight_full_value_outputs_identical'] = all(len({run['full_value_files'][name]
        for run in result['runs'].values()}) == 1 for name in files)
    for metric in ['native_ms', 'fused_ms', 'later_descriptor_ms', 'first_descriptor_ms', 'step_ms', 'process_seconds']:
        deltas = [100 * (result['runs']['pc-' + key][metric] / result['runs']['plain-' + key][metric] - 1)
            for key in ['A', 'B', 'C']]
        med = statistics.median(deltas)
        result['paired'][metric] = dict(pc_minus_plain_percent=deltas, median_percent=med,
            numerical_overhead_threshold_met=med <= 5 and max(deltas) <= 10)
    result['qualification'] = dict(numerical_only=True, stable_steady_state_window='NOT_ESTABLISHED',
        reason='Each JVM initializes one artificial proxy layer; legacy PC sampling serializes kernels. No phase timing qualification or wall-share inference.')
    result['model_files'] = {str(path): sha(path) for path in [
        Path('/root/tlaplus-gpu/experiment/simple/MultiPaxos-SMR/MultiPaxos_MC.tla'),
        Path('/root/tlaplus-gpu/experiment/simple/MultiPaxos-SMR/MultiPaxos.tla'),
        Path('/root/tlaplus-gpu/experiment/simple/MultiPaxos-SMR/MultiPaxos_MCno.cfg'),
        Path('/root/tlaplus-gpu/tlatools/org.lamport.tlatools/lib/gson/gson-2.8.6.jar')]}
    with (root / output).open('x') as target:
        json.dump(result, target, indent=2)
        target.write('\n')
    print(json.dumps(dict(all_eight_full_value_outputs_identical=result['all_eight_full_value_outputs_identical'],
        paired=result['paired'], pc={name: {key: row[key] for key in [
            'retained_samples', 'hardware_drops', 'activity_drops', 'semantic_string_index_share',
            'unmapped_instruction_samples', 'by_explicit_inline_context']} for name, row in result['pc'].items()}), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
