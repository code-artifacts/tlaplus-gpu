#!/usr/bin/env python3
"""Close a stopped qualification attempt, retaining failures and unrun gates."""
import argparse
import json
from pathlib import Path

from qualify_focused_profile import CU, REPO, protect, sha


def integrity(root):
    result = root/'qualification-result.json'
    previous = json.loads(result.read_text())
    paths = list(previous['report_hashes'])+list(previous['tool_hashes'])
    record = dict(qualification_result_sha256=sha(result),
        note='Current report/tool hashes supersede the earlier report_hashes/tool_hashes; original result retained.',
        current_hashes={p:sha(p) for p in paths},
        original_decision_unchanged=previous['decision'],
        protection_sha256=sha(root/'protection.json'))
    with (root/'final-report-integrity.json').open('x') as output:
        json.dump(record,output,indent=2);output.write('\n')
    print('Final report/tool integrity recorded:',root/'final-report-integrity.json')


def finalize(root):
    build = json.loads((root/'profile/build/result.json').read_text())
    if build['exit_code'] == 0:
        raise ValueError('O3 succeeded: must complete paired products and correctness before closing')
    process_samples = json.loads((root/'profile/build/compiler-processes.json').read_text())
    stages = {}
    peak_rss = {}
    for sample in process_samples:
        for line in sample['processes']:
            columns = line.split(None, 6)
            if len(columns) != 7:
                continue
            executable = Path(columns[6].split()[0]).name
            stages.setdefault(executable, []).append(sample['elapsed'])
            peak_rss[executable] = max(peak_rss.get(executable, 0),int(columns[5]))
    stage_summary = {name: dict(first_observed_seconds=min(times),
        last_observed_seconds=max(times),peak_observed_rss_kib=peak_rss[name])
        for name,times in stages.items()}
    frozen = json.loads((root/'profile/source-hashes.json').read_text())
    actual = {str(p.relative_to(root/'profile/source')):sha(p)
              for p in (root/'profile/source').rglob('*') if p.is_file()}
    if frozen != actual:
        raise ValueError('frozen instrumented source changed during build')
    host_tests = json.loads((root/'host-tests.json').read_text())
    component = json.loads((root/'component-summary.json').read_text())
    api = json.loads((root/'component-recovery-audit.json').read_text())
    if host_tests['exit_code'] or not all(r['exit_code']==0 for r in component.values()) or not api['all_three_pass']:
        raise ValueError('component validation is not all passing')
    protect(root)
    protection = json.loads((root/'protection.json').read_text())
    required = ['source','head','branch','dirty','index']
    if protection['existing_file_changes'] or not all(protection[k+'_unchanged'] for k in required):
        raise ValueError('protected workspace state changed')
    tools = [REPO/'tools/gpu_profile'/name for name in [
        'qualify_focused_profile.py','QualifiedProfileRuntime.cuh',
        'QualifiedProfileLifecycle.cu','test_qualified_profile.py',
        'inspect_qualified_inputs.py','summarize_qualified_recovery.py',
        'finalize_qualified_profile.py']]
    reports = [REPO/'research'/name for name in [
        'Profiling_Qualification_Fix.md','Profiling_Correctness_Results.md',
        'Profiling_Overhead_Calibration.md','Deep_Workload_Readiness.md',
        'Next_Stage_Performance_Decision.md']]
    evidence = {str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=sha(p))
        for p in root.rglob('*') if p.is_file() and
        (p.suffix in ['.json','.log','.patch','.nsys-rep','.sqlite'] or p.name=='lifecycle')}
    result = dict(decision='CONTINUE_MEASURING_NO_MECHANISM_OPTIMIZATION',
        sync_recovery='PASS_COMPONENT_ONLY_SOURCE_INTEGRATION_NOT_RUN',
        formal_o3='TIMEOUT' if build['timed_out'] else 'FAILED',
        full_tlc_correctness='NOT_RUN', overhead_calibration='NOT_RUN',
        representative_deep_input='NOT_AVAILABLE_FOR_CURRENT_MCNO',
        dominating_region='NOT_DETERMINED', full_build=build,
        approximate_stage_observations=stage_summary,
        source_hashes_unchanged=True,protection=protection,
        not_run=['compile-off O3', 'runtime-off/count/cycles full TLC',
                 'full candidate/FP/digest/ID/new-existing parity with new library',
                 'property rejection with new library','full-library four sanitizers',
                 'MCno prefix4 with new library','four-mode overhead calibration',
                 'deep replay/proxy execution','production JNI library load'],
        tool_hashes={str(p):sha(p) for p in tools},
        report_hashes={str(p):sha(p) for p in reports}, evidence=evidence)
    with (root/'qualification-result.json').open('x') as output:
        json.dump(result,output,indent=2);output.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['evidence','tool_hashes','report_hashes']},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--integrity-only',action='store_true')
    args=parser.parse_args()
    if args.integrity_only:
        integrity(args.root)
    else:
        finalize(args.root)
