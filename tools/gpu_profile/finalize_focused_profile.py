#!/usr/bin/env python3
"""Summarize sampled work without converting lane cycles to device wall time."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
import subprocess

REPO=Path(__file__).resolve().parents[2]
SRC=REPO/'tlatools/org.lamport.tlatools/src'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def quantiles(values):
    ordered=sorted(values)
    if not ordered:return None
    return {str(p):ordered[max(0,math.ceil(p*len(ordered))-1)] for p in [.5,.9,.95,.99,1]}


def acceptance(root, results):
    traces = {}
    for off, on in [('trace-off', 'trace-on'), ('trace-wrappers-off', 'trace-wrappers-on')]:
        rows = []
        for name in [off, on]:
            path = root/'runs'/name/'oracle-result.json'
            digest = path.with_name('digests.tsv')
            if not path.is_file():
                rows.append(dict(run=name, status='NOT_RUN'))
                continue
            row = json.loads(path.read_text())
            markers = row.get('marker', [])
            ok = (row['exit_code'] == 0 and len(markers) == 1 and
                  all(flag in markers[0] for flag in ['FOCUSED_TRACE_ORACLE_PASS',
                      'full_candidate_multiset=true', 'numeric_fp=true',
                      'classification=true', 'stable_id_bijection=true']) and
                  digest.is_file() and sha(digest) == row.get('digest_output_sha256'))
            rows.append(dict(run=name, status='PASS' if ok else 'FAIL',
                             markers=markers, digest_sha256=row.get('digest_output_sha256')))
        comparable = all(r['status'] == 'PASS' and results.get(r['run'], {}).get(
            'accepted_values_match_cpu', False) for r in rows)
        equal = comparable and rows[0]['digest_sha256'] == rows[1]['digest_sha256']
        traces[on] = dict(runs=rows, off_on_digest_parity='PASS' if equal else
                         ('FAIL' if comparable else 'NOT_RUN'),
                         scope='Diagnostic PTXAS O0, small nonsymmetric FP80 fixtures; no deep replay or action-labelled trace.')
    sanitizers = {}
    for tool in ['memcheck', 'initcheck', 'racecheck', 'synccheck']:
        name = 'diagnostic-' + tool
        if name not in results:
            sanitizers[tool] = dict(status='NOT_RUN')
            continue
        row = results[name]; markers = row['sanitizer_summary']
        if tool == 'racecheck':
            clean = any('0 hazards displayed (0 errors, 0 warnings)' in m for m in markers)
        else:
            clean = any(re.search(r'ERROR SUMMARY: 0 errors\b', m) for m in markers)
        if tool == 'memcheck':
            clean = clean and any('LEAK SUMMARY: 0 bytes leaked in 0 allocations' in m for m in markers)
        sanitizers[tool] = dict(status='PASS' if row['exit_code'] == 0 and clean and
                               row['accepted_values_match_cpu'] else 'FAIL', markers=markers,
                               scope='GGpuRecursiveBoundRecords, three layers only')
    negative = {}
    for name, marker in [('cpu-failure', 'java.lang.AssertionError: invariant'),
                         ('diagnostic-failure', 'checked GPU invariant 0 is violated by a successor')]:
        log = root/'runs'/name/'run.log'
        if name not in results or not log.is_file():
            negative[name] = 'NOT_RUN'
        else:
            negative[name] = ('PASS_EXPECTED_REJECTION' if results[name]['exit_code'] == 1 and
                              marker in log.read_text(errors='replace') else 'FAIL')
    return dict(trace_pairs=traces, sanitizers=sanitizers, invariant_rejection=negative,
                accepted_parity={n:r['accepted_values_match_cpu'] for n,r in results.items()
                                 if not n.startswith('cpu') and r['exit_code'] == 0},
                unexecuted=['compile-macro-0 device run (O3 build exceeded time budget)',
                            'baseline O3 full candidate/FP/digest trace',
                            'VIEW/SYMMETRY/temporal property trace',
                            'fail-stop/retry/commit/CSR fault matrix',
                            'phase rotation and representative deep-layer replay',
                            'same-compiler resource delta and statistically repeated overhead calibration'],
                low_overhead_qualified=False, no_extra_sync_qualified=False,
                deep_attribution_qualified=False, optimization_authorized=False,
                decision='CONTINUE_MEASUREMENT; diagnostic prototype only')


def main(root):
    manifest=json.loads((root/'frozen/manifest.json').read_text());metrics=manifest['metrics'];owners=manifest['owners']
    results={}
    for path in (root/'runs').glob('*/result.json'):
        row=json.loads(path.read_text());samples=[s for d in row['samples'] for s in d['samples']]
        counts={name:sum(s['counts'][i] for s in samples) for i,name in enumerate(metrics)}
        for name in ['MAX_PROBE','MAX_RETRIES']:
            counts[name]=max((s['counts'][metrics.index(name)] for s in samples),default=0)
        result=dict(exit_code=row['exit_code'],model=row.get('model'),layers=row.get('layers'),
                    wall_seconds=row['wall_seconds'],fused_event_ms_sum=sum(row['event_ms']) if row['event_ms'] else None,
                    post_first_event_ms_sum=sum(row['event_ms'][1:]) if len(row['event_ms']) > 1 else None,sample_sources=len(samples),counts=counts,
                    sampled_source_candidate_quantiles=quantiles([s['counts'][metrics.index('CANDIDATES')] for s in samples]),
                    sampled_source_ir_quantiles=quantiles([sum(s['ir_by_owner']) for s in samples]),
                    owner_cycles={o:sum(s['exclusive_owner_cycles'][i] for s in samples) for i,o in enumerate(owners)},
                    ir_by_owner={o:sum(s['ir_by_owner'][i] for s in samples) for i,o in enumerate(owners)},
                    compares_by_owner={o:sum(s['compares_by_owner'][i] for s in samples) for i,o in enumerate(owners)},
                    scans_by_owner={o:sum(s['scans_by_owner'][i] for s in samples) for i,o in enumerate(owners)},
                    probe_log2_hist=[sum(s['probe_log2_hist'][i] for s in samples) for i in range(16)],
                    retry_log2_hist=[sum(s['retry_log2_hist'][i] for s in samples) for i in range(16)],
                    sanitizer_summary=row['sanitizer_summary'],
                    source_log_sha256=sha(path.with_name('run.log')))
        completed_cpu=[json.loads(p.read_text()) for p in (root/'runs').glob('*/result.json')]
        reference=[r for r in completed_cpu if r.get('cpu') and r['exit_code']==0 and r['accepted_complete'] and
                   r.get('model')==row.get('model') and r.get('config',r.get('model'))==row.get('config',row.get('model')) and r.get('layers')==row.get('layers')]
        result['accepted_values_match_cpu']=bool(reference) and row['exit_code']==0 and row['accepted_complete'] and row['value_hashes']==reference[0]['value_hashes']
        result['probe_observations_mean_sample']=((counts['ITERATIONS']-counts['RESERVED'])/(counts['FIND_CALLS']+counts['INSERT_CALLS'])
                      if counts['FIND_CALLS']+counts['INSERT_CALLS'] else None)
        if not samples:
            result['counts']=None
            result['owner_cycles']=None
            result['ir_by_owner']=None
            result['compares_by_owner']=None
            result['scans_by_owner']=None
            result['probe_log2_hist']=None
            result['retry_log2_hist']=None
        results[path.parent.name]=result
    actual={str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*') if p.is_file()}
    new_reports={'Focused_Profile_Artifact_Audit.md','Fused_Kernel_Call_Chain_Analysis.md',
                 'Focused_Profile_Instrumentation_Design.md','Deep_Layer_Profiling_Experiment_Plan.md',
                 'Profiling_Instrumentation_Correctness_Plan.md','Focused_GPU_Kernel_Profiling_Report.md'}
    changed=[p for p,h in manifest['protected'].items() if sha(Path(p))!=h]
    protection=dict(source_unchanged=actual==manifest['source'],
                    protected_mismatches=[p for p in changed if Path(p).name not in new_reports],
                    this_task_report_updates=[p for p in changed if Path(p).name in new_reports],
                    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
                    branch=subprocess.check_output(['git','rev-parse','--abbrev-ref','HEAD'],cwd=REPO,text=True).strip(),
                    working_diff_sha256=hashlib.sha256(subprocess.check_output(['git','diff','--binary'],cwd=REPO)).hexdigest(),
                    index_diff_sha256=hashlib.sha256(subprocess.check_output(['git','diff','--cached','--binary'],cwd=REPO)).hexdigest())
    expected_diff=sha(root/'frozen/dirty.patch');expected_index=sha(root/'frozen/staged.patch')
    protection.update(tracked_diff_unchanged=protection['working_diff_sha256']==expected_diff,
                      index_diff_unchanged=protection['index_diff_sha256']==expected_index)
    initial=(root/'initial-workspace-state.txt').read_text()
    hashes={p:h for h,p in re.findall(r'^([0-9a-f]{64})  (.+)$',initial,re.M) if p!='-'}
    protection['initial_existing_file_count']=len(hashes)
    protection['initial_existing_file_mismatches']=[p for p,h in hashes.items() if not (REPO/p).is_file() or sha(REPO/p)!=h]
    (root/'protection.json').write_text(json.dumps(protection,indent=2))
    (root/'acceptance-summary.json').write_text(json.dumps(acceptance(root, results),indent=2))
    (root/'work-summary.json').write_text(json.dumps(dict(results=results,
        warning='Lane cycles, source quantiles and probe histograms are sampled; no deep-layer attribution or optimization authorization.',
        histogram_bins='bin0={0,1}, bin1={2,3}, ..., bin14={16384..32767}, bin15={32768..unbounded}; MAX_PROBE counts advances, not terminal observations'),indent=2))
    print(json.dumps(dict(protection=protection,results={n:{k:v for k,v in r.items() if k in ['exit_code','model','wall_seconds','fused_event_ms_sum','sample_sources','accepted_values_match_cpu','counts']} for n,r in results.items()}),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);main(parser.parse_args().root)
