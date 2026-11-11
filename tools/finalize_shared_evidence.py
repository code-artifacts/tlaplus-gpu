#!/usr/bin/env python3
"""Index every completed experiment, including failed acceptance attempts."""
import argparse
import json
from pathlib import Path
import subprocess

from run_four_model_current import REPO, digest, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    root = args.out.resolve()
    if not str(root).startswith('/data/tmp/'):
        raise ValueError('isolated evidence directory required')
    prior = Path('/data/tmp/tlc-four-model-e45f948.p4M4fp')
    start = json.loads((prior / 'manifest.json').read_text())['hashes']
    mutable = REPO / 'tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu'
    protected = []
    for name, expected in start.items():
        path = Path(name)
        if path == mutable or '/tools/' in name:
            continue
        actual = digest(path) if path.is_file() else None
        protected.append(dict(path=name, expected_sha256=expected, sha256=actual,
                              unchanged=actual == expected))
    extra = REPO / 'experiment/simple/MultiPaxos-SMR/MultiPaxos_MCno.cfg'
    original_extra = json.loads((root / 'full-run-audit.json').read_text())['protected'][str(extra)]
    protected.append(dict(path=str(extra), expected_sha256=original_extra,
                          sha256=digest(extra), unchanged=digest(extra) == original_extra))
    if not all(row['unchanged'] for row in protected):
        raise ValueError('protected input/artifact changed')
    if mutable.read_bytes() != (root / 'candidate/GPUCheckedTla.cu').read_bytes():
        raise ValueError('working CUDA differs from tested candidate')
    classes = []
    for path in sorted((prior / 'classes').rglob('GpuModelWorkloadProbe*.class')):
        rebuilt = root / 'classes' / path.relative_to(prior / 'classes')
        classes.append(dict(loaded_path=str(path), loaded_sha256=digest(path),
                            rebuilt_path=str(rebuilt), rebuilt_sha256=digest(rebuilt),
                            equal=path.read_bytes() == rebuilt.read_bytes()))
    if len(classes) != 3 or not all(row['equal'] for row in classes):
        raise ValueError('ordinary driver class provenance mismatch')
    commands = []
    for directory in sorted(root.iterdir()):
        command_path = directory / 'command.json'
        if not command_path.is_file():
            continue
        result_path = directory / 'result.json'
        command = json.loads(command_path.read_text())
        result = json.loads(result_path.read_text()) if result_path.is_file() else None
        log = directory / 'run.log'
        row = dict(name=directory.name, command=command, result=result,
                   command_sha256=digest(command_path),
                   log=str(log), log_sha256=digest(log) if log.is_file() else None)
        if directory.name.startswith('exact-') and 'traces' not in directory.name:
            suffix = '-v2' if directory.name.endswith('-v2') else ''
            row['additional_environment'] = {
                'TLC_SHARED_TRACE_DIR': str(root / ('exact-12-traces' + suffix))}
        commands.append(row)
    save(root / 'command-index.json', dict(commands=commands,
        rule='No failed attempt removed. Generic complete field applies only to WORKLOAD driver; '
             'JUnit/replay/host/CSR/exact tests use their own assertions and exit status.'))
    files = [mutable, Path(__file__).resolve()]
    files += list((REPO / 'tools').glob('*Shared*'))
    files += list((REPO / 'tools').glob('*shared*.py'))
    files += list((REPO / 'gpu_generic_tests').glob('GGpuShared*'))
    files += list((root / 'classes').rglob('*.class'))
    for name in ('baseline', 'candidate', 'trace'):
        files += [root / name / 'GPUCheckedTla.cu', root / name / 'libtlc_gpu_checked_semantic.so']
    files += list((REPO / 'docs/performance').glob('Unified_GPU_Shared_Fingerprint*'))
    provenance = dict(head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO,
                                                  text=True).strip(),
        protected=protected, ordinary_loaded_classes=classes,
        hashes={str(path): digest(path) for path in sorted(set(files)) if path.is_file()},
        source_matches_tested_candidate=True,
        java_scope='Test/helper classes compiled from current sources; unchanged baseline JAR; '
                   'not a complete Java source build.',
        stack_scope='96KiB requested in ordinary processes; replay queries effective 98304. '
                    'Historical noinline/64KiB binary is not selected.')
    save(root / 'final-provenance.json', provenance)
    failed = [dict(name=row['name'], exit_code=row['result']['exit_code'],
                   log=row['log'], command=str(root / row['name'] / 'command.json'))
              for row in commands if row['result'] and row['result']['exit_code'] != 0]
    save(root / 'failed-attempts.json', failed)
    save(root / 'status.json', dict(decision='EXPERIMENT_ONLY',
        full_model='NOT_RUN; NO_GO', historical_complete_speedup_premise='UNKNOWN',
        mechanism='Share structural ordering/traversal for FP64 and digest; distinct streams unchanged.',
        acceptance={
            'native_pair_parity_replay': 'PASS',
            'host_pair_boundary_UBSan': 'PASS: 168 cases, 94 rejects; not independent TLC oracle',
            'MultiPaxos_candidates_actions_permutation_stable_ids_1_12': 'PASS: diagnostic candidate copy',
            'MultiPaxos_accepted_values_0_12': 'PASS: ordinary candidate library, independent CPU reference',
            'numeric_TLC_FP64_compatibility': 'FAIL: present in baseline; not repaired',
            'property_detection_and_initial_failing_layer_no_commit': 'PASS: tested GPU/CPU checks, visited capacity',
            'continuation_after_FAILED': 'FAIL: step can mutate committed depth before throwing; baseline reproduced',
            'empty_terminal_commit_once': 'FAIL: repeated terminal layer commit; baseline reproduced',
            'GPU_labels_async_CSR_CPU_SCC': 'PASS: original 2-vertex fairness fixture and independent CPU result',
            'memcheck_MultiPaxos_8': 'PASS: ordinary candidate, zero errors/leaks',
            'memcheck_GPU_labels_async_CSR': 'PASS: ordinary candidate, zero errors/leaks',
            'initcheck_MultiPaxos_2': 'PASS: ordinary candidate, zero errors',
            'initcheck_KVStore_2': 'FAIL: 4 CSR copy errors; same 4 on baseline',
            'racecheck_synccheck': 'NOT_RUN',
            'new_candidate_noinline_64KiB': 'NOT_VALIDATED',
            'heap_frontier_commit_injection': 'NOT_VALIDATED: current e45 lacks newer test interfaces'},
        performance=dict(scope='12-layer custom driver, e45, 96KiB request, 1M visited',
            pairs=4, median_baseline_s=41.01403667032719,
            median_candidate_s=25.186435844749212,
            median_reduction=1 - 25.186435844749212 / 41.01403667032719,
            interpretation='Experimental bounded end-to-end improvement; not accepted production TLC speedup'),
        commands=len(commands), nonzero_attempts=len(failed),
        remaining=['Resolve baseline numeric FP64 contract/oracle mismatch without changing identity silently.',
                   'Restore/validate fail-stop and terminal-layer commit guards in current source.',
                   'Resolve KVStore CSR initcheck failure.',
                   'Rebase shared traversal alone onto validated noinline/64KiB source and repeat artifact-specific gates.']))
    print(json.dumps(dict(commands=len(commands), nonzero_attempts=len(failed),
                          protected=len(protected), decision='EXPERIMENT_ONLY')))


if __name__ == '__main__':
    main()
