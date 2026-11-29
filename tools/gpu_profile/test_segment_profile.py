#!/usr/bin/env python3
"""Host validation. Synthetic timeline values are not performance samples."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from summarize_segment_timeline import summarize, union_ns

HERE = Path(__file__).resolve().parent


def fixture():
    rows = [dict(schema=1, event='descriptor', layer=1, descriptor=1, sources=2, complete=True),
            dict(schema=1, event='generation', layer=1, descriptor=1, count=2,
                 status=0, accepted=1, edges=4, stream_interval_ms=10,
                 host_begin_ns=0, host_end_ns=10)]
    start = 10
    for path, first, attempt, count, status in [('edge', 0, 1, 4, 6), ('edge', 0, 2, 2, 0),
                                              ('edge', 2, 1, 2, 0), ('accepted', 0, 1, 1, 0)]:
        rows.append(dict(schema=1, event='compaction', layer=1, descriptor=1, path=path,
                         first=first, attempt=attempt, count=count, status=status, valid=True,
                         demand_complete=status == 0, scan_host_ns=3,
                         stream_interval_ms=6, stage_stream_ms=[1] * 6,
                         host_begin_ns=start, host_end_ns=start + 10))
        start += 10
        if status == 0:
            common = dict(schema=1, layer=1, descriptor=1, path=path, first=first, count=count)
            rows.extend([dict(common, event='payload', valid=True, stream_interval_ms=2),
                         dict(common, event='payload_bytes', bytes=100)])
    rows.append(dict(schema=1, event='layer', layer=1, native_wall_ns=100,
                     cpu_edge_wall_ns=20, accepted_check_wall_ns=2, csr_drain_wall_ns=3,
                     commit_wall_ns=4, host_other_wall_ns=1, layer_wall_ns=130, accepted=1))
    return rows


class LedgerTest(unittest.TestCase):
    def test_accounts_stay_separate_and_close(self):
        layer = summarize(fixture(), 1)['layers'][0]
        self.assertEqual(layer['attempts'], 4)
        self.assertEqual(layer['failed_attempts'], 1)
        self.assertEqual(layer['compute_stream_intervals_ms'],
                         dict(generation=10, successful_compaction=18, failed_compaction=6))
        self.assertEqual(layer['scan_host_ns_nested'], 12)
        self.assertEqual(layer['payload_stream_ms_separate'], 6)
        self.assertEqual(layer['covered_native_host_union_ns'], 50)
        self.assertEqual(layer['native_unexplained_host_ns'], 50)
        self.assertEqual(layer['compaction_by_path_and_status']['edge:SHARE_OVERFLOW']['candidate_roots'], 4)
        self.assertEqual(layer['compaction_by_path_and_status']['edge:OK']['attempts'], 2)

    def test_host_union_handles_nesting_and_overlap(self):
        self.assertEqual(union_ns([(0, 20), (5, 10), (15, 30), (50, 60)]), 40)

    def test_missing_attempt_rejected(self):
        rows = fixture()
        rows[3]['attempt'] = 3
        with self.assertRaisesRegex(ValueError, 'missing/duplicate attempt'):
            summarize(rows)

    def test_wrong_halving_rejected(self):
        rows = fixture()
        rows[3]['count'] = 3
        with self.assertRaisesRegex(ValueError, 'halving'):
            summarize(rows)

    def test_failed_chunk_cannot_commit(self):
        rows = fixture()
        rows[3]['status'] = 5
        rows[3]['demand_complete'] = False
        with self.assertRaisesRegex(ValueError, 'unfinished chunk'):
            summarize(rows)

    def test_missing_payload_rejected(self):
        rows = [r for r in fixture() if not (r['event'] == 'payload' and r['path'] == 'accepted')]
        with self.assertRaisesRegex(ValueError, 'payload'):
            summarize(rows)

    def test_false_or_incomplete_observation_rejected(self):
        for event in ['incomplete', 'slot_overwrite']:
            rows = fixture() + [dict(schema=1, event=event, layer=1, descriptor=1, valid=False)]
            with self.assertRaises(ValueError):
                summarize(rows)

    def test_failure_is_not_a_complete_layer(self):
        rows = fixture()
        rows[0]['complete'] = False
        with self.assertRaisesRegex(ValueError, 'failed'):
            summarize(rows)

    def test_nested_device_time_not_added_twice(self):
        rows = fixture()
        rows[2]['stage_stream_ms'] = [2] * 6
        with self.assertRaisesRegex(ValueError, 'exceed'):
            summarize(rows)

    def test_unbalanced_host_partition_rejected(self):
        rows = fixture()
        rows[-1]['layer_wall_ns'] += 1
        with self.assertRaisesRegex(ValueError, 'does not close'):
            summarize(rows)

    def test_missing_commit_rejected(self):
        with self.assertRaisesRegex(ValueError, 'committed'):
            summarize(fixture()[:-1])

    def test_next_layer_must_process_previous_commit(self):
        first, second = fixture(), fixture()
        for row in second:
            row['layer'] = 2
        # First layer commits one source; this synthetic second layer claims two.
        with self.assertRaisesRegex(ValueError, 'previous commit'):
            summarize(first + second)
        for row in second:
            if row['event'] == 'descriptor':
                row['sources'] = 1
            if row['event'] == 'generation':
                row['count'] = 1
        self.assertEqual(len(summarize(first + second)['layers']), 2)


def cpp_contracts(output, ubsan=False):
    cmd = ['/usr/bin/g++', '-std=c++17', '-O1', '-g', '-Wall', '-Wextra',
           '-ftrapv', '-D_GLIBCXX_ASSERTIONS',
           str(HERE / 'host_observer_test.cpp'), '-o', str(output / 'host-observer-test')]
    if ubsan:
        cmd[1:1] = ['-fsanitize=undefined', '-fno-sanitize-recover=undefined']
    results = []
    with (output / 'host-build.log').open('w') as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    results.append(dict(argv=cmd, exit_code=rc))
    (output / 'commands.json').write_text(json.dumps(results, indent=2) + '\n')
    if rc:
        raise RuntimeError('host compile failed')
    for mode in ['disabled', 'complete', 'allocation-failure', 'missing-fence', 'incomplete']:
        cmd = [str(output / 'host-observer-test'), mode]
        completed = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (output / (mode + '.log')).write_text(completed.stdout)
        results.append(dict(argv=cmd, exit_code=completed.returncode))
        assert completed.returncode == 0, completed.stdout
        if mode == 'disabled':
            assert 'GPU_TIMELINE' not in completed.stdout
        elif mode == 'complete':
            assert '"valid":true' in completed.stdout and '"complete":true' in completed.stdout
        else:
            assert '"valid":false' in completed.stdout or '"complete":false' in completed.stdout
    (output / 'commands.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ubsan', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cpp_contracts(args.output, args.ubsan)
    with (args.output / 'python-tests.log').open('w') as log:
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(
                unittest.defaultTestLoader.loadTestsFromTestCase(LedgerTest))
    (args.output / 'result.json').write_text(json.dumps(dict(
        scope='HOST_ONLY_CONTRACTS_AND_SYNTHETIC_ACCOUNTING_NOT_GPU_VALIDATION',
        ubsan=args.ubsan,
        tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        success=result.wasSuccessful()), indent=2) + '\n')
    print(args.output / 'result.json')
    raise SystemExit(0 if result.wasSuccessful() else 1)
