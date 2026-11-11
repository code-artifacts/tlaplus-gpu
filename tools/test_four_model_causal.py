#!/usr/bin/env python3
import csv
import json
from pathlib import Path
import tempfile
import unittest

from run_four_model_causal import dist, factor_rows


class CausalEvidenceTest(unittest.TestCase):
    def test_nearest_rank_p95_includes_short_tail(self):
        self.assertEqual(1, dist([1]*19+[10])['p95'])
        self.assertEqual(10, dist([1]*18+[10, 10])['p95'])
        self.assertEqual(4, dist([1, 2, 3, 4])['p95'])

    def fixture(self, root):
        rows = []
        for repeat in range(4):
            for mode in ('pair', 'fp_only'):
                for index in range(512):
                    rows.append(dict(depth=1, repeat=repeat, mode=mode, index=index,
                                     id=str(index), fp='abc', digest='def' if mode == 'pair' else '0',
                                     cpu_fp='123', cpu_equal='0', event_ms='1'))
        self.write(root, rows)
        (root/'result.json').write_text(json.dumps(dict(exit_code=65)))
        (root/'run.log').write_text('FACTOR_COMPLETE outputs=4096 native_repeat_parity=PASS '
                                    'tlc_fp64_compat=FAIL mismatches=4096 no_bfs=true\n')
        return rows

    def write(self, root, rows):
        with (root/'rows.tsv').open('w') as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]), delimiter='\t')
            writer.writeheader(); writer.writerows(rows)

    def test_compatibility_failure_is_retained(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); self.fixture(root)
            self.assertEqual(4096, len(factor_rows(root)[0]))
            (root/'result.json').write_text(json.dumps(dict(exit_code=0)))
            with self.assertRaisesRegex(ValueError, 'failure exit'):
                factor_rows(root)

    def test_partial_and_duplicate_output_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); rows = self.fixture(root)
            self.write(root, rows[:-1])
            with self.assertRaises(ValueError):
                factor_rows(root)
            rows[-1] = dict(rows[-2]); self.write(root, rows)
            with self.assertRaisesRegex(ValueError, 'duplicate index'):
                factor_rows(root)

    def test_changed_candidate_or_digest_rejected(self):
        for key in ('id', 'fp', 'digest'):
            with tempfile.TemporaryDirectory() as name:
                root = Path(name); rows = self.fixture(root)
                rows[1024][key] = 'changed'; self.write(root, rows)
                with self.assertRaises(ValueError):
                    factor_rows(root)


if __name__ == '__main__':
    unittest.main()
