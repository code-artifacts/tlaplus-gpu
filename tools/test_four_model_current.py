#!/usr/bin/env python3
"""Reject invalid profiler scaling and incomplete replay evidence."""
import json
from pathlib import Path
import tempfile
import unittest

from summarize_four_model_current import replay_completed, trace


class EvidenceTest(unittest.TestCase):
    def test_profiler_duration_units(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / 'trace.log'
            for unit, value in [('s', '0.125'), ('ms', '125'), ('us', '125000')]:
                path.write_text('"Start","Duration","Name"\n'
                                '"s","' + unit + '",""\n'
                                '"0","' + value + '","kernel()"\n')
                self.assertEqual(.125, trace(path)['rows'][0]['seconds'])

    def test_failed_process_never_supplies_timing(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = root / 'rows.tsv'
            path.write_text('partial earlier-layer output\n')
            (root / 'result.json').write_text(json.dumps({'exit_code': 1}))
            (root / 'run.log').write_text('REPLAY_PASS samples=512\n')
            self.assertFalse(replay_completed(path))

    def test_success_requires_completion_marker(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = root / 'rows.tsv'
            (root / 'result.json').write_text(json.dumps({'exit_code': 0}))
            (root / 'run.log').write_text('REPLAY depth=1\n')
            self.assertFalse(replay_completed(path))
            (root / 'run.log').write_text('REPLAY_PASS samples=512 layers=1\n')
            self.assertTrue(replay_completed(path))


if __name__ == '__main__':
    unittest.main()
