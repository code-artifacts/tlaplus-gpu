import argparse
import contextlib
import io
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from gpu_checked_acceptance import compare, command, read_layers, outcome, summary, write_json


class AcceptanceTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_all_switch_combinations_are_explicit(self):
        for backend, expected in (("safety-baseline", ("0", "0")), ("safety-hot", ("1", "0")),
                                  ("safety-tasks", ("0", "1")), ("safety-optimized", ("1", "1"))):
            args = argparse.Namespace(backend=backend, kind="verify", profile=False, device="1",
                java="java", java_option=[], config=self.root / "MC.cfg", model=self.root / "MC.tla")
            cmd, env = command(args, self.root)
            self.assertEqual(expected, (env["TLC_GPU_SAFETY_HOT_IR"], env["TLC_GPU_SAFETY_ACTION_TASKS"]))
            self.assertNotIn("-deadlock", cmd)
            self.assertIn("-fp", cmd)
            self.assertIn("-Dtlc.gpu.checked.safety.frontier.native=false", cmd)

    def test_compute_baselines_clear_inherited_actions_and_require_measured_ids(self):
        with patch.dict(os.environ, {"TLC_GPU_SAFETY_COMPUTE_MODE": "prepared",
                "TLC_GPU_SAFETY_PREPARED_ACTIONS": "17", "TLC_GPU_SAFETY_SAMPLE_EVERY": "0"}):
            for backend in ("cpu", "host", "safety-baseline", "safety-compute-baseline"):
                args = argparse.Namespace(backend=backend, kind="verify", profile=False, device="1",
                    java="java", java_option=[], config=self.root / "MC.cfg", model=self.root / "MC.tla")
                _, env = command(args, self.root)
                self.assertEqual("off", env["TLC_GPU_SAFETY_COMPUTE_MODE"])
                self.assertNotIn("TLC_GPU_SAFETY_PREPARED_ACTIONS", env)
                self.assertNotIn("TLC_GPU_SAFETY_SAMPLE_EVERY", env)
                for key in ("FAILURE_CAPTURE", "IR_MAP", "CANONICAL_PIPELINE", "SPLIT_CHECKS"):
                    self.assertEqual("0", env["TLC_GPU_SAFETY_" + key])
            args.backend = "safety-prepared"
            with self.assertRaises(ValueError):
                command(args, self.root)
            args.prepared_actions = "3,1,3"
            args.sample_every = 0
            _, env = command(args, self.root)
            self.assertEqual("prepared", env["TLC_GPU_SAFETY_COMPUTE_MODE"])
            self.assertEqual("1,3", env["TLC_GPU_SAFETY_PREPARED_ACTIONS"])
            self.assertEqual("0", env["TLC_GPU_SAFETY_SAMPLE_EVERY"])
            self.assertEqual("1", env["TLC_GPU_SAFETY_CANONICAL_PIPELINE"])
            self.assertEqual("1", env["TLC_GPU_SAFETY_SPLIT_CHECKS"])

    def test_arbitrary_runtime_exception_is_not_a_semantic_pass(self):
        self.assertEqual("failed", outcome("The exception was a java.lang.RuntimeException\n"))
        self.assertEqual("invariant", outcome("Error: Invariant Inv is violated.\n"))
        self.assertEqual("deadlock", outcome("Error: Deadlock reached.\n"))
        self.assertEqual("liveness", outcome("Error: Temporal properties were violated.\n"))

    def test_typeplan_does_not_contaminate_baselines(self):
        with patch.dict(os.environ, {"TLC_GPU_SAFETY_INVARIANT_PLAN": "1",
                                     "TLC_GPU_SAFETY_NEXT_MEMO": "1",
                                     "TLC_GPU_SAFETY_SEGMENT_REPORT": "1"}):
            for backend in ("cpu", "host", "safety-baseline", "safety-optimized", "safety-typeplan", "safety-nextmemo", "safety-memo"):
                args = argparse.Namespace(backend=backend, kind="verify", profile=False, device="1",
                    java="java", java_option=[], config=self.root / "MC.cfg", model=self.root / "MC.tla")
                _, env = command(args, self.root)
                self.assertEqual("1" if backend in ("safety-typeplan", "safety-memo") else "0",
                                 env["TLC_GPU_SAFETY_INVARIANT_PLAN"])
                self.assertEqual("1" if backend in ("safety-nextmemo", "safety-memo") else "0",
                                 env["TLC_GPU_SAFETY_NEXT_MEMO"])
                self.assertEqual("0", env["TLC_GPU_SAFETY_SEGMENT_REPORT"])

    def test_action_optimizations_are_isolated_and_incremental(self):
        switches = ("ACTION_DOMAINS", "ACTION_GROUPED", "COLLECTION_IR", "CANDIDATE_LANES")
        with patch.dict(os.environ, {"TLC_GPU_SAFETY_" + key: "4" for key in switches}):
            for backend, expected in (("cpu", ("0", "0", "0", "1")),
                    ("host", ("0", "0", "0", "1")), ("safety-memo", ("0", "0", "0", "1")),
                    ("safety-action-domains", ("1", "0", "0", "1")),
                    ("safety-action-grouped", ("1", "1", "0", "1")),
                    ("safety-collections", ("1", "1", "1", "1")),
                    ("safety-candidates", ("1", "1", "1", "4"))):
                args = argparse.Namespace(backend=backend, kind="verify", profile=False, device="1",
                    java="java", java_option=[], config=self.root / "MC.cfg", model=self.root / "MC.tla")
                _, env = command(args, self.root)
                self.assertEqual(expected, tuple(env["TLC_GPU_SAFETY_" + key] for key in switches))

    def test_pipeline_flags_do_not_contaminate_controls(self):
        switches = ("LAYER_PROGRESS", "FILTER_INDEX", "SELECTIVE_CANDIDATES", "PINNED_PAGE_POOL", "CACHE_ADAPTIVE")
        with patch.dict(os.environ, {"TLC_GPU_SAFETY_" + key: "1" for key in switches}):
            for backend in ("cpu", "host", "safety-baseline", "safety-candidates", "safety-pipeline"):
                args = argparse.Namespace(backend=backend, kind="verify", profile=False, device="1",
                    java="java", java_option=[], config=self.root / "MC.cfg", model=self.root / "MC.tla")
                _, env = command(args, self.root)
                self.assertEqual("0", env["TLC_GPU_SAFETY_LAYER_PROGRESS"])
                for key in switches[1:]:
                    self.assertEqual("1" if backend == "safety-pipeline" else "0", env["TLC_GPU_SAFETY_" + key])

    def runs(self):
        runs = []
        for backend in ("cpu", "host", "safety-optimized"):
            root = self.root / backend
            (root / "layers").mkdir(parents=True)
            write_json(root / "baseline.json", {"sources": {}, "specifications": {}, "config_sha256": "cfg",
                "model_sha256": "model", "artifacts": {"jar": "abc"}, "fp": 80, "seed": 7})
            write_json(root / "run.json", {"backend": backend, "executed": True, "validation": "PASS",
                "kind": "verify", "outcome": "success", "totals": [5, 3, 0], "depth": 2})
            (root / "layers/manifest.txt").write_text("format=tlc-canonical-fingerprint-layer-v1\npolynomial=abc\n")
            (root / "layers/layer-000000.fps").write_text("0000000000000001\n")
            (root / "layers/layer-000001.fps").write_text("0000000000000002\n0000000000000003\n")
            runs.append(root)
        return runs

    def compare(self, runs):
        with contextlib.redirect_stdout(io.StringIO()):
            return compare(argparse.Namespace(runs=runs, report=self.root / "comparison.json"))

    def test_matching_fingerprints_do_not_claim_full_equivalence(self):
        self.assertEqual(0, self.compare(self.runs()))
        report = (self.root / "comparison.json").read_text()
        self.assertIn("PASS_FINGERPRINTS", report)
        self.assertIn('"full_state_equivalence": "NOT_ESTABLISHED"', report)

    def test_matching_totals_cannot_hide_layer_difference(self):
        runs = self.runs()
        (runs[2] / "layers/layer-000001.fps").write_text("0000000000000002\n0000000000000004\n")
        self.assertEqual(1, self.compare(runs))

    def test_duplicate_and_missing_layers_are_detected(self):
        runs = self.runs()
        (runs[2] / "layers/layer-000001.fps").write_text("0000000000000002\n0000000000000002\n")
        self.assertEqual(1, self.compare(runs))
        (runs[2] / "layers/layer-000000.fps").unlink()
        with self.assertRaises(ValueError):
            read_layers(runs[2])

    def test_unexecuted_plan_is_not_verification(self):
        runs = self.runs()
        write_json(runs[2] / "run.json", {"executed": False})
        with self.assertRaises(ValueError):
            self.compare(runs)

    def test_fallback_is_recorded(self):
        self.assertTrue(summary("GPU finite safety backend fallback before BFS: unsupported")['fallback'])


if __name__ == "__main__":
    unittest.main()
