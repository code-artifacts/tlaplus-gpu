import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path

from compare_gpu_semantic_layers import compare


class SemanticComparisonTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.runs = [Path(self.directory.name) / name for name in ("cpu", "host", "gpu")]
        for root, backend in zip(self.runs, (None, "CHECKED_AUTO", "CHECKED_AUTO_GPU_SEMANTIC")):
            layers = root / "layers"
            layers.mkdir(parents=True)
            (layers / "manifest.txt").write_text(
                "format=tlc-canonical-fingerprint-layer-v1\npolynomial=1234\n", encoding="ascii")
            (layers / "layer-000000.fps").write_text("0000000000000001\n", encoding="ascii")
            (layers / "layer-000001.fps").write_text("ffffffffffffffff\n0000000000000002\n", encoding="ascii")
            progress = f"GPU progress: backend={backend}, depth=2\n" if backend else ""
            (root / "run.log").write_text(progress
                + "Model checking completed. No error has been found.\n"
                + "5 states generated, 3 distinct states found, 0 states left on queue.\n"
                + "The depth of the complete state graph search is 3.\n", encoding="ascii")

    def run_comparison(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return compare(self.runs)

    def test_order_independent_three_way_equality(self):
        (self.runs[2] / "layers" / "layer-000001.fps").write_text(
            "0000000000000002\nffffffffffffffff\n", encoding="ascii")
        self.assertEqual(0, self.run_comparison())

    def test_equal_final_counts_do_not_hide_a_different_layer(self):
        (self.runs[2] / "layers" / "layer-000001.fps").write_text(
            "0000000000000003\nffffffffffffffff\n", encoding="ascii")
        self.assertEqual(1, self.run_comparison())

    def test_duplicate_is_detected_even_when_counts_match(self):
        (self.runs[2] / "layers" / "layer-000001.fps").write_text(
            "ffffffffffffffff\nffffffffffffffff\n", encoding="ascii")
        self.assertEqual(1, self.run_comparison())

    def test_fallback_is_rejected_even_with_gpu_progress(self):
        path = self.runs[2] / "run.log"
        path.write_text(path.read_text() + "GPU semantic liveness fallback: GPU workspace is unavailable\n")
        with self.assertRaisesRegex(ValueError, "fallback"):
            self.run_comparison()

    def test_layer_total_must_match_final_distinct(self):
        (self.runs[2] / "layers" / "layer-000001.fps").write_text(
            "ffffffffffffffff\n", encoding="ascii")
        with self.assertRaisesRegex(ValueError, "layer total"):
            self.run_comparison()

    def test_unified_fourth_run_is_compared_and_may_use_cpu_placement(self):
        unified = Path(self.directory.name) / "unified"
        shutil.copytree(self.runs[2], unified)
        log = unified / "run.log"
        log.write_text(log.read_text().replace("CHECKED_AUTO_GPU_SEMANTIC", "CHECKED_AUTO_UNIFIED")
                       + "GPU semantic liveness fallback: SCC capacity; CPU SCC on same graph\n")
        self.assertEqual(0, compare([self.runs[0], unified]))
        self.runs.append(unified)
        self.assertEqual(0, self.run_comparison())
        (unified / "layers" / "layer-000001.fps").write_text(
            "0000000000000003\nffffffffffffffff\n", encoding="ascii")
        self.assertEqual(1, self.run_comparison())

    def test_unified_must_not_be_a_host_run_with_matching_layers(self):
        self.runs.append(self.runs[1])
        with self.assertRaisesRegex(ValueError, "unified backend was not active"):
            self.run_comparison()


if __name__ == "__main__":
    unittest.main()
