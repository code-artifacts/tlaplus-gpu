import argparse
import tempfile
import unittest
from pathlib import Path

from benchmark_gpu_unified import BASELINE, MODES, command, parse_log, summarize


SUCCESS = ("Model checking completed. No error has been found.\n"
           "100 states generated, 30 distinct states found, 0 states left on queue.\n"
           "The depth of the complete state graph search is 4.\nFinished in 1s\n")


class BenchmarkTest(unittest.TestCase):
    def test_interruption_and_wrong_backend_cannot_be_reported_as_success(self):
        self.assertEqual("failed", parse_log(SUCCESS, "cpu", 130)["status"])
        self.assertEqual("failed", parse_log(SUCCESS.replace("Finished in 1s", ""), "cpu", 0)["status"])
        self.assertEqual("wrong-backend", parse_log(SUCCESS, "gpu", 0)["status"])
        self.assertEqual("wrong-backend", parse_log(
            "GPU progress: backend=CHECKED_AUTO, depth=4\n" + SUCCESS, "unified", 0)["status"])

    def test_complete_unified_result_includes_its_actual_liveness_time(self):
        result = parse_log("GPU progress: backend=CHECKED_AUTO_UNIFIED, depth=4\n"
                           "GPU CSR direct liveness: vertices=30, seconds=0.25\n" + SUCCESS, "unified", 0)
        self.assertEqual("completed", result["status"])
        self.assertEqual(0.25, result["liveness_seconds"])
        self.assertEqual(30, result["distinct"])

    def test_rmi_socket_failure_is_an_environment_blocker_not_a_cpu_sample(self):
        result = parse_log("java.net.SocketException: Operation not permitted\nFinished in 1s\n", "cpu", 255)
        self.assertEqual("environment-blocked", result["status"])

    def test_benchmarks_use_frozen_artifacts_and_the_same_model_and_tlc_settings(self):
        args = argparse.Namespace(old_root=BASELINE / "old", before_root=BASELINE / "unified-before",
                                  java=Path("/usr/local/jdk/jdk-12/bin/java"), resources="original",
                                  timings=False, validate_layers=False)
        commands = [command(args, "KVStore", mode, Path("/tmp/bench") / mode) for mode in MODES]
        for argv in commands:
            self.assertEqual("1", argv[argv.index("-workers") + 1])
            self.assertEqual("-4330492216481199137", argv[argv.index("-seed") + 1])
            self.assertTrue(argv[argv.index("-config") + 1].endswith("MCKVsnap.cfg"))
            self.assertTrue(argv[-1].endswith("MCKVsnap.tla"))
            self.assertFalse(any("validation.dump" in part for part in argv))
        self.assertEqual(commands[0][commands[0].index("-jar") + 1],
                         commands[-1][commands[-1].index("-jar") + 1])
        self.assertNotEqual(commands[1][commands[1].index("-jar") + 1],
                            commands[-1][commands[-1].index("-jar") + 1])
        resources = lambda argv: {part for part in argv if part.startswith("-Dtlc.gpu.generic.")
                                  and "execution" not in part}
        self.assertEqual(resources(commands[1]), resources(commands[-1]))

    def test_failed_runs_are_excluded_from_median_and_count_mismatches_are_visible(self):
        with tempfile.TemporaryDirectory() as directory:
            records = [dict(model="Dijkstra", mode="cpu", status="completed", wall_seconds=10,
                            generated=100, distinct=30, depth=4),
                       dict(model="Dijkstra", mode="cpu", status="timeout", wall_seconds=600),
                       dict(model="Dijkstra", mode="unified", status="completed", wall_seconds=1,
                            generated=100, distinct=29, depth=4)]
            summarize(records, Path(directory))
            self.assertIn("10.000", (Path(directory) / "summary.tsv").read_text())
            self.assertIn('"same_final_counts": false', (Path(directory) / "agreement.json").read_text())


if __name__ == "__main__":
    unittest.main()
