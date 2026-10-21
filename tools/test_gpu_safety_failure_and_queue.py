import json
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from inspect_gpu_safety_failure import HEADER, RECORD, inspect
from test_gpu_safety_native_actions import SOURCE, function


class FailureAndQueueTest(unittest.TestCase):
    def test_actual_failure_capture_uses_entry_bindings_and_first_writer(self):
        source = SOURCE.read_text()
        code = r'''
#include <cassert>
#include <algorithm>
#include "GpuFiniteSafetyFailure.h"
#include "GpuFiniteSafetyComputePlan.h"
#define __device__
#define __noinline__
using std::min;
struct Dim { int x; }; static Dim blockIdx{0}, blockDim{1}, threadIdx{0};
static gpu_safety_failure::Context* dSafetyFailureContexts;
static gpu_safety_failure::Record* dSafetyFailureRecord;
template<typename T, typename U> T atomicAdd(T* p, U n) { T old = *p; *p += n; return old; }
template<typename T> T atomicCAS(T* p, T old, T n) { T prior = *p; if (prior == old) *p = n; return prior; }
template<typename T> T atomicExch(T* p, T n) { T prior = *p; *p = n; return prior; }
static void __threadfence() {}
static constexpr int GPU_TLA_IR_STATUS_OK = 0;
static int gpuTlaEvalExprRefImpl(const long long*, const long long*, const long long*, int,
    long long*, const long long*, const long long*, int, long long* locals, int,
    long long*, long long*, int*, int, bool) { locals[0] = 999; return 9; }
'''
        for marker in ("__device__ void gpuSafetyFailureContext(", "__device__ void gpuSafetyFailureOperation(",
                       "__device__ __noinline__ void gpuSafetyCaptureFailure(", "__device__ __noinline__ int gpuSafetyEvalCapture("):
            code += function(source, marker) + "\n"
        code += r'''
int main() {
    static_assert(sizeof(gpu_safety_failure::Header) == 48);
    static_assert(sizeof(gpu_safety_failure::Record) == 3632);
    gpu_safety_failure::Context context; gpu_safety_failure::Record record{};
    dSafetyFailureContexts = &context; dSafetyFailureRecord = &record;
    gpuSafetyFailureContext(17, 25); gpuSafetyFailureOperation(3, 42, 7);
    long long current[] = {1}, next[] = {2}, locals[] = {12}, offset = -1, boolean = 0; int top = 64;
    assert(gpuSafetyEvalCapture(nullptr, nullptr, nullptr, 10, nullptr, current, next,
        1, locals, 1, &offset, &boolean, &top, 128, false) == 9);
    assert(record.claim == 1 && record.source == 17 && record.branch == 25 && record.expression == 10);
    assert(record.irStatus == 9 && record.bindings[0] == 12 && locals[0] == 999 && record.next[0] == 2);
    assert(record.domain == 42 && record.choice == 7 && record.entryHeapTop == 64);
    gpuSafetyFailureContext(18, 40);
    gpuSafetyCaptureFailure(11, 3, 1, current, next, 1, locals, 1, 90);
    assert(record.branch == 25 && record.irStatus == 9); // Later errors cannot replace the first record.
}
'''
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "failure.cpp").write_text(code)
            subprocess.run(["g++", "-std=c++17", "-O2", "-I" + str(SOURCE.parent), str(root / "failure.cpp"), "-o", str(root / "failure")], check=True)
            subprocess.run([str(root / "failure")], check=True)

    def test_failure_file_keeps_source_graph_bindings_and_original_error(self):
        fields = [1, 2, 25, 7, 0, 9, 0, 3, 4, 1, 2, 1]
        current = [0] + [-1] * 127
        next_roots = [0] + [-1] * 127
        bindings = [0, -1] + [-1] * 62
        payload = HEADER.pack(0x544C435341464531, 2, RECORD.size, 1, 4, 1, 100)
        payload += RECORD.pack(*(fields + current + next_roots + bindings + current))
        payload += struct.pack("<7q", 2 | (19 << 32), 1, 0, 17, 0, 0, 4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "failure.bin"
            path.write_bytes(payload)
            report = inspect(path)
            self.assertEqual((report["source"], report["branch"], report["ir_status"]), (102, 25, 9))
            self.assertEqual(report["enum_bindings"], [0, -1])
            self.assertEqual(report["source_objects"][0]["aux"], 19)
            self.assertEqual(report["ir"], [[1, 0], [17, 0]])
            json.dumps(report)
            path.write_bytes(payload[:-1])
            with self.assertRaises(ValueError):
                inspect(path)

    def test_actual_queue_checks_all_candidates_before_dedup(self):
        source = SOURCE.read_text()
        code = r'''
#include <cassert>
#include <set>
#include <cstdio>
#include "GpuFiniteSafetyComputePlan.h"
#define __device__
#define __global__
using std::min;
struct Dim { int x; }; static Dim blockIdx{0}, blockDim{1}, threadIdx{0}, gridDim{1};
static constexpr int GPU_SAFETY_CHECK_CAPACITY = 4;
static const int GPU_TLA_SUCC_STATUS_OK = 0, GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED = 1, GPU_TLA_SUCC_STATUS_BAD_PROGRAM = 2;
struct GpuSafetyCheckCandidate { int source, branch, roots[16]; };
static GpuSafetyCheckCandidate* dSafetyCheckCandidates; static int* dSafetyCheckCount;
template<typename T, typename U> T atomicAdd(T* p, U n) { T old = *p; *p += n; return old; }
template<typename T> T atomicCAS(T* p, T old, T n) { T prior = *p; if (prior == old) *p = n; return prior; }
template<typename T> T atomicExch(T* p, T n) { T prior = *p; *p = n; return prior; }
inline void gpuSafetyFailureContext(int, int) {}
inline void gpuSafetySampleAdd(int) {}
struct GpuSafetyActionSample { GpuSafetyActionSample(int, int, bool, int) {} };
struct GpuCheckedEdgeControl { int sourceCapacity; int* sourceSuccessorCounts; };
static int evaluations, insertions;
static bool genericCheckedEvaluateSemanticInvariants(const long long*, const long long*, const long long*,
        long long*, const long long* next, int, int, int*, int, GpuCheckedEdgeControl*, int* status) {
    evaluations++; if (next[0] < 0) { *status = 10; return false; } return true;
}
static int genericCheckedStageExplicitEdge(const long long*, int, const long long*, int,
        const long long*, const long long*, const long long*, long long*, const long long*,
        const long long*, int, int, int*, int, unsigned long long*, int, int*, int*, GpuCheckedEdgeControl*, bool* inserted) {
    *inserted = true; return 1;
}
static bool checkedStateFingerprint(const long long*, const long long* next, int,
        unsigned long long* fp, unsigned long long* digest) { *fp = next[0]; *digest = 0; return true; }
static std::set<unsigned long long> visited;
static int checkedFindOrInsertFingerprint(unsigned long long*, int, long fp,
        unsigned long long, int*, bool* inserted) { insertions++; *inserted = visited.insert(fp).second; return 1; }
'''
        code += "template<bool Deferred>\n" + function(source, "__device__ int gpuSafetySubmitCandidate(") + "\n"
        code += function(source, "__global__ void gpuSafetyCheckInvariantsKernel(") + "\n"
        code += function(source, "__global__ void gpuSafetyConsumeChecksKernel(") + r'''
int main() {
    GpuSafetyCheckCandidate candidates[4] = {}; int count = 0, status = 0, overflow = 0;
    dSafetyCheckCandidates = candidates; dSafetyCheckCount = &count;
    long long current[] = {0}, next[] = {11}; bool inserted = false;
    auto submit = [&]() { return gpuSafetySubmitCandidate<true>(nullptr, 0, nullptr, 0,
        nullptr, nullptr, nullptr, nullptr, current, next, 1, 0, nullptr, 0,
        nullptr, 0, &overflow, &status, nullptr, &inserted, 10); };
    assert(submit() == 0 && !inserted); assert(submit() == 0);
    next[0] = 12; assert(submit() == 0); assert(insertions == 0);
    int successors[] = {0}; GpuCheckedEdgeControl control{1, successors};
    gpuSafetyCheckInvariantsKernel(nullptr, nullptr, nullptr, nullptr, 1, nullptr, 0, &status, &control);
    assert(evaluations == 3 && successors[0] == 3 && insertions == 0);
    int roots[4], accepted[4], acceptedCount = 0, states = 0;
    gpuSafetyConsumeChecksKernel(nullptr, 1, nullptr, 0, &overflow, &status, roots, accepted, &acceptedCount, &states, 4);
    assert(insertions == 3 && acceptedCount == 2 && states == 2);
    assert(roots[0] == 11 && roots[1] == 12 && successors[0] == 3);
    count = 0; next[0] = -1; assert(submit() == 0);
    gpuSafetyCheckInvariantsKernel(nullptr, nullptr, nullptr, nullptr, 1, nullptr, 0, &status, &control);
    assert(status == 10);
    gpuSafetyConsumeChecksKernel(nullptr, 1, nullptr, 0, &overflow, &status, roots, accepted, &acceptedCount, &states, 4);
    assert(insertions == 3); // A failed invariant cannot pass through to visited.
    count = 0; status = 0; next[0] = 13;
    for (int i = 0; i < 4; i++) assert(submit() == 0);
    assert(submit() < 0 && status == 1 && insertions == 3);
    std::puts("Split queue: full checks, pre-dedup successor counts, immutable roots, errors and bounded overflow passed");
}
'''
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "queue.cpp").write_text(code)
            subprocess.run(["g++", "-std=c++17", "-O2", "-I" + str(SOURCE.parent), str(root / "queue.cpp"), "-o", str(root / "queue")], check=True)
            subprocess.run([str(root / "queue")], check=True)


if __name__ == "__main__":
    unittest.main()
