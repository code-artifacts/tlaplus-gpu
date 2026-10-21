"""Run the actual safety canonicalization code as C++ with CUDA atomics stubbed."""
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUFiniteSafetyTla.cu"


class CanonicalTest(unittest.TestCase):
    def test_dual_fingerprint_order_cache_and_segment_reset(self):
        source = SOURCE.read_text()
        constants = "\n".join(re.findall(r"static const (?:int|unsigned int) (?:GPU_TLA_TAG_\w+|GPU_TLA_FCN_DOMAIN_\w+|GPU_SAFETY_SET_NORMALIZED) = [^;]+;", source))
        code = r'''
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
#include "GpuFiniteSafetyComputePlan.h"
#define __device__
#define __noinline__
#define __forceinline__ inline
using std::min;
static bool dSafetyProfile = false, dSafetyCanonicalPipeline = false;
static unsigned long long dSafetyCacheStats[2], dSafetyEnumComparisons;
struct GpuSafetySampleTimer { explicit GpuSafetySampleTimer(int) {} };
static int gpuSafetyOrderSampleStage() { return -1; }
template<typename T, typename U> T atomicAdd(T* p, U n) { T old = *p; *p += n; return old; }
template<typename T> T atomicCAS(T* p, T old, T n) { T prior = *p; if (prior == old) *p = n; return prior; }
template<typename T> T atomicExch(T* p, T n) { T prior = *p; *p = n; return prior; }
static void __threadfence() {}
static unsigned long long gpuTlaMix64(unsigned long long x) { return x * 0x9e3779b97f4a7c15ULL; }
static int gpuTlaTag(long long h) { return (int) (h & 255); }
static int gpuTlaArity(long long h) { return (int) ((h >> 8) & 0xffffff); }
static unsigned int gpuTlaAux(long long h) { return (unsigned int) ((unsigned long long) h >> 32); }
static int gpuTlaSignedAux(long long h) { return (int) gpuTlaAux(h); }
static long long header(int tag, int n, unsigned int aux = 0) { return tag | ((long long)n << 8) | ((long long)aux << 32); }
static constexpr int GPU_SAFETY_ORDER_SLOTS = 4096, GPU_SAFETY_ORDER_INDICES = 1048576;
struct GpuSafetyLargeOrder { int ready, offset, permutation, tag, depth, start, count; };
static GpuSafetyLargeOrder* dSafetyLargeOrders;
static int *dSafetyOrderIndices, *dSafetyOrderTop;
static const long long* dSafetyMemoHeap;
static int dSemanticEnabled = 1, dSemanticStringCount = 4, dSemanticModelCount = 2, dSemanticPermutationCount = 2;
static unsigned long long dSemanticFpPolynomial = 0x911498ae0e66bad6ULL, cSemanticFpTable[256];
static unsigned long long stringIds[] = {1, 2, 3, 4}, modelStrings[] = {1, 2};
static int stringTokens[] = {1, 2, 3, 4}, stringOffsets[] = {0, 1, 2, 4, 5}, modelTypes[] = {0, 0}, permutations[] = {0, 1, 1, 0};
static unsigned short characters[] = {'a', 'b', 0x4e2d, 0x6587, 'z'};
static auto* dSemanticStringIds = stringIds; static auto* dSemanticStringTokens = stringTokens;
static auto* dSemanticStringOffsets = stringOffsets; static auto* dSemanticStringChars = characters;
static auto* dSemanticModelStrings = modelStrings; static auto* dSemanticModelTypes = modelTypes;
static auto* dSemanticPermutationMap = permutations;
'''
        code += constants + "\n"
        start = source.index("struct GpuSemanticCache {")
        end = source.index("static const int GPU_TLA_IR_LOAD_CONST", start)
        code += source[start:end]
        code += r'''
int main() {
    std::vector<long long> heap;
    auto integer = [&](int value) { int offset = heap.size(); heap.push_back(header(GPU_TLA_TAG_INT, 0, (unsigned int)value)); return offset; };
    auto set = [&](std::vector<int> values) { int offset = heap.size(); heap.push_back(header(GPU_TLA_TAG_SET_ENUM, values.size())); for (int v : values) heap.push_back(v); return offset; };
    auto container = [&](int tag, const std::vector<int>& keys, const std::vector<int>& values) {
        int offset = heap.size(); heap.push_back(header(tag, values.size()));
        if (tag != GPU_TLA_TAG_TUPLE) for (int v : keys) heap.push_back(v);
        for (int v : values) heap.push_back(v); return offset;
    };
    std::vector<int> integers;
    for (int i = -16; i < 32; i++) integers.push_back(integer(i));
    int string = heap.size(); heap.insert(heap.end(), {header(GPU_TLA_TAG_STRING, 0), 3});
    int model = heap.size(); heap.insert(heap.end(), {header(GPU_TLA_TAG_MODEL, 0), 0, 0});
    int interval = heap.size(); heap.insert(heap.end(), {header(GPU_TLA_TAG_INTERVAL, 0), -3, 5});
    int empty = set({});
    std::vector<long long> roots = {string, model, interval, empty};
    std::mt19937 random(17);
    for (int n : {1, 16, 17, 32, 48}) {
        std::vector<int> keys(integers.begin(), integers.begin() + n);
        std::shuffle(keys.begin(), keys.end(), random);
        std::vector<int> repeated = keys; repeated.insert(repeated.end(), keys.begin(), keys.end());
        roots.push_back(set(repeated));
        roots.push_back(container(GPU_TLA_TAG_FCN_RCD, keys, std::vector<int>(n, model)));
    }
    int record = container(GPU_TLA_TAG_RECORD, {4, 1, 3}, {(int) roots.back(), string, interval});
    roots.push_back(container(GPU_TLA_TAG_TUPLE, {}, {record, model, string, set({integers[0], integers[1]})}));
    GpuSafetyLargeOrder entries[GPU_SAFETY_ORDER_SLOTS] = {};
    std::vector<int> indices(GPU_SAFETY_ORDER_INDICES); int top = 0;
    dSafetyOrderIndices = indices.data(); dSafetyOrderTop = &top; dSafetyMemoHeap = heap.data();
    for (int i = 0; i < 256; i++) cSemanticFpTable[i] = gpuTlaMix64(i);
    for (long long root : roots) {
        unsigned long long expected = 0, expectedDigest = 0;
        dSafetyLargeOrders = nullptr; dSafetyCanonicalPipeline = false;
        if (!semanticCanonicalFingerprint(heap.data(), &root, 1, &expected, &expectedDigest)) {
            std::fprintf(stderr, "Reference rejected root=%lld tag=%d\n", root, gpuTlaTag(heap[root])); std::abort();
        }
        dSafetyCanonicalPipeline = true; dSafetyLargeOrders = entries;
        for (int repeat = 0; repeat < 3; repeat++) {
            unsigned long long actual = 0, digest = 0;
            assert(semanticCanonicalFingerprint(heap.data(), &root, 1, &actual, &digest));
            assert(actual == expected && digest == expectedDigest);
        }
    }
    assert(top > 0 && top <= GPU_SAFETY_ORDER_INDICES);
    // The same offsets in a new segment must observe the new values.
    std::fill(entries, entries + GPU_SAFETY_ORDER_SLOTS, GpuSafetyLargeOrder{}); top = 0;
    heap[integers[0]] = header(GPU_TLA_TAG_INT, 0, 77);
    for (long long root : roots) {
        unsigned long long a, b, c, d;
        dSafetyLargeOrders = nullptr; dSafetyCanonicalPipeline = false;
        assert(semanticCanonicalFingerprint(heap.data(), &root, 1, &a, &b));
        dSafetyLargeOrders = entries; dSafetyCanonicalPipeline = true;
        assert(semanticCanonicalFingerprint(heap.data(), &root, 1, &c, &d)); assert(a == c && b == d);
    }
    std::fill(entries, entries + GPU_SAFETY_ORDER_SLOTS, GpuSafetyLargeOrder{}); top = GPU_SAFETY_ORDER_INDICES;
    unsigned long long a, b;
    assert(semanticCanonicalFingerprint(heap.data(), roots.data() + 5, 1, &a, &b));
    assert(top == GPU_SAFETY_ORDER_INDICES); // Exhaustion falls back without allocator overflow.
    std::puts("Canonical: dual hashes, Unicode, symmetry, dedup, large functions, bounded indices and segment reset passed");
}
'''
        with tempfile.TemporaryDirectory(prefix="tlc-safety-canonical-") as directory:
            root = Path(directory)
            (root / "canonical.cpp").write_text(code)
            subprocess.run(["g++", "-std=c++17", "-O2", "-I" + str(SOURCE.parent), str(root / "canonical.cpp"), "-o", str(root / "canonical")], check=True)
            subprocess.run([str(root / "canonical")], check=True)


if __name__ == "__main__":
    unittest.main()
