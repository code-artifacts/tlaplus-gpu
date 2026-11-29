#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include "presort-fixture-values.cuh"

namespace candidate {
struct SortCounts {
    unsigned long long orderComparisons, fieldTokens, indicesInitialized, indicesEmitted;
};
__device__ SortCounts sortCounts;
#if CURSOR_COUNTS
#define TLC_PRESORT_COUNT(metric) (++sortCounts.metric)
#endif
#include "GPUCheckedFingerprintPresort.cuh"
}

using namespace candidate;

struct Result {
    unsigned long long fp, digest;
    FingerprintTraversalFailure status;
    Counts cursor;
    SortCounts sort;
};

__device__ Result fingerprint(const long long* heap, int root, int permutation, int mode,
        int depth, bool presort, int* workspace, int words) {
    Result result{};
#if CURSOR_COUNTS
    counts = Counts{};
    sortCounts = SortCounts{};
#endif
    const auto value = semanticHeapRef(heap, root, permutation);
    const FingerprintSortSpace space{workspace, words};
    if (mode == 0) {
        GpuSemanticFingerprintPair pair{dSemanticFpPolynomial, 0xcbf29ce484222325ULL};
        result.status = presort ? presortFingerprintValue(value, PresortPairEncoding{&pair}, space, depth)
                : (semanticValueFingerprintPair(value, &pair, depth) ? FP_TRAVERSAL_OK : FP_TRAVERSAL_VALUE);
        result.fp = pair.fp;
        result.digest = pair.digest;
    } else if (mode == 3) {
        GpuNormalized64 stream;
        result.status = presort ? presortFingerprintValue(value, PresortNormalizedEncoding{&stream}, space, depth)
                : (normalizedValue64(value, &stream, depth) ? FP_TRAVERSAL_OK : FP_TRAVERSAL_VALUE);
        result.fp = stream.finish();
    } else {
        const bool digest = mode == 2;
        result.fp = digest ? 0xcbf29ce484222325ULL : dSemanticFpPolynomial;
        result.status = presort ? presortFingerprintValue(value, PresortSingleEncoding{&result.fp, digest}, space, depth)
                : (semanticValueFingerprint(value, result.fp, depth, &result.fp, digest)
                        ? FP_TRAVERSAL_OK : FP_TRAVERSAL_VALUE);
    }
#if CURSOR_COUNTS
    result.cursor = counts;
    result.sort = sortCounts;
#endif
    return result;
}

// Compare the selected physical key/value offsets, including the retained set
// representative, independently of the final fingerprint.
__device__ void parityOrder(const long long* heap, int root, int permutation, int* scratch, int words,
        int* error) {
    *error = 1;
    const auto value = semanticHeapRef(heap, root, permutation);
    const int tag = semanticTag(value);
    if (tag != GPU_TLA_TAG_RECORD && tag != GPU_TLA_TAG_SET_ENUM && (tag != GPU_TLA_TAG_FCN_RCD
            || gpuTlaAux(heap[root]) != GPU_TLA_FCN_DOMAIN_EXPLICIT)) {
        *error = 0;
        return;
    }
    FingerprintOrder order{value, nullptr, nullptr, semanticArity(value), 2};
    auto space = FingerprintSortSpace{scratch, words};
    if (order.prepare(&space, tag) != FP_TRAVERSAL_OK) return;
    int size = semanticArity(value);
    if (tag == GPU_TLA_TAG_SET_ENUM && !semanticSetCardinality(value, 1, &size)) return;
    if (size != order.count) return;
    auto previous = semanticIntRef(0);
    int token = 0;
    for (int rank = 0; rank < size; ++rank) {
        GpuSemanticRef key, child;
        const int index = order.indices[rank];
        if (tag == GPU_TLA_TAG_SET_ENUM) {
            if (!semanticSetNext(value, rank != 0, previous, 1, &key)
                    || key.offset != fingerprintSortKey(value, index).offset) return;
        } else if (tag == GPU_TLA_TAG_RECORD) {
            if (!semanticRecordNext(value, rank != 0, token, &token, &key, &child)
                    || key.virtualString != (unsigned long long) heap[root + 1 + index]) return;
        } else if (!semanticFunctionNext(value, rank, rank != 0, previous, 1, &key, &child)
                || key.offset != fingerprintSortKey(value, index).offset || key.permutation != permutation) return;
        if (tag != GPU_TLA_TAG_SET_ENUM
                && (child.offset != heap[root + 1 + semanticArity(value) + index]
                        || child.permutation != permutation)) return;
        previous = key;
    }
    *error = 0;
}

static constexpr int fixtureWords = 256;

#ifdef __CUDACC__
__global__ void evaluate(const long long* heap, int root, int permutation, int mode, int depth,
        int* scratch, int words, bool order, Result* results, int* orderError) {
    dSemanticIdentityMode = mode == 3 ? 2 : 0;
    results[0] = fingerprint(heap, root, permutation, mode, depth, false, nullptr, 0);
    results[1] = fingerprint(heap, root, permutation, mode, depth, true, scratch, words);
    if (order) parityOrder(heap, root, permutation, scratch, words, orderError);
}

#if !CURSOR_COUNTS
__global__ void timeFingerprint(const long long* heap, int root, int mode, bool presort, int* scratch, Result* out) {
    const int lane = threadIdx.x;
    out[lane] = fingerprint(heap, root, 0, mode, 0, presort, scratch + lane * fixtureWords, fixtureWords);
}

__global__ void timeSort(const long long* heap, int root, int* scratch, Result* out) {
    const int lane = threadIdx.x;
    auto value = semanticHeapRef(heap, root, 0);
    FingerprintSortSpace space{scratch + lane * fixtureWords, fixtureWords};
    FingerprintOrder order{value, nullptr, nullptr, semanticArity(value), 2};
    const auto status = order.prepare(&space, semanticTag(value));
    out[lane].status = status;
    out[lane].fp = status == FP_TRAVERSAL_OK && order.count ? order.indices[0] : 0;
}

__global__ void identityMode(int mode) { dSemanticIdentityMode = mode; }
#endif
#endif

int main() {
    try {
        Data fixture;
        const int one = fixture.integer(1), two = fixture.integer(2);
        const int interval = fixture.container(8, {1, 2}, 0);
        const int enumeration = fixture.container(5, {two, one, one}, 3);
        fixture.add("equal-set-representatives", fixture.container(5, {interval, enumeration, interval}, 3), true, true);
        const int name = fixture.string(100);
        const int record = fixture.container(7, {100, two}, 1);
        const int function = fixture.container(6, {name, two}, 1);
        fixture.add("equal-record-function-representatives", fixture.container(5, {function, record}, 2), true, true);
        const int integerFunction = fixture.container(6, {one, two}, 1);
        const int twoFieldRecord = fixture.container(7, {100, 101, one, two}, 2);
        fixture.add("comparison-error-asymmetric", fixture.container(5, {integerFunction, twoFieldRecord}, 2), false);
        const int longTuple = fixture.container(4, {one, two}, 2);
        const int directionalRecord = fixture.container(7, {100, one}, 1);
        const int directionalFunction = fixture.container(6, {name, fixture.integer(3)}, 1);
        fixture.add("comparison-error-nonadjacent",
                fixture.container(5, {longTuple, directionalRecord, directionalFunction}, 3), false);
        fixture.add("directional-comparison-order",
                fixture.container(5, {directionalRecord, longTuple, directionalFunction}, 3), true, true);
        fixture.add("nested-capacity", fixture.container(7, {100, record}, 1), true, true);
        for (int size : {4, 8, 16}) {
            fixture.add("record" + std::to_string(size), fixture.record(size), true, true);
            fixture.add("function" + std::to_string(size), fixture.function(size), true, true);
        }
        registry();
        SETUP(candidate);
        Result answer[2];
        int orderError = 0;
        const long long* heap = fixture.heap.data();
#ifdef __CUDACC__
        const char* stackBytes = std::getenv("TLC_PRESORT_FIXTURE_STACK_BYTES");
        const int stackLimit = stackBytes ? std::stoi(stackBytes) : 98304;
        need(stackLimit > 0, "device stack limit must be positive");
        check(cudaDeviceSetLimit(cudaLimitStackSize, size_t(stackLimit)), "device stack limit");
        heap = upload(heap, fixture.heap.size());
        int *scratch, *deviceOrder;
        Result* output;
        check(cudaMalloc(&scratch, 128 * fixtureWords * sizeof(int)), "fixture workspace");
        check(cudaMalloc(&deviceOrder, sizeof(int)), "order result");
        check(cudaMalloc(&output, 128 * sizeof(Result)), "fingerprint result");
#else
        int scratch[fixtureWords];
#endif
        int cases = 0;
        for (const auto& test : fixture.cases) {
#ifdef __CUDACC__
            if (test.name == "nested-depth-error") continue;
#endif
            for (int mode = 0; mode < 4; ++mode) for (int perm = 0; perm < (mode == 3 ? 1 : 2); ++perm) {
                const bool order = test.valid && (test.order || test.name == "set-duplicates");
                const int exact = test.name == "nested-capacity" ? 4 : fixtureWords;
                for (int words : {exact, exact - 1}) {
                    if (words != exact && exact == fixtureWords) break;
#ifdef __CUDACC__
                    evaluate<<<1, 1>>>(heap, test.root, perm, mode, test.depth, scratch, words,
                            order && words == exact, output, deviceOrder);
                    check(cudaMemcpy(answer, output, sizeof(answer), cudaMemcpyDeviceToHost), "fixture fingerprints");
                    if (order && words == exact) check(cudaMemcpy(&orderError, deviceOrder, sizeof(int), cudaMemcpyDeviceToHost), "fixture order");
#else
                    dSemanticIdentityMode = mode == 3 ? 2 : 0;
                    answer[0] = fingerprint(heap, test.root, perm, mode, test.depth, false, nullptr, 0);
                    answer[1] = fingerprint(heap, test.root, perm, mode, test.depth, true, scratch, words);
                    if (order && words == exact) parityOrder(heap, test.root, perm, scratch, words, &orderError);
#endif
                    const bool fit = words == exact;
                    const auto where = test.name + " mode=" + std::to_string(mode) + " permutation=" + std::to_string(perm);
                    need((answer[0].status == FP_TRAVERSAL_OK) == test.valid, "cursor validity " + where);
                    need((answer[1].status == FP_TRAVERSAL_OK) == (test.valid && fit), "presort validity " + where);
                    if (!fit) need(answer[1].status == FP_TRAVERSAL_SPACE, "capacity error " + where);
                    if (test.name == "missing-field-token") need(answer[1].status == FP_TRAVERSAL_TOKEN, where);
                    if (test.name.find("comparison-error") == 0) need(answer[1].status == FP_TRAVERSAL_COMPARE, where);
                    if (test.name.find("duplicate-") == 0) need(answer[1].status == FP_TRAVERSAL_DUPLICATE, where);
                    if (test.valid && fit) need(answer[0].fp == answer[1].fp && answer[0].digest == answer[1].digest
                            && (!order || orderError == 0), "fingerprint or ordered entries " + where);
                    ++cases;
                    if (fit && mode == 0 && perm == 0 && test.valid
                            && (test.name.find("record") == 0 || test.name.find("function") == 0)) {
                        const auto& c = answer[0].cursor;
                        const auto& s = answer[1].sort;
                        printf("COUNTS %s cursor_slots=%llu cursor_compare=%llu cursor_tokens=%llu presort_compare=%llu presort_semantic=%llu presort_tokens=%llu initialized=%llu emitted=%llu\n",
                                test.name.c_str(), c.slots, c.compares, c.tokens, s.orderComparisons,
                                answer[1].cursor.compares, s.fieldTokens, s.indicesInitialized, s.indicesEmitted);
                    }
                }
            }
        }
#if defined(__CUDACC__) && !CURSOR_COUNTS
        cudaEvent_t begin, end;
        check(cudaEventCreate(&begin), "create start event");
        check(cudaEventCreate(&end), "create end event");
        for (const auto& test : fixture.cases) {
            if (!(test.name == "record32" || test.name == "function32" || test.name == "record16"
                    || test.name == "function16" || test.name == "record8" || test.name == "function8")) continue;
            for (int mode : {0, 3}) {
                identityMode<<<1, 1>>>(mode == 3 ? 2 : 0);
                for (int pair = -1; pair < 3; ++pair) for (int position = 0; position < 3; ++position) {
                    const int variant = pair % 2 == 0 ? position : 2 - position;
                    check(cudaEventRecord(begin), "record start");
                    for (int repeat = 0; repeat < 8; ++repeat) {
                        if (variant == 2) timeSort<<<1, 128>>>(heap, test.root, scratch, output);
                        else timeFingerprint<<<1, 128>>>(heap, test.root, mode, variant == 1, scratch, output);
                    }
                    check(cudaEventRecord(end), "record end");
                    check(cudaEventSynchronize(end), "finish timing");
                    float ms;
                    check(cudaEventElapsedTime(&ms, begin, end), "read elapsed time");
                    if (pair >= 0) printf("DEVICE %s identity=%d pair=%d phase=%s ms=%.6f\n",
                            test.name.c_str(), mode, pair, variant == 2 ? "sort-only" : variant == 1 ? "presort" : "cursor", ms);
                }
            }
        }
        check(cudaEventDestroy(begin), "release start event");
        check(cudaEventDestroy(end), "release end event");
#endif
        printf("PRESORT_FIXTURE_PASS comparisons=%d count_build=%d\n", cases, CURSOR_COUNTS);
#ifdef __CUDACC__
        check(cudaDeviceReset(), "release fixture allocations");
#endif
        return 0;
    } catch (const std::exception& error) {
        fprintf(stderr, "PRESORT_FIXTURE_FAIL %s\n", error.what());
        return 1;
    }
}
