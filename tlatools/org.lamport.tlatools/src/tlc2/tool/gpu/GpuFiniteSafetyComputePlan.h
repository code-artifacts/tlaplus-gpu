#ifndef GPU_FINITE_SAFETY_COMPUTE_PLAN_H
#define GPU_FINITE_SAFETY_COMPUTE_PLAN_H
#include <algorithm>
#include <climits>
#include <cstdint>
#include <vector>

#if defined(__CUDACC__)
#define SAFETY_COMPUTE_HD __host__ __device__
#else
#define SAFETY_COMPUTE_HD
#endif
namespace gpu_safety_compute {
static constexpr int MaxVars = 16, DescriptorCapacity = 32768, MaxTasks = 1 << 20;
static constexpr int CandidateChunk = 64, SampleThreads = 1 << 20;
enum Stage { Domain, Candidate, Invariant, Canonical, Visited,
             Preparation, Filter, Guard, Update, Permutation, Ordering, Fingerprint, Stages };
static constexpr const char* StageNames[] = {"domain", "candidate", "invariant", "canonical", "visited",
    "preparation", "filter", "guard", "update", "permutation", "ordering", "fingerprint"};
enum Metric { Sources, Tasks, Enumerations, Candidates, Valid, Accepted, AllocatedWords,
              CacheHits, CacheMisses, CacheProbes, DomainComparisons, Probes, ProbeMax, Metrics };
struct Counters { unsigned long long metric[Metrics] = {}, cycles[Stages] = {}; };
inline unsigned long long canonicalCycles(const Counters& c) {
    return c.cycles[Canonical] + c.cycles[Permutation] + c.cycles[Ordering] + c.cycles[Fingerprint];
}
inline unsigned long long candidateCycles(const Counters& c) {
    return c.cycles[Candidate] + c.cycles[Preparation] + c.cycles[Filter] + c.cycles[Guard] + c.cycles[Update];
}
struct Sample { Counters counts; unsigned long long started; int active, stage, branch; };
struct Prepared {
    int source, branch, resume, domain, size;
    int chunk = CandidateChunk;
    int checkedGuard = -1;
    long long next[MaxVars], locals[64];
};
struct ReadPath { int opcode = 0, argument = 0, depth = 0; long long fields[4] = {}; };
struct Equality { bool enabled = false, negate = false; int comparison = 4; ReadPath left, right; };
// These read-only patterns require neither an operand stack nor persistent values.
inline Equality equality(const long long* code, int words, int vars, int heapWords) {
    Equality result;
    if (words < 8 || words % 2) return result;
    int pc = 0;
    for (auto* path : {&result.left, &result.right}) {
        if (pc + 1 >= words) return Equality{};
        const int op = (int) code[pc]; const long long arg = code[pc + 1];
        if ((op != 1 && op != 2 && op != 3 && op != 41) || arg < 0
                || arg >= (op == 1 ? heapWords : op == 41 ? 64 : vars)) return Equality{};
        path->opcode = op; path->argument = (int) arg; pc += 2;
        while (pc + 1 < words && code[pc] == 36) {
            if (path->depth == 4) return Equality{};
            path->fields[path->depth++] = code[pc + 1]; pc += 2;
        }
    }
    if (pc + 4 != words || (code[pc] != 4 && code[pc] != 10 && (code[pc] < 21 || code[pc] > 24)) || code[pc + 2] != 17) return Equality{};
    result.enabled = true; result.negate = code[pc] == 10; result.comparison = (int) code[pc];
    return result;
}
SAFETY_COMPUTE_HD inline int rangeChunk(int count) { return count <= 32 ? (count > 0 ? count : 1) : count < 128 ? 32 : CandidateChunk; }
SAFETY_COMPUTE_HD inline int chunks(int count, int chunk = CandidateChunk) {
    return count <= 0 ? 0 : 1 + (count - 1) / chunk;
}
template<typename T>
SAFETY_COMPUTE_HD inline int descriptorFor(int task, const T* ends, int count) {
    int first = 0, limit = count;
    while (first < limit) {
        const int middle = first + (limit - first) / 2;
        if (ends[middle] <= (T) task) first = middle + 1;
        else limit = middle;
    }
    return first;
}
SAFETY_COMPUTE_HD inline bool sampled(unsigned int source, unsigned int branch, int every) {
    unsigned int hash = source * 0x9e3779b9U ^ branch * 0x85ebca6bU;
    hash ^= hash >> 16;
    return (hash & (every - 1)) == 0;
}
// Conservative selection: prepare through the first nested filtered domain.
// Flat programs have a different enum-before-body evaluation order and stay direct.
inline int preparePoint(const long long* ops, int first, int count,
        int opWords, const long long* code, int words, const long long* starts, const long long* lengths, int expressions) {
    if (first < 0 || count <= 0 || first > opWords / 3 || count > opWords / 3 - first) return -1;
    bool nested = false;
    for (int i = 0; i < count; i++) {
        const int op = (int) ops[3 * (first + i)];
        if (op == 6) return -1;
        nested |= op == 5 || op == 7;
    }
    if (!nested) return -1;
    for (int i = 0; i < count; i++) {
        const int op = (int) ops[3 * (first + i)], expr = (int) ops[3 * (first + i) + 2];
        if (op != 2 && op != 4 && op != 5 && op != 7) continue;
        if (expr < 0 || expr >= expressions) return -1;
        const int start = (int) starts[expr], length = (int) lengths[expr];
        if (start < 0 || length < 2 || length % 2 || length > words || start > words - length) return -1;
        for (int pc = start; pc + 1 < start + length; pc += 2) if (code[pc] == 47) return i;
    }
    // A nested finite state-domain followed by a guard is also preparable.
    // Its exact ordered domain is captured before any candidate-local update.
    for (int i = 0; i < count; i++) {
        const int op = (int) ops[3 * (first + i)], expr = (int) ops[3 * (first + i) + 2];
        if (op != 5 && op != 7) continue;
        const int start = (int) starts[expr], length = (int) lengths[expr];
        if (length == 4 && code[start] == 2 && code[start + 2] == 17) return i;
    }
    return -1;
}
}
#undef SAFETY_COMPUTE_HD
#endif
