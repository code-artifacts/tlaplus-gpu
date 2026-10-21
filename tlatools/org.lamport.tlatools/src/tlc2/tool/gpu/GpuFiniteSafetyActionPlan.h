#ifndef GPU_FINITE_SAFETY_ACTION_PLAN_H
#define GPU_FINITE_SAFETY_ACTION_PLAN_H

#include <climits>
#include <vector>
#include "GpuFiniteSafetyHotPlan.h"

#if defined(__CUDACC__)
#define GPU_SAFETY_ACTION_HD __host__ __device__
#else
#define GPU_SAFETY_ACTION_HD
#endif

namespace gpu_safety_action {
static const int Warp = 32;
static const int MaxTasks = 1 << 20;

GPU_SAFETY_ACTION_HD inline int stride(int sources) {
    return ((sources + Warp - 1) / Warp) * Warp;
}
GPU_SAFETY_ACTION_HD inline int batch(int requested, int branches, int lanes) {
    if (requested <= 0 || branches <= 0 || lanes <= 0 || lanes > 32
            || branches > MaxTasks / lanes / Warp) return 0;
    const int limit = (MaxTasks / branches / lanes / Warp) * Warp;
    return requested < limit ? requested : limit;
}
struct Task { int source, branch, lane; };
GPU_SAFETY_ACTION_HD inline Task decode(int task, int sources, int lanes) {
    const int width = stride(sources), group = task / width;
    return {task % width, group / lanes, group % lanes};
}
GPU_SAFETY_ACTION_HD inline bool advanceAt(int* choices, const int* limits, int* levels, int lanes, int split) {
    for (int level = *levels - 1; level >= 0; level--) {
        const int next = choices[level] + (level == split ? lanes : 1);
        if (next < limits[level]) {
            choices[level] = next;
            *levels = level + 1;
            return true;
        }
        choices[level] = 0;
    }
    return false;
}
GPU_SAFETY_ACTION_HD inline bool advance(int* choices, const int* limits, int* levels, int lanes) {
    return advanceAt(choices, limits, levels, lanes, 0);
}

struct Dependencies {
    bool enabled = false;
    int inputs = 0, outputs = 0;
    int input[8] = {}, output[8] = {};
};
inline bool addDependency(int value, int* values, int* count) {
    for (int i = 0; i < *count; i++) if (values[i] == value) return true;
    if (*count == 8) return false;
    values[(*count)++] = value;
    return true;
}
// Scan every instruction, including inactive arms. Local writes are replayed
// on a hit; entry bindings are included even when overwritten inside the loop.
inline Dependencies dependencies(const long long* program, int words, int vars) {
    Dependencies plan, rejected;
    if (program == nullptr || words < 2 || words % 2 != 0 || vars < 0 || vars > 128) return rejected;
    for (int pc = 0; pc < words; pc += 2) {
        const int op = (int) program[pc];
        const long long arg = program[pc + 1];
        if (op < 1 || op > 70) return rejected;
        if (op == 2 || op == 3 || op == 41 || op == 53) {
            if (arg < 0 || arg >= (op == 41 || op == 53 ? 64 : vars)) return rejected;
            const int dep = (int) arg + (op == 2 ? 0 : (op == 3 ? 128 : 256));
            if (!addDependency(dep, plan.input, &plan.inputs)) return rejected;
        }
        if (op == 43 || op == 45 || op == 47 || op == 49 || op == 51 || op == 54 || op == 56 || op == 65 || op == 52) {
            const long long slot = op == 52 ? arg : (long long) ((unsigned long long) arg >> 32);
            if (slot < 0 || slot >= 64 || !addDependency((int) slot, plan.output, &plan.outputs)
                    || !addDependency(256 + (int) slot, plan.input, &plan.inputs)) return rejected;
        }
    }
    plan.enabled = true;
    return plan;
}

// A filter's bound element is supplied by its domain, not its entry binding.
// Restrict indexing to read-only predicates with complete, bounded dependencies.
inline Dependencies filterDependencies(const long long* code, int words, int vars, int bound) {
    Dependencies plan;
    if (bound < 0 || bound >= 64) return plan;
    for (int pc = 0; pc < words; pc += 2) {
        const int op = (int) code[pc];
        const long long arg = code[pc + 1];
        if (!(op >= 1 && op <= 13) && !(op >= 15 && op <= 17)
                && !(op >= 21 && op <= 24) && op != 36 && op != 41
                && !(op >= 67 && op <= 69)) return Dependencies{};
        if (op == 2 || op == 3 || op == 41) {
            if (arg < 0 || arg >= (op == 41 ? 64 : vars)) return Dependencies{};
            if (op == 41 && arg == bound) continue;
            if (!addDependency((int) arg + (op == 2 ? 0 : op == 3 ? 128 : 256),
                    plan.input, &plan.inputs)) return Dependencies{};
        }
    }
    plan.enabled = true;
    return plan;
}

GPU_SAFETY_ACTION_HD inline Task decodeSelective(int task, int sources, const int* ends,
        int branches, int* lanes) {
    const int width = stride(sources), group = task / width;
    int branch = 0;
    while (branch < branches && group >= ends[branch]) branch++;
    if (branch == branches) return {0, branches, 0};
    const int first = branch == 0 ? 0 : ends[branch - 1];
    *lanes = ends[branch] - first;
    return {task % width, branch, group - first};
}

inline std::vector<long long> filterPredicate(const long long* program, int words,
        int begin, int vars, int heapWords) {
    if (begin < 0 || begin + 3 >= words || program[begin] != 47) return {};
    const int end = (int) (unsigned int) program[begin + 1], body = begin + 2;
    if (end % 2 != 0 || end < body + 2 || end > words || program[end - 2] != 48 || program[end - 1] != body) return {};
    std::vector<long long> result;
    for (int pc = body; pc < end - 2; pc += 2) {
        const int op = (int) program[pc];
        long long arg = program[pc + 1];
        if (!(op >= 1 && op <= 13) && !(op >= 15 && op <= 16)
                && !(op >= 21 && op <= 24) && op != 36 && op != 41 && !(op >= 67 && op <= 69)) return {};
        if (op == 15 || op == 16) {
            if (arg < body || arg > end - 2) return {};
            arg -= body;
        }
        result.push_back(op);
        result.push_back(arg);
    }
    result.push_back(17);
    result.push_back(0);
    if (!gpu_safety_hot::analyze(result.data(), (int) result.size(), vars, heapWords).enabled) return {};
    return result;
}

// Sort offset views only. The comparator remains TLC's value comparator;
// equal values retain the first representative, as semanticSetNext does.
template<typename Compare>
GPU_SAFETY_ACTION_HD bool orderedUnique(int* offsets, int count, Compare compare, int* unique) {
    for (int i = 1; i < count; i++) {
        const int value = offsets[i];
        int j = i;
        while (j > 0) {
            int order;
            if (!compare(offsets[j - 1], value, &order)) return false;
            if (order <= 0) break;
            offsets[j] = offsets[j - 1];
            j--;
        }
        offsets[j] = value;
    }
    int size = 0;
    for (int i = 0; i < count; i++) {
        int order = 1;
        if (size > 0 && !compare(offsets[size - 1], offsets[i], &order)) return false;
        if (order != 0) offsets[size++] = offsets[i];
    }
    *unique = size;
    return true;
}
}
#undef GPU_SAFETY_ACTION_HD
#endif
