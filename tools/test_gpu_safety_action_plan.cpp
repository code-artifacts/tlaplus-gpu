#include "../tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuFiniteSafetyActionPlan.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <numeric>
#include <random>

using namespace gpu_safety_action;

int main() {
    // Every real (source, action, lane) occurs once, even across padded batches.
    for (int sources : {1, 3, 31, 32, 33, 107, 8192}) {
        for (int branches : {2, 3, 46}) for (int lanes : {1, 2, 4, 32}) {
            const int width = batch(129, branches, lanes);
            assert(width > 0 && stride(width) * branches * lanes <= MaxTasks);
            std::vector<int> visits(sources * branches * lanes);
            for (int begin = 0; begin < sources; begin += width) {
                const int count = std::min(width, sources - begin);
                const int tasks = stride(count) * branches * lanes;
                for (int task = 0; task < tasks; task++) {
                    const Task t = decode(task, count, lanes);
                    if (t.source >= count) continue;
                    visits[((begin + t.source) * branches + t.branch) * lanes + t.lane]++;
                    const Task first = decode((task / Warp) * Warp, count, lanes);
                    assert(first.branch == t.branch && first.lane == t.lane);
                }
            }
            for (int count : visits) assert(count == 1);
            for (int combinations : {0, 1, 3, 13, 257}) {
                std::vector<int> candidates(combinations);
                for (int lane = 0; lane < lanes; lane++)
                    for (int candidate = lane; candidate < combinations; candidate += lanes) candidates[candidate]++;
                for (int count : candidates) assert(count == 1);
            }
        }
    }
    assert(batch(1, 0, 1) == 0 && batch(1, 46, 33) == 0);
    assert(batch(1, MaxTasks, 1) == 0);
    for (int sources : {1, 31, 32, 33, 8192}) {
        const int ends[] = {1, 5, 6, 8};
        std::vector<int> seen(sources * 8);
        for (int task = 0; task < stride(sources) * 8; task++) {
            int lanes = 0;
            const Task t = decodeSelective(task, sources, ends, 4, &lanes);
            if (t.source >= sources) continue;
            const int first = t.branch ? ends[t.branch - 1] : 0;
            assert(lanes == ends[t.branch] - first && t.lane < lanes);
            seen[t.source * 8 + first + t.lane]++;
        }
        for (int count : seen) assert(count == 1);
        int lanes = 0;
        assert(decodeSelective(stride(sources) * 8, sources, ends, 4, &lanes).branch == 4);
    }

    // Differential ordering: duplicates retain their first representative.
    std::mt19937 random(80);
    for (int n : {0, 1, 2, 16, 256}) for (int run = 0; run < 50; run++) {
        std::vector<int> values(n), offsets(n), expected(n);
        for (int& v : values) v = random() % 23;
        std::iota(offsets.begin(), offsets.end(), 0);
        expected = offsets;
        std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) { return values[a] < values[b]; });
        expected.erase(std::unique(expected.begin(), expected.end(), [&](int a, int b) { return values[a] == values[b]; }), expected.end());
        int count = -1;
        assert(orderedUnique(offsets.data(), n, [&](int a, int b, int* order) {
            *order = values[a] < values[b] ? -1 : (values[a] > values[b] ? 1 : 0);
            return true;
        }, &count));
        offsets.resize(count);
        assert(offsets == expected);
    }
    int bad[] = {2, 1}, ignored;
    assert(!orderedUnique(bad, 2, [](int, int, int*) { return false; }, &ignored));

    std::vector<long long> code = {2, 0, 3, 1, 41, 3, 53, 4, 52, 6, 54, (7LL << 32) | 64};
    code.resize(64, 0);
    for (int pc = 12; pc < 64; pc += 2) { code[pc] = 17; code[pc + 1] = 0; }
    const Dependencies plan = dependencies(code.data(), 64, 5);
    assert(plan.enabled && plan.inputs == 6 && plan.outputs == 2);
    for (int key : {0, 129, 259, 260, 262, 263})
        assert(std::find(plan.input, plan.input + plan.inputs, key) != plan.input + plan.inputs);
    code[1] = 5;
    assert(!dependencies(code.data(), 64, 5).enabled);
    code[1] = 0;
    code[10] = 999;
    assert(!dependencies(code.data(), 64, 5).enabled);
    assert(!dependencies(nullptr, 64, 5).enabled);
    assert(!dependencies(code.data(), 62, 5).enabled);

    // Predicate lowering relocates jumps but rejects writes, loops and invalid merges.
    const long long simple[] = {47, (2LL << 32) | 12, 41, 2, 36, 10, 1, 3, 4, 0, 48, 2, 62, 0};
    const auto lowered = filterPredicate(simple, 14, 0, 5, 100);
    assert((lowered == std::vector<long long>{41, 2, 36, 10, 1, 3, 4, 0, 17, 0}));
    const long long branching[] = {47, 16, 41, 2, 15, 10, 1, 0, 16, 12, 1, 1, 9, 0, 48, 2};
    assert((filterPredicate(branching, 16, 0, 5, 100)
            == std::vector<long long>{41, 2, 15, 8, 1, 0, 16, 10, 1, 1, 9, 0, 17, 0}));
    std::vector<long long> rejected(simple, simple + 14);
    rejected[8] = 52;
    assert(filterPredicate(rejected.data(), 14, 0, 5, 100).empty());
    const long long predicate[] = {41, 2, 36, 10, 2, 0, 3, 1, 41, 3, 4, 0, 17, 0};
    const Dependencies filter = filterDependencies(predicate, 14, 5, 2);
    assert(filter.enabled && filter.inputs == 3 && filter.outputs == 0);
    assert(filter.input[0] == 0 && filter.input[1] == 129 && filter.input[2] == 259);
    const long long writable[] = {52, 3, 17, 0};
    assert(!filterDependencies(writable, 4, 5, 2).enabled);
    rejected[8] = 54;
    assert(filterPredicate(rejected.data(), 14, 0, 5, 100).empty());
    std::puts("GPU safety action plan: scheduling, candidate coverage, ordering, dependencies and lowering passed");
}
