#include "GpuFiniteSafetyComputePlan.h"
#include <cassert>
#include <cstdio>
#include <numeric>
#include <fstream>
#include <string>
using namespace gpu_safety_compute;

int main(int argc, char** argv) {
    assert(chunks(0) == 0 && chunks(1) == 1 && chunks(64) == 1 && chunks(65) == 2);
    for (int n : {0, 1, 14, 32, 33, 64, 127, 128, 1000}) {
        const int chunk = rangeChunk(n); int covered = 0;
        for (int task = 0; task < chunks(n, chunk); task++) {
            const int first = task * chunk, end = std::min(n, first + chunk);
            assert(first == covered); covered = end;
        }
        assert(covered == n);
        if (n <= 32) assert(chunks(n, chunk) <= 1);
    }
    const unsigned long long ends[] = {1, 1, 4, 6};
    assert(descriptorFor(0, ends, 4) == 0 && descriptorFor(1, ends, 4) == 2);
    assert(descriptorFor(3, ends, 4) == 2 && descriptorFor(4, ends, 4) == 3);
    int samples = 0;
    for (int source = 0; source < 65536; source++) samples += sampled(source, 9, 128);
    assert(samples > 400 && samples < 650);
    const long long predicate[] = {41, 2, 36, 11, 1, 3, 4, 0, 17, 0};
    const auto plan = equality(predicate, 10, 2, 100);
    assert(plan.enabled && plan.left.opcode == 41 && plan.left.argument == 2);
    assert(plan.left.depth == 1 && plan.left.fields[0] == 11 && !plan.negate);
    for (int comparison : {21, 22, 23, 24}) {
        long long numeric[] = {41, 2, 36, 11, 1, 3, comparison, 0, 17, 0};
        auto lowered = equality(numeric, 10, 2, 100);
        assert(lowered.enabled && lowered.comparison == comparison);
    }
    const long long unbound[] = {41, 64, 1, 3, 4, 0, 17, 0};
    assert(!equality(unbound, 8, 2, 100).enabled);
    const long long branch[] = {5, 0, 0, 5, 1, 1, 1, 0, 2};
    const long long code[] = {1, 0, 17, 0, 1, 0, 47, 0, 17, 0, 1, 0, 17, 0};
    const long long starts[] = {0, 4, 10}, lengths[] = {4, 6, 4};
    assert(preparePoint(branch, 0, 3, 9, code, 14, starts, lengths, 3) == 1);
    assert(preparePoint(branch, 0, 4, 9, code, 14, starts, lengths, 3) == -1);
    const long long relational[] = {6, 0, 0, 5, 1, 1};
    assert(preparePoint(relational, 0, 2, 6, code, 14, starts, lengths, 3) == -1);
    const long long flat[] = {2, 0, 1};
    assert(preparePoint(flat, 0, 1, 3, code, 14, starts, lengths, 3) == -1);
    const long long messageOps[] = {3, 0, 0, 3, 0, 0, 5, 40, 1, 3, 0, 2};
    const long long messageCode[] = {1, 0, 17, 0, 2, 4, 17, 0, 41, 40, 1, 3, 4, 0, 17, 0};
    const long long messageStarts[] = {0, 4, 8}, messageLengths[] = {4, 4, 8};
    assert(preparePoint(messageOps, 0, 4, 12, messageCode, 16, messageStarts, messageLengths, 3) == 2);
    if (argc == 2) {
        auto read = [&](const char* name) {
            std::ifstream input(std::string(argv[1]) + "/" + name + ".txt");
            assert(input.good()); std::vector<long long> data; long long value;
            while (input >> value) data.push_back(value);
            assert(input.eof()); return data;
        };
        const auto branches=read("branches"), ops=read("operations"), program=read("program"),
                starts=read("starts"), lengths=read("lengths"), constants=read("constants");
        assert(branches.size() == 92 && starts.size() == 441);
        for (int b : {25, 10, 40}) {
            const int point=preparePoint(ops.data(), (int) branches[2*b], (int) branches[2*b+1],
                (int) ops.size(), program.data(), (int) program.size(), starts.data(), lengths.data(), (int) starts.size());
            assert(point == 2);
            const int expression=(int) ops[3*(branches[2*b]+point+1)+2];
            assert(equality(program.data()+starts[expression], (int) lengths[expression], 5,
                (int) constants.size()).enabled);
            std::printf("MultiPaxos offline IR: branch=%d, prepareOp=%d, fixed-field guard=%d\n", b, point, expression);
        }
    }
    std::puts("Compute plan: bounded tasks, sampling, conservative lowering and unsupported program rejection passed");
}
