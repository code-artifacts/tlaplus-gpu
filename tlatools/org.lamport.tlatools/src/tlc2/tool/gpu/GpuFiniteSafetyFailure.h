#ifndef GPU_FINITE_SAFETY_FAILURE_H
#define GPU_FINITE_SAFETY_FAILURE_H
#include <cstdint>
namespace gpu_safety_failure {
static constexpr int Version = 2, Roots = 128, Locals = 64;
struct Context { int source, branch, operation, domain, choice; };
// claim: 0 empty, -1 writer owns the record, 1 published. Offsets use the saved arena.
struct Record {
    int claim, source, branch, operation, expression, irStatus, phase;
    int domain, choice, vars, locals, entryHeapTop;
    long long current[Roots], next[Roots], bindings[Locals];
    long long sourceRoots[Roots];
};
struct Header {
    std::uint64_t magic = 0x544c435341464531ULL;
    std::uint32_t version = Version, recordBytes = sizeof(Record);
    std::uint64_t heapWords = 0, programWords = 0, expressions = 0, sourceBase = 0;
};
}
#endif
