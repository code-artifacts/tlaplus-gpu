#include "../tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuFiniteSafetyPagePool.h"
#include <cassert>
#include <cstdio>
#include <random>

int main() {
    using gpu_safety_pages::Pool;
    Pool pool;
    constexpr size_t page = 65536, budget = 64 * page;
    pool.reset(budget);
    struct Allocation { size_t offset, bytes; };
    std::vector<Allocation> live;
    std::mt19937 random(80);
    for (int step = 0; step < 20000; step++) {
        if (!live.empty() && random() % 3 == 0) {
            const size_t index = random() % live.size();
            pool.release(live[index].offset, live[index].bytes);
            live.erase(live.begin() + index);
        } else {
            size_t offset;
            const size_t bytes = 1 + random() % (4 * page);
            if (!pool.allocate(bytes, &offset)) continue;
            assert(offset % page == 0 && offset + Pool::rounded(bytes) <= budget);
            for (const auto& a : live)
                assert(offset + Pool::rounded(bytes) <= a.offset || a.offset + Pool::rounded(a.bytes) <= offset);
            live.push_back({offset, bytes});
        }
    }
    for (const auto& a : live) pool.release(a.offset, a.bytes);
    size_t offset;
    assert(pool.allocate(budget, &offset) && offset == 0);
    assert(!pool.allocate(1, &offset));
    pool.reset(0);
    assert(!pool.allocate(1, &offset));
    std::puts("Safety pinned pages: bounded allocations, mixed layer lifetimes, reuse and coalescing passed");
}
