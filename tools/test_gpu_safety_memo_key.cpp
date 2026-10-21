#include "../tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuFiniteSafetyTypeMemo.h"
#include <cassert>
#include <climits>
#include <unordered_set>

int main() {
    std::unordered_set<unsigned long long> keys;
    const int offsets[] = {0, 1, 15, 65535, 65536, INT_MAX};
    for (int a : offsets) for (int b : offsets) {
        const auto key = gpu_safety_type::key(a, b);
        assert(key != 0ULL);
        assert(keys.insert(key).second);
    }
    assert(gpu_safety_type::key(1, 2) != gpu_safety_type::key(2, 1));
}
