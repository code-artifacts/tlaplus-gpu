#ifndef TLC_RECURSIVE_LAUNCH_POLICY_H
#define TLC_RECURSIVE_LAUNCH_POLICY_H
#include <cstddef>
#include <climits>
#include <cstdint>
#include <cstring>

// Experiment-only host policy. The production checkout never includes this file.
// Parse once during resident-program preparation; no device/evaluator changes.
namespace recursive_launch {
inline bool lanes(const char* text, int* result) {
    if (!result) return false;
    if (!text) { *result = 1024; return true; }
    const char* choices[] = {"8", "16", "32", "64"};
    const int blocks[] = {8, 16, 32, 64};
    for (int i = 0; i < 4; ++i) {
        if (std::strcmp(text, choices[i]) == 0) {
            if (blocks[i] > INT_MAX / 128) return false;
            *result = blocks[i] * 128;
            return true;
        }
    }
    return false;
}
inline bool bytes(std::size_t count, std::size_t element, std::size_t* out) {
    if (!out || !count || !element || count > INT_MAX || count > SIZE_MAX / element)
        return false;
    *out = count * element;
    return true;
}
inline bool launchLanes(int sources, int batch, int requested, int* result) {
    if (!result || sources <= 0 || batch <= 0 || requested < 128 || requested > 8192)
        return false;
    const int count = sources < batch ? sources : batch;
    const int bounded = count < requested ? count : requested;
    *result = ((bounded + 127) / 128) * 128;
    return true;
}
}
#endif
