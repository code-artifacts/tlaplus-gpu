#ifndef GPU_FINITE_SAFETY_TYPE_MEMO_H
#define GPU_FINITE_SAFETY_TYPE_MEMO_H

namespace gpu_safety_type {
static const int Slots = 1 << 18;
static const int MaxProbes = 8;
struct Entry {
    unsigned long long key;
    int success;
};

// Each offset pair is unique within one immutable segment heap. Zero is empty.
// A hash selects the bucket only; a cache hit always compares this complete key.
#ifdef __CUDACC__
__host__ __device__
#endif
inline unsigned long long key(int value, int schema) {
    return (static_cast<unsigned long long>(static_cast<unsigned int>(schema)) << 32)
            | (static_cast<unsigned long long>(static_cast<unsigned int>(value)) + 1ULL);
}
} // namespace gpu_safety_type
#endif
