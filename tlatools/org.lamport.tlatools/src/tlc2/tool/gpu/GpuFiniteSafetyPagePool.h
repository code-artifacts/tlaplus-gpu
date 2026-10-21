#ifndef GPU_FINITE_SAFETY_PAGE_POOL_H
#define GPU_FINITE_SAFETY_PAGE_POOL_H
#include <algorithm>
#include <cstddef>
#include <vector>

namespace gpu_safety_pages {
// Host bookkeeping only; release requires the caller to join the DMA events.
class Pool {
    struct Range { size_t offset, bytes; };
    std::vector<Range> free_;
public:
    static size_t rounded(size_t bytes) { return (bytes + 65535U) & ~size_t(65535U); }
    void reset(size_t bytes) {
        free_.clear();
        if (bytes) { free_.reserve(bytes / 65536U + 1U); free_.push_back({0, bytes}); }
    }
    bool allocate(size_t bytes, size_t* offset) {
        bytes = rounded(bytes);
        for (size_t i = 0; i < free_.size(); i++) {
            if (free_[i].bytes < bytes) continue;
            *offset = free_[i].offset;
            free_[i].offset += bytes;
            free_[i].bytes -= bytes;
            if (!free_[i].bytes) free_.erase(free_.begin() + i);
            return true;
        }
        return false;
    }
    void release(size_t offset, size_t bytes) {
        free_.push_back({offset, rounded(bytes)});
        std::sort(free_.begin(), free_.end(), [](const Range& a, const Range& b) { return a.offset < b.offset; });
        for (size_t i = 1; i < free_.size();) {
            if (free_[i - 1].offset + free_[i - 1].bytes == free_[i].offset) {
                free_[i - 1].bytes += free_[i].bytes;
                free_.erase(free_.begin() + i);
            } else i++;
        }
    }
};
}
#endif
