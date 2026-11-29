#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <chrono>

// Callback-only CUPTI use; no kernel metric support or timing injection required.
struct Ledger {
    FILE* file = nullptr;
    std::mutex mutex;
    std::unordered_map<void*, size_t> device, pinned;
    size_t deviceLive = 0, devicePeak = 0, pinnedLive = 0, pinnedPeak = 0;
    unsigned long long sequence = 0;
    CUpti_SubscriberHandle subscriber;
};
static Ledger& ledger() { static Ledger* value = new Ledger; return *value; }

static void CUPTIAPI callback(void*, CUpti_CallbackDomain domain, CUpti_CallbackId id, const void* data) {
    const auto* info = static_cast<const CUpti_CallbackData*>(data);
    if (domain != CUPTI_CB_DOMAIN_RUNTIME_API || info->callbackSite != CUPTI_API_EXIT) return;
    void* ptr = nullptr; size_t bytes = 0; bool pinned = false, freeing = false;
    switch (id) {
    case CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020: {
        const auto* p = static_cast<const cudaMalloc_v3020_params*>(info->functionParams);
        ptr = *p->devPtr; bytes = p->size; break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaHostAlloc_v3020: {
        const auto* p = static_cast<const cudaHostAlloc_v3020_params*>(info->functionParams);
        ptr = *p->pHost; bytes = p->size; pinned = true; break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaMallocHost_v3020: {
        const auto* p = static_cast<const cudaMallocHost_v3020_params*>(info->functionParams);
        ptr = *p->ptr; bytes = p->size; pinned = true; break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020:
        ptr = static_cast<const cudaFree_v3020_params*>(info->functionParams)->devPtr; freeing = true; break;
    case CUPTI_RUNTIME_TRACE_CBID_cudaFreeHost_v3020:
        ptr = static_cast<const cudaFreeHost_v3020_params*>(info->functionParams)->ptr; pinned = true; freeing = true; break;
    default: return;
    }
    Ledger& l = ledger(); std::lock_guard<std::mutex> lock(l.mutex);
    const int result = *static_cast<const cudaError_t*>(info->functionReturnValue);
    auto& allocations = pinned ? l.pinned : l.device;
    size_t& live = pinned ? l.pinnedLive : l.deviceLive;
    size_t& peak = pinned ? l.pinnedPeak : l.devicePeak;
    bool unmatched = false;
    if (result == cudaSuccess && ptr) {
        if (freeing) {
            auto it = allocations.find(ptr);
            if (it == allocations.end()) unmatched = true;
            else { bytes = it->second; live -= bytes; allocations.erase(it); }
        } else {
            unmatched = allocations.count(ptr) != 0;
            allocations[ptr] = bytes; live += bytes; if (live > peak) peak = live;
        }
    }
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    fprintf(l.file, "{\"sequence\":%llu,\"ns\":%lld,\"api\":\"%s\",\"domain\":\"%s\",\"ptr\":\"%p\",\"bytes\":%zu,\"result\":%d,\"unmatched\":%s,\"device_live\":%zu,\"device_peak\":%zu,\"pinned_live\":%zu,\"pinned_peak\":%zu}\n",
        l.sequence++, (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(now).count(),
        info->functionName, pinned ? "pinned" : "device", ptr, bytes, result, unmatched ? "true" : "false",
        l.deviceLive, l.devicePeak, l.pinnedLive, l.pinnedPeak);
    fflush(l.file);
}

__attribute__((constructor)) static void start() {
    const char* path = getenv("TLC_VISITED_ALLOCATION_LOG");
    if (!path) return;
    Ledger& l = ledger(); l.file = fopen(path, "wx");
    if (!l.file) {fprintf(stderr,"allocation observer: cannot create evidence file\n"); _Exit(97);}
    CUptiResult result = cuptiSubscribe(&l.subscriber, callback, nullptr);
    const CUpti_CallbackId ids[] = {CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020, CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020,
        CUPTI_RUNTIME_TRACE_CBID_cudaHostAlloc_v3020, CUPTI_RUNTIME_TRACE_CBID_cudaMallocHost_v3020,
        CUPTI_RUNTIME_TRACE_CBID_cudaFreeHost_v3020};
    for (auto id : ids) if (result == CUPTI_SUCCESS) result = cuptiEnableCallback(1,l.subscriber,CUPTI_CB_DOMAIN_RUNTIME_API,id);
    if (result != CUPTI_SUCCESS) {fprintf(stderr,"allocation observer CUPTI setup failed: %d\n",(int)result); _Exit(97);}
    fprintf(l.file,"{\"observer\":\"CUPTI runtime allocation callbacks\",\"version\":1}\n"); fflush(l.file);
}
