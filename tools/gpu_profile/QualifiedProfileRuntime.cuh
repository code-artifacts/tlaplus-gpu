// Included inside namespace focused_profile, after the isolated device counters.
struct HostState {
    Context* device = nullptr;
    Context* pinned = nullptr;
    void* activeFlags = nullptr;
    cudaEvent_t copyBegin = nullptr, copyEnd = nullptr;
    int mode = 0, samplePhase = 0, slots = 0, expected = 0;
    bool initialized = false, pending = false, poisoned = false;
    unsigned long long resetNanos = 0, enqueueNanos = 0;
};
static HostState host;
inline unsigned long long nanos() {
    return (unsigned long long) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline bool on() { return host.initialized && host.mode != 0; }

// Legacy cudaMalloc/free is confined to initialization/teardown, outside descriptors.
inline cudaError_t release() {
    cudaError_t first = cudaSuccess, e;
    if (host.device) {
        e = cudaFree(host.device);
        if (e != cudaSuccess) first = e;
    }
    if (host.pinned) {
        e = cudaFreeHost(host.pinned);
        if (first == cudaSuccess) first = e;
    }
    if (host.copyBegin) {
        e = cudaEventDestroy(host.copyBegin);
        if (first == cudaSuccess) first = e;
    }
    if (host.copyEnd) {
        e = cudaEventDestroy(host.copyEnd);
        if (first == cudaSuccess) first = e;
    }
    host = HostState{};
    return first;
}
inline cudaError_t initialize() {
    if (host.initialized || host.device || host.pinned) return cudaErrorInvalidValue;
    const char* input = getenv("TLC_QUALIFIED_PROFILE");
    if (!input || !strcmp(input, "off")) host.mode = 0;
    else if (!strcmp(input, "count")) host.mode = 1;
    else if (!strcmp(input, "cycles")) host.mode = 2;
    else return cudaErrorInvalidValue;
    input = getenv("TLC_FOCUSED_PROFILE_PHASE");
    if (input) {
        char* end = nullptr; long n = strtol(input, &end, 10);
        if (!*input || *end || n < 0 || n >= 128) return cudaErrorInvalidValue;
        host.samplePhase = (int)n;
    }
    cudaError_t e = cudaSuccess;
    if (host.mode) {
        e = cudaMalloc(&host.device, sizeof(Context)*SLOTS);
        if (e == cudaSuccess) e = cudaHostAlloc((void**)&host.pinned,
                sizeof(Context)*SLOTS, cudaHostAllocDefault);
        if (e == cudaSuccess) e = cudaEventCreate(&host.copyBegin);
        if (e == cudaSuccess) e = cudaEventCreate(&host.copyEnd);
        if (e == cudaSuccess) e = cudaGetSymbolAddress(&host.activeFlags, activeBlocks);
    }
    bool value = host.mode != 0, cycles = host.mode == 2;
    if (e == cudaSuccess) e = cudaMemcpyToSymbol(enabled, &value, sizeof(value));
    if (e == cudaSuccess) e = cudaMemcpyToSymbol(timing, &cycles, sizeof(cycles));
    if (e == cudaSuccess) e = cudaMemcpyToSymbol(phase, &host.samplePhase, sizeof(phase));
    if (e == cudaSuccess) e = cudaMemcpyToSymbol(records, &host.device, sizeof(host.device));
    if (e != cudaSuccess) { release(); return e; }
    host.initialized = true;
    fprintf(stderr,"QUALIFIED_INIT mode=%d device_bytes=%zu pinned_bytes=%zu\n",
            host.mode, value ? sizeof(Context)*SLOTS : 0, value ? sizeof(Context)*SLOTS : 0);
    return cudaSuccess;
}
inline cudaError_t reset(cudaStream_t stream, int sources) {
    if (!host.initialized) return cudaErrorInvalidValue;
    if (!on()) return cudaSuccess;
    if (host.pending || host.poisoned || sources <= 0 || sources > SLOTS*128)
        return cudaErrorInvalidValue;
    const auto started = nanos();
    host.slots = (sources+127)/128;
    host.expected = sources <= host.samplePhase ? 0 : (sources-1-host.samplePhase)/128+1;
    host.pending = true;
    cudaError_t e = cudaMemsetAsync(host.device, 0, host.slots*sizeof(Context), stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(host.activeFlags, 0, sizeof(activeBlocks), stream);
    host.resetNanos = nanos()-started;
    if (e != cudaSuccess) host.poisoned = true;
    return e;
}
inline cudaError_t enqueue(cudaStream_t stream) {
    if (!on()) return cudaSuccess;
    if (!host.pending || host.poisoned) return cudaErrorInvalidValue;
    const auto started = nanos();
    cudaError_t e = cudaEventRecord(host.copyBegin, stream);
    if (e == cudaSuccess) e = cudaMemcpyAsync(host.pinned, host.device,
            host.slots*sizeof(Context), cudaMemcpyDeviceToHost, stream);
    if (e == cudaSuccess) e = cudaEventRecord(host.copyEnd, stream);
    host.enqueueNanos = nanos()-started;
    if (e != cudaSuccess) host.poisoned = true;
    return e;
}
inline void array(const unsigned long long* values, int n) {
    fprintf(stderr,"[");
    for (int i=0; i<n; ++i) fprintf(stderr,"%s%llu", i?",":"", values[i]);
    fprintf(stderr,"]");
}
// The caller must have completed the ORIGINAL compute-stream fence successfully.
inline cudaError_t emit(int depth, int base, int sources) {
    if (!on()) return cudaSuccess;
    if (!host.pending || host.poisoned) return cudaErrorInvalidValue;
    const auto started = nanos();
    float copyMs = 0;
    cudaError_t e = cudaEventElapsedTime(&copyMs, host.copyBegin, host.copyEnd);
    if (e != cudaSuccess) { host.poisoned = true; return e; }
    int seen = 0;
    for (int i=0; i<host.slots; ++i) {
        const Context& c = host.pinned[i];
        const int source = i*128+host.samplePhase;
        if (source < sources) {
            if (!c.complete || c.source != source || c.count[SOURCES] != 1) {
                host.poisoned = true; return cudaErrorInvalidValue;
            }
            ++seen;
        } else if (c.complete) { host.poisoned = true; return cudaErrorInvalidValue; }
    }
    if (seen != host.expected) { host.poisoned = true; return cudaErrorInvalidValue; }
    fprintf(stderr,"FOCUSED_PROFILE {\"schema\":2,\"depth\":%d,\"source_base\":%d,\"sources\":%d,\"record_bytes\":%zu,\"mode\":%d,\"phase\":%d,\"expected_samples\":%d,\"truncated\":false,\"samples\":[",
            depth,base,sources,host.slots*sizeof(Context),host.mode,host.samplePhase,host.expected);
    bool comma = false;
    for (int i=0; i<host.slots; ++i) {
        const Context& c = host.pinned[i]; if (!c.complete) continue;
        fprintf(stderr,"%s{\"source\":%d,\"counts\":",comma?",":"",c.source); comma=true;
        array(c.count,METRICS); fprintf(stderr,",\"exclusive_owner_cycles\":"); array(c.ticks,OWNERS);
        fprintf(stderr,",\"ir_by_owner\":"); array(c.ir,OWNERS);
        fprintf(stderr,",\"allocation_words_by_owner\":"); array(c.allocWords,OWNERS);
        fprintf(stderr,",\"compares_by_owner\":"); array(c.comparesByOwner,OWNERS);
        fprintf(stderr,",\"scans_by_owner\":"); array(c.scansByOwner,OWNERS);
        fprintf(stderr,",\"tags\":"); array(c.tags,TAGS);
        fprintf(stderr,",\"depths\":"); array(c.depths,DEPTHS);
        fprintf(stderr,",\"probe_log2_hist\":"); array(c.probes,BINS);
        fprintf(stderr,",\"retry_log2_hist\":"); array(c.retries,BINS); fprintf(stderr,"}");
    }
    fprintf(stderr,"]}\n"); host.pending=false;
    fprintf(stderr,"QUALIFIED_RECOVERY depth=%d copy_event_ms=%.6f reset_enqueue_ns=%llu copy_enqueue_ns=%llu host_emit_ns=%llu\n",
            depth,(double)copyMs,host.resetNanos,host.enqueueNanos,nanos()-started);
    return cudaSuccess;
}
}
#endif
