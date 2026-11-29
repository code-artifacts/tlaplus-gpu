#ifndef TLC_SEGMENT_TIMELINE_H
#define TLC_SEGMENT_TIMELINE_H
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

// Host observation only. Event endpoints are read after EXISTING fences.
// No cudaEventSynchronize/cudaStreamSynchronize is added by this observer.
// Tests supply a fake CUDA API to check ownership, errors and fence discipline;
// fake event values are never reported as GPU measurements.
namespace segment_timeline {
inline long long now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline bool enabled() {
    static const bool on = std::getenv("TLC_GPU_TIMELINE")
            && std::strcmp(std::getenv("TLC_GPU_TIMELINE"), "1") == 0;
    return on;
}
struct Context { int layer = 0, sourceBase = 0, sources = 0; long long descriptor = 0; };
inline Context& context() { static thread_local Context value; return value; }
inline long long& sequence() { static thread_local long long value = 0; return value; }
struct Descriptor {
    Context previous;
    long long started = 0;
    bool complete = false;
    Descriptor(int layer, int base, int sources) : previous(context()) {
        if (!enabled()) return;
        started = now();
        context() = Context{layer, base, sources, ++sequence()};
    }
    ~Descriptor() {
        if (!enabled()) return;
        const auto c = context();
        std::fprintf(stderr, "GPU_TIMELINE {\"schema\":1,\"event\":\"descriptor\","
                "\"layer\":%d,\"descriptor\":%lld,\"sources\":%d,\"source_base\":%d,"
                "\"host_begin_ns\":%lld,\"host_end_ns\":%lld,\"complete\":%s}\n",
                c.layer, c.descriptor, c.sources, c.sourceBase, started, now(),
                complete ? "true" : "false");
        context() = previous;
    }
};
struct EventSpan {
    cudaEvent_t begin = nullptr, end = nullptr;
    cudaError_t error = cudaSuccess;
    bool stopped = false;
    EventSpan() = default;
    EventSpan(const EventSpan&) = delete;
    EventSpan& operator=(const EventSpan&) = delete;
    void start(cudaStream_t stream) {
        error = cudaEventCreate(&begin);
        if (error == cudaSuccess) error = cudaEventCreate(&end);
        if (error == cudaSuccess) error = cudaEventRecord(begin, stream);
    }
    void stop(cudaStream_t stream) {
        if (error == cudaSuccess && begin) error = cudaEventRecord(end, stream);
        stopped = true;
    }
    bool read(float* value) {
        if (error != cudaSuccess || !begin || !end || !stopped) return false;
        error = cudaEventQuery(end); // NOT a new fence; reject missing existing fence.
        if (error == cudaSuccess) error = cudaEventElapsedTime(value, begin, end);
        return error == cudaSuccess;
    }
    ~EventSpan() { if (begin) cudaEventDestroy(begin); if (end) cudaEventDestroy(end); }
};
struct Record {
    Context c;
    const char *kind, *path;
    int first, count, heapCapacity, shareCapacity, attempt;
    cudaStream_t stream;
    EventSpan total, stage[6];
    bool stageUsed[6] = {false, false, false, false, false, false};
    bool on, emitted = false;
    long long started = 0, scanStarted = 0, scanNanos = 0;
    Record(const char* kindArg, const char* pathArg, cudaStream_t streamArg,
            int firstArg, int countArg, int heapArg = 0, int shareArg = 0,
            int attemptArg = 0)
        : c(context()), kind(kindArg), path(pathArg), first(firstArg), count(countArg),
          heapCapacity(heapArg), shareCapacity(shareArg), attempt(attemptArg),
          stream(streamArg), on(enabled()) {
        if (on) { started = now(); total.start(stream); }
    }
    void beginStage(int i) {
        if (on) { stageUsed[i] = true; stage[i].start(stream); }
    }
    void endStage(int i) { if (on) stage[i].stop(stream); }
    void scanBegin() { if (on) scanStarted = now(); }
    void scanEnd() { if (on) scanNanos += now() - scanStarted; }
    void stop() { if (on) total.stop(stream); }
    void emit(int status, int reportedWords = 0, int accepted = -1, int edges = -1) {
        if (!on) return;
        float ms = 0.0f, values[6] = {};
        bool valid = total.read(&ms);
        for (int i = 0; i < 6; ++i)
            if (stageUsed[i]) valid = stage[i].read(&values[i]) && valid;
        std::fprintf(stderr, "GPU_TIMELINE {\"schema\":1,\"event\":\"%s\",\"path\":\"%s\","
                "\"layer\":%d,\"descriptor\":%lld,\"first\":%d,\"count\":%d,"
                "\"attempt\":%d,\"heap_capacity_words\":%d,\"share_capacity\":%d,"
                "\"status\":%d,\"reported_words\":%d,\"demand_complete\":%s,"
                "\"accepted\":%d,\"edges\":%d,\"valid\":%s,\"cuda_error\":%d,"
                "\"host_begin_ns\":%lld,\"host_end_ns\":%lld,\"scan_host_ns\":%lld,"
                "\"stream_interval_ms\":%.9g,\"stage_stream_ms\":[%.9g,%.9g,%.9g,%.9g,%.9g,%.9g]}\n",
                kind, path, c.layer, c.descriptor, first, count, attempt,
                heapCapacity, shareCapacity, status, reportedWords,
                status == 0 ? "true" : "false", accepted, edges, valid ? "true" : "false",
                static_cast<int>(total.error), started, now(), scanNanos, double(ms),
                double(values[0]), double(values[1]), double(values[2]), double(values[3]),
                double(values[4]), double(values[5]));
        emitted = true;
    }
    ~Record() {
        if (on && !emitted) {
            std::fprintf(stderr, "GPU_TIMELINE {\"schema\":1,\"event\":\"incomplete\","
                    "\"layer\":%d,\"descriptor\":%lld,\"kind\":\"%s\",\"valid\":false}\n",
                    c.layer, c.descriptor, kind);
        }
    }
};
struct Payload {
    Record record;
    std::size_t bytes;
    Payload(const char* path, cudaStream_t stream, int first, int count, std::size_t n)
        : record("payload", path, stream, first, count), bytes(n) { }
    void emit() {
        record.emit(0);
        if (record.on) std::fprintf(stderr,
                "GPU_TIMELINE {\"schema\":1,\"event\":\"payload_bytes\",\"layer\":%d,"
                "\"descriptor\":%lld,\"path\":\"%s\",\"first\":%d,\"count\":%d,\"bytes\":%zu}\n",
                record.c.layer, record.c.descriptor, record.path,
                record.first, record.count, bytes);
    }
};
inline std::unique_ptr<Payload>* pending() {
    static thread_local std::unique_ptr<Payload> values[2]; return values;
}
inline void payloadBegin(int slot, const char* path, cudaStream_t stream,
        int first, int count, std::size_t bytes) {
    if (!enabled()) return;
    if (pending()[slot]) {
        std::fprintf(stderr, "GPU_TIMELINE {\"schema\":1,\"event\":\"slot_overwrite\",\"valid\":false}\n");
    }
    pending()[slot].reset(new Payload(path, stream, first, count, bytes));
}
inline void payloadStop(int slot) { if (enabled() && pending()[slot]) pending()[slot]->record.stop(); }
inline void payloadEmit(int slot) {
    if (enabled() && pending()[slot]) { pending()[slot]->emit(); pending()[slot].reset(); }
}
struct HostScope {
    Context c;
    const char* kind;
    long long started;
    HostScope(const char* name) : c(context()), kind(name), started(enabled() ? now() : 0) { }
    ~HostScope() {
        if (enabled()) std::fprintf(stderr,
                "GPU_TIMELINE {\"schema\":1,\"event\":\"host\",\"kind\":\"%s\","
                "\"layer\":%d,\"descriptor\":%lld,\"host_begin_ns\":%lld,\"host_end_ns\":%lld}\n",
                kind, c.layer, c.descriptor, started, now());
    }
};
}
#endif
