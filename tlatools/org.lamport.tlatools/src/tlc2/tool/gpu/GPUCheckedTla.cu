#include <cuda_runtime.h>
#include <cuda/atomic>
#include <jni.h>
#include <stdio.h>
#include <algorithm>
#include <cstring>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <stdlib.h>
#include <vector>
#include <unordered_set>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/remove.h>
#include <thrust/unique.h>
#include <thrust/copy.h>
#include <thrust/iterator/counting_iterator.h>
#include <new>
#include <stdint.h>
#include <limits.h>

// This workspace is independent of the BFS buffers and is bounded by available
// device memory. Only the cyclic-core vertex IDs return to the host SCC pass.
struct GpuCsrCycleWorkspace {
    int vertices, edges, uploadedRows, uploadedEdges;
    bool ready;
    unsigned char* arena;
    cudaStream_t stream;
    int *rowFirst, *rowLimit, *targets, *selfPresence, *initial,
        *incomingOffsets;
    int *incomingSources, *incomingEdges, *inDegree, *outDegree;
    int *active, *protectedSelf, *frontier[2], *counts, *status;
    unsigned long long *stateLabels, *selfLabels, *actionLabels;
    unsigned char* packet;
    GpuCsrCycleWorkspace() : vertices(0), edges(0), uploadedRows(0),
        uploadedEdges(0), ready(false), arena(NULL), stream(NULL) { }
    ~GpuCsrCycleWorkspace() {
        if (stream != NULL) cudaStreamSynchronize(stream);
        if (arena != NULL) cudaFree(arena);
        if (stream != NULL) cudaStreamDestroy(stream);
    }
};

static const size_t GPU_CSR_CYCLE_PACKET_BYTES = 32768U * 32U;

template<typename T> static T* gpuCsrCycleSection(unsigned char* arena,
        size_t* offset, size_t count) {
    *offset = (*offset + 7U) & ~7U;
    T* section = reinterpret_cast<T*>(arena + *offset);
    *offset += count * sizeof(T);
    return section;
}

static bool gpuCsrCycleError(JNIEnv* env, cudaError_t error, const char* operation) {
    if (error == cudaSuccess) return false;
    char message[256];
    snprintf(message, sizeof(message), "checked GPU CSR %s failed: %s",
            operation, cudaGetErrorString(error));
    jclass cls = env->FindClass("java/lang/RuntimeException");
    if (cls != NULL) env->ThrowNew(cls, message);
    return true;
}

static void gpuCsrCycleInvalid(JNIEnv* env, const char* message) {
    jclass cls = env->FindClass("java/lang/IllegalArgumentException");
    if (cls != NULL) env->ThrowNew(cls, message);
}

__global__ void gpuCsrCycleUnpackRowsKernel(const unsigned char* packet,
        int first, int count, int edges, int* rowFirst, int* rowLimit,
        unsigned long long* states, unsigned long long* self, int* presence,
        int* initial, int* status) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count) return;
    const unsigned char* entry = packet + (size_t) row * 32;
    const int begin = *reinterpret_cast<const int*>(entry);
    const int end = *reinterpret_cast<const int*>(entry + 4);
    const int previous = row > 0
            ? *reinterpret_cast<const int*>(entry - 32 + 4)
            : (first == 0 ? 0 : rowLimit[first - 1]);
    if (begin != previous || begin < 0 || end < begin || end > edges) {
        atomicExch(status, 1);
    }
    rowFirst[first + row] = begin;
    rowLimit[first + row] = end;
    states[first + row] = *reinterpret_cast<const unsigned long long*>(entry + 8);
    self[first + row] = *reinterpret_cast<const unsigned long long*>(entry + 16);
    presence[first + row] = *reinterpret_cast<const int*>(entry + 24);
    initial[first + row] = *reinterpret_cast<const int*>(entry + 28);
}

__global__ void gpuCsrCycleUnpackEdgesKernel(const unsigned char* packet,
        int first, int count, int vertices, int* targets,
        unsigned long long* actions, int* status) {
    const int edge = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge >= count) return;
    const unsigned char* entry = packet + (size_t) edge * 16;
    const int target = *reinterpret_cast<const int*>(entry);
    if (target < 0 || target >= vertices) atomicExch(status, 1);
    targets[first + edge] = target;
    actions[first + edge] = *reinterpret_cast<const unsigned long long*>(entry + 8);
}

__global__ void gpuCsrCycleCountIncomingKernel(const int* targets,
        int edges, int* offsets) {
    const int edge = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge < edges) atomicAdd(offsets + targets[edge] + 1, 1);
}

__global__ void gpuCsrCycleScatterIncomingKernel(int vertices,
        const int* first, const int* limit, const int* targets, int* cursor,
        int* incomingSources, int* incomingEdges) {
    const int source = blockIdx.x * blockDim.x + threadIdx.x;
    if (source >= vertices) return;
    for (int edge = first[source]; edge < limit[source]; edge++) {
        const int position = atomicAdd(cursor + targets[edge], 1);
        incomingSources[position] = source;
        incomingEdges[position] = edge;
    }
}

__global__ void gpuCsrCycleDegreesKernel(int vertices, const int* first,
        const int* limit, const int* targets, const unsigned long long* actions,
        const unsigned long long* states, const unsigned long long* self,
        const int* presence, unsigned long long ea, unsigned long long aa,
        unsigned long long as, int* inDegree, int* outDegree, int* active,
        int* protectedSelf, bool semanticEdges) {
    const int source = blockIdx.x * blockDim.x + threadIdx.x;
    if (source >= vertices) return;
    active[source] = 1;
    protectedSelf[source] = presence[source] != 0
            && (self[source] & (semanticEdges ? ea : (ea | aa)))
                    == (semanticEdges ? ea : (ea | aa))
            && (semanticEdges || (states[source] & as) == as);
    int degree = 0;
    for (int edge = first[source]; edge < limit[source]; edge++) {
        const int target = targets[edge];
        if (source != target && (actions[edge] & ea) == ea) {
            degree++;
            atomicAdd(inDegree + target, 1);
        } else if (semanticEdges && source == target && (actions[edge] & ea) == ea) {
            protectedSelf[source] = 1;
        }
    }
    outDegree[source] = degree;
}

__global__ void gpuCsrCycleSeedKernel(int vertices, const int* inDegree,
        const int* outDegree, const int* protectedSelf, int* active,
        int* frontier, int* count) {
    const int vertex = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex < vertices && protectedSelf[vertex] == 0
            && (inDegree[vertex] == 0 || outDegree[vertex] == 0)) {
        active[vertex] = 0;
        frontier[atomicAdd(count, 1)] = vertex;
    }
}

__device__ void gpuCsrCycleRemove(int vertex, const int* protectedSelf,
        int* active, int* next, int* nextCount) {
    if (protectedSelf[vertex] == 0 && atomicCAS(active + vertex, 1, 0) == 1) {
        next[atomicAdd(nextCount, 1)] = vertex;
    }
}

__global__ void gpuCsrCyclePropagateKernel(const int* frontier, int count,
        const int* first, const int* limit, const int* targets,
        const unsigned long long* actions, const int* incomingOffsets,
        const int* incomingSources, const int* incomingEdges,
        unsigned long long ea, const int* protectedSelf, int* active,
        int* inDegree, int* outDegree, int* next, int* nextCount) {
    const int ordinal = blockIdx.x * blockDim.x + threadIdx.x;
    if (ordinal >= count) return;
    const int source = frontier[ordinal];
    for (int edge = first[source]; edge < limit[source]; edge++) {
        const int target = targets[edge];
        if (source != target && (actions[edge] & ea) == ea
                && atomicSub(inDegree + target, 1) == 1) {
            gpuCsrCycleRemove(target, protectedSelf, active, next, nextCount);
        }
    }
    for (int incoming = incomingOffsets[source];
            incoming < incomingOffsets[source + 1]; incoming++) {
        const int predecessor = incomingSources[incoming];
        if (predecessor != source && (actions[incomingEdges[incoming]] & ea) == ea
                && atomicSub(outDegree + predecessor, 1) == 1) {
            gpuCsrCycleRemove(predecessor, protectedSelf, active, next, nextCount);
        }
    }
}

struct GpuCsrCycleActive {
    __host__ __device__ bool operator()(int active) const { return active != 0; }
};

extern "C" JNIEXPORT jlong JNICALL
Java_tlc2_tool_gpu_GPUCheckedKernel_csrCycleFilterCreate(JNIEnv* env, jclass,
        jint vertices, jint edges, jlong maxBytes) {
    if (vertices <= 0 || edges < 0 || maxBytes < 0) {
        gpuCsrCycleInvalid(env, "invalid CSR cycle-filter capacity");
        return 0;
    }
    // Includes scan scratch reserve in addition to the owned arena.
    const size_t arenaBytes = (size_t) vertices * 64U + (size_t) edges * 20U
            + GPU_CSR_CYCLE_PACKET_BYTES + 512U;
    const size_t required = arenaBytes + (size_t) vertices * 8U + 1048576U;
    size_t available = 0, total = 0;
    cudaError_t error = cudaMemGetInfo(&available, &total);
    if (error == cudaErrorNoDevice || error == cudaErrorInsufficientDriver) return 0;
    if (gpuCsrCycleError(env, error, "capacity query")) return 0;
    if ((maxBytes > 0 && required > (size_t) maxBytes)
            || required > available - available / 5U) return 0;
    GpuCsrCycleWorkspace* w = new (std::nothrow) GpuCsrCycleWorkspace();
    if (w == NULL) return 0;
    w->vertices = vertices;
    w->edges = edges;
    error = cudaStreamCreateWithFlags(&w->stream, cudaStreamNonBlocking);
    if (error == cudaSuccess) error = cudaMalloc((void**) &w->arena, arenaBytes);
    if (error != cudaSuccess) {
        delete w;
        if (error != cudaErrorMemoryAllocation) gpuCsrCycleError(env, error, "allocation");
        return 0;
    }
    size_t offset = 0;
    w->rowFirst = gpuCsrCycleSection<int>(w->arena, &offset, vertices);
    w->rowLimit = gpuCsrCycleSection<int>(w->arena, &offset, vertices);
    w->targets = gpuCsrCycleSection<int>(w->arena, &offset, edges);
    w->selfPresence = gpuCsrCycleSection<int>(w->arena, &offset, vertices);
    w->initial = gpuCsrCycleSection<int>(w->arena, &offset, vertices);
    w->incomingOffsets = gpuCsrCycleSection<int>(w->arena, &offset, (size_t) vertices + 1);
    w->incomingSources = gpuCsrCycleSection<int>(w->arena, &offset, edges);
    w->incomingEdges = gpuCsrCycleSection<int>(w->arena, &offset, edges);
    w->inDegree = gpuCsrCycleSection<int>(w->arena, &offset, vertices);
    w->outDegree = gpuCsrCycleSection<int>(w->arena, &offset, vertices);
    w->active = gpuCsrCycleSection<int>(w->arena, &offset, vertices);
    w->protectedSelf = gpuCsrCycleSection<int>(w->arena, &offset, vertices);
    w->frontier[0] = gpuCsrCycleSection<int>(w->arena, &offset, vertices);
    w->frontier[1] = gpuCsrCycleSection<int>(w->arena, &offset, vertices);
    w->counts = gpuCsrCycleSection<int>(w->arena, &offset, 2);
    w->status = gpuCsrCycleSection<int>(w->arena, &offset, 1);
    w->stateLabels = gpuCsrCycleSection<unsigned long long>(w->arena, &offset, vertices);
    w->selfLabels = gpuCsrCycleSection<unsigned long long>(w->arena, &offset, vertices);
    w->actionLabels = gpuCsrCycleSection<unsigned long long>(w->arena, &offset, edges);
    w->packet = gpuCsrCycleSection<unsigned char>(w->arena, &offset, GPU_CSR_CYCLE_PACKET_BYTES);
    if (offset > arenaBytes) {
        delete w;
        gpuCsrCycleInvalid(env, "CSR cycle workspace layout exceeds capacity");
        return 0;
    }
    if (gpuCsrCycleError(env, cudaMemsetAsync(w->status, 0, sizeof(int), w->stream),
            "initialization")) { delete w; return 0; }
    return reinterpret_cast<jlong>(w);
}

extern "C" JNIEXPORT void JNICALL
Java_tlc2_tool_gpu_GPUCheckedKernel_csrCycleFilterUpload(JNIEnv* env, jclass,
        jlong handle, jboolean rows, jint first, jint count, jobject packet) {
    GpuCsrCycleWorkspace* w = reinterpret_cast<GpuCsrCycleWorkspace*>(handle);
    const size_t bytes = count > 0 ? (size_t) count * (rows ? 32U : 16U) : 0U;
    void* data = packet == NULL ? NULL : env->GetDirectBufferAddress(packet);
    const jlong capacity = packet == NULL ? 0 : env->GetDirectBufferCapacity(packet);
    if (w == NULL || w->ready || data == NULL || bytes == 0
            || bytes > GPU_CSR_CYCLE_PACKET_BYTES || capacity < (jlong) bytes
            || first != (rows ? w->uploadedRows : w->uploadedEdges)
            || count > (rows ? w->vertices : w->edges) - first) {
        gpuCsrCycleInvalid(env, "invalid CSR cycle-filter upload");
        return;
    }
    cudaError_t error = cudaMemcpyAsync(w->packet, data, bytes,
            cudaMemcpyHostToDevice, w->stream);
    if (gpuCsrCycleError(env, error, "upload")) return;
    if (rows) {
        gpuCsrCycleUnpackRowsKernel<<<(count + 127) / 128, 128, 0, w->stream>>>(
                w->packet, first, count, w->edges, w->rowFirst, w->rowLimit,
                w->stateLabels, w->selfLabels, w->selfPresence, w->initial,
                w->status);
    } else {
        gpuCsrCycleUnpackEdgesKernel<<<(count + 127) / 128, 128, 0, w->stream>>>(
                w->packet, first, count, w->vertices, w->targets,
                w->actionLabels, w->status);
    }
    if (gpuCsrCycleError(env, cudaGetLastError(), "unpack")
            || gpuCsrCycleError(env, cudaStreamSynchronize(w->stream), "unpack wait")) return;
    if (rows) w->uploadedRows += count;
    else w->uploadedEdges += count;
}

extern "C" JNIEXPORT void JNICALL
Java_tlc2_tool_gpu_GPUCheckedKernel_csrCycleFilterFinish(JNIEnv* env, jclass, jlong handle) {
    GpuCsrCycleWorkspace* w = reinterpret_cast<GpuCsrCycleWorkspace*>(handle);
    if (w == NULL || w->ready || w->uploadedRows != w->vertices
            || w->uploadedEdges != w->edges) {
        gpuCsrCycleInvalid(env, "incomplete CSR cycle-filter upload"); return;
    }
    int status = 0, last = 0;
    cudaError_t error = cudaMemcpyAsync(&status, w->status, sizeof(int),
            cudaMemcpyDeviceToHost, w->stream);
    if (error == cudaSuccess) error = cudaMemcpyAsync(&last,
            w->rowLimit + w->vertices - 1, sizeof(int), cudaMemcpyDeviceToHost, w->stream);
    if (error == cudaSuccess) error = cudaStreamSynchronize(w->stream);
    if (gpuCsrCycleError(env, error, "validation")) return;
    if (status != 0 || last != w->edges) {
        gpuCsrCycleInvalid(env, "invalid uploaded CSR topology"); return;
    }
    error = cudaMemsetAsync(w->incomingOffsets, 0,
            ((size_t) w->vertices + 1) * sizeof(int), w->stream);
    if (gpuCsrCycleError(env, error, "reverse initialization")) return;
    if (w->edges > 0) {
        gpuCsrCycleCountIncomingKernel<<<(w->edges + 127) / 128, 128, 0, w->stream>>>(
                w->targets, w->edges, w->incomingOffsets);
    }
    try {
        thrust::inclusive_scan(thrust::cuda::par.on(w->stream),
                thrust::device_pointer_cast(w->incomingOffsets),
                thrust::device_pointer_cast(w->incomingOffsets + w->vertices + 1),
                thrust::device_pointer_cast(w->incomingOffsets));
    } catch (...) {
        gpuCsrCycleInvalid(env, "GPU CSR reverse scan failed"); return;
    }
    error = cudaMemcpyAsync(w->outDegree, w->incomingOffsets,
            (size_t) w->vertices * sizeof(int), cudaMemcpyDeviceToDevice, w->stream);
    if (gpuCsrCycleError(env, error, "reverse cursors")) return;
    gpuCsrCycleScatterIncomingKernel<<<(w->vertices + 127) / 128, 128, 0, w->stream>>>(
            w->vertices, w->rowFirst, w->rowLimit, w->targets, w->outDegree,
            w->incomingSources, w->incomingEdges);
    if (gpuCsrCycleError(env, cudaGetLastError(), "reverse construction")
            || gpuCsrCycleError(env, cudaStreamSynchronize(w->stream), "reverse wait")) return;
    w->ready = true;
}

extern "C" JNIEXPORT jintArray JNICALL
Java_tlc2_tool_gpu_GPUCheckedKernel_csrCycleFilterCandidates(JNIEnv* env, jclass,
        jlong handle, jlong ea, jlong aa, jlong as) {
    GpuCsrCycleWorkspace* w = reinterpret_cast<GpuCsrCycleWorkspace*>(handle);
    if (w == NULL || !w->ready) {
        gpuCsrCycleInvalid(env, "CSR cycle-filter is not ready"); return NULL;
    }
    cudaError_t error = cudaMemsetAsync(w->inDegree, 0,
            (size_t) w->vertices * sizeof(int), w->stream);
    if (error == cudaSuccess) error = cudaMemsetAsync(w->counts, 0, 2 * sizeof(int), w->stream);
    if (gpuCsrCycleError(env, error, "degree initialization")) return NULL;
    gpuCsrCycleDegreesKernel<<<(w->vertices + 127) / 128, 128, 0, w->stream>>>(
            w->vertices, w->rowFirst, w->rowLimit, w->targets, w->actionLabels,
            w->stateLabels, w->selfLabels, w->selfPresence,
            (unsigned long long) ea, (unsigned long long) aa, (unsigned long long) as,
            w->inDegree, w->outDegree, w->active, w->protectedSelf, false);
    gpuCsrCycleSeedKernel<<<(w->vertices + 127) / 128, 128, 0, w->stream>>>(
            w->vertices, w->inDegree, w->outDegree, w->protectedSelf,
            w->active, w->frontier[0], w->counts);
    int count = 0, slot = 0;
    error = cudaMemcpyAsync(&count, w->counts, sizeof(int), cudaMemcpyDeviceToHost, w->stream);
    if (error == cudaSuccess) error = cudaStreamSynchronize(w->stream);
    if (gpuCsrCycleError(env, error, "seed")) return NULL;
    while (count > 0) {
        const int nextSlot = 1 - slot;
        error = cudaMemsetAsync(w->counts + nextSlot, 0, sizeof(int), w->stream);
        if (gpuCsrCycleError(env, error, "frontier reset")) return NULL;
        gpuCsrCyclePropagateKernel<<<(count + 127) / 128, 128, 0, w->stream>>>(
                w->frontier[slot], count, w->rowFirst, w->rowLimit, w->targets,
                w->actionLabels, w->incomingOffsets, w->incomingSources,
                w->incomingEdges, (unsigned long long) ea, w->protectedSelf,
                w->active, w->inDegree, w->outDegree,
                w->frontier[nextSlot], w->counts + nextSlot);
        error = cudaMemcpyAsync(&count, w->counts + nextSlot, sizeof(int),
                cudaMemcpyDeviceToHost, w->stream);
        if (error == cudaSuccess) error = cudaStreamSynchronize(w->stream);
        if (gpuCsrCycleError(env, error, "trim")) return NULL;
        slot = nextSlot;
    }
    try {
        const auto first = thrust::make_counting_iterator(1);
        const auto end = thrust::copy_if(thrust::cuda::par.on(w->stream), first,
                first + w->vertices, thrust::device_pointer_cast(w->active),
                thrust::device_pointer_cast(w->frontier[0]), GpuCsrCycleActive());
        count = (int) (end - thrust::device_pointer_cast(w->frontier[0]));
    } catch (...) {
        gpuCsrCycleInvalid(env, "GPU CSR candidate compaction failed"); return NULL;
    }
    jintArray result = env->NewIntArray(count);
    if (result == NULL || count == 0) return result;
    jint* ids = env->GetIntArrayElements(result, NULL);
    if (ids == NULL) return NULL;
    error = cudaMemcpyAsync(ids, w->frontier[0], (size_t) count * sizeof(int),
            cudaMemcpyDeviceToHost, w->stream);
    if (error == cudaSuccess) error = cudaStreamSynchronize(w->stream);
    env->ReleaseIntArrayElements(result, ids, 0);
    if (gpuCsrCycleError(env, error, "candidate download")) return NULL;
    return result;
}

struct GpuSemanticLiveControl {
    int vertices, edges, width, initialCount, productCount;
    int maxWitness;
    const int *rowFirst, *rowLimit, *targets, *selfPresence, *initial;
    const unsigned long long *stateLabels, *selfLabels, *actionLabels;
    const int *tableauOffsets, *tableauTargets;
    const unsigned long long *consistency, *promises;
    unsigned long long allPromises, ea, aa, as;
    const int* active;
    unsigned char *reachable, *onStack;
    int *predecessor, *queue, *index, *low, *tarjanStack, *frames;
    long long* cursors;
    int *members, *componentStamp, *workPredecessor, *workStamp;
    int* witness;
};

struct GpuSemanticLiveAllocation {
    unsigned char* arena;
    GpuSemanticLiveControl control;
    GpuSemanticLiveAllocation() : arena(NULL) {
        memset(&control, 0, sizeof(control));
    }
    ~GpuSemanticLiveAllocation() {
        if (arena != NULL) cudaFree(arena);
    }
};

__device__ __forceinline__ bool gpuSemanticLiveConsistent(
        const GpuSemanticLiveControl& c, int vertex, int q) {
    return vertex >= 0 && vertex < c.vertices && q >= 0 && q < c.width
            && (c.stateLabels[vertex] & c.consistency[q])
                    == c.consistency[q];
}

__device__ __forceinline__ long long gpuSemanticLiveLimit(
        const GpuSemanticLiveControl& c, int product) {
    const int vertex = product / c.width;
    const int q = product - vertex * c.width;
    const int baseEdges = c.rowLimit[vertex] - c.rowFirst[vertex]
            + (c.selfPresence[vertex] != 0 ? 1 : 0);
    return (long long) baseEdges
            * (long long) (c.tableauOffsets[q + 1] - c.tableauOffsets[q]);
}

__device__ int gpuSemanticLiveSuccessor(
        const GpuSemanticLiveControl& c, int product, long long ordinal,
        bool filterEa, unsigned long long* labelsOut) {
    const int vertex = product / c.width;
    const int q = product - vertex * c.width;
    const int nextCount = c.tableauOffsets[q + 1] - c.tableauOffsets[q];
    if (nextCount <= 0) return -1;
    const int baseOrdinal = (int) (ordinal / nextCount);
    const int tableauOrdinal = (int) (ordinal % nextCount);
    const int edge = c.rowFirst[vertex] + baseOrdinal;
    const bool self = edge == c.rowLimit[vertex];
    if (self && c.selfPresence[vertex] == 0) return -1;
    const int target = self ? vertex : c.targets[edge];
    const unsigned long long labels = self
            ? c.selfLabels[vertex] : c.actionLabels[edge];
    if (filterEa && (labels & c.ea) != c.ea) return -1;
    const int targetQ = c.tableauTargets[
            c.tableauOffsets[q] + tableauOrdinal];
    if (!gpuSemanticLiveConsistent(c, target, targetQ)) return -1;
    if (labelsOut != NULL) *labelsOut = labels;
    return target * c.width + targetQ;
}

__device__ bool gpuSemanticLiveAppendPath(GpuSemanticLiveControl& c,
        int start, int goal, int component, int* searchSerial,
        int* outputCount) {
    if (start == goal) return true;
    const int serial = ++(*searchSerial);
    int head = 0, tail = 0;
    c.queue[tail++] = start;
    c.workStamp[start] = serial;
    c.workPredecessor[start] = -1;
    while (head < tail && c.workStamp[goal] != serial) {
        const int source = c.queue[head++];
        const long long limit = gpuSemanticLiveLimit(c, source);
        for (long long edge = 0; edge < limit; edge++) {
            const int target = gpuSemanticLiveSuccessor(c, source, edge,
                    true, NULL);
            if (target < 0 || c.componentStamp[target] != component
                    || c.workStamp[target] == serial) continue;
            c.workStamp[target] = serial;
            c.workPredecessor[target] = source;
            c.queue[tail++] = target;
            if (target == goal) break;
        }
    }
    if (c.workStamp[goal] != serial) return false;
    int length = 0;
    for (int cursor = goal; cursor != start;
            cursor = c.workPredecessor[cursor]) {
        if (cursor < 0 || length >= c.productCount) return false;
        c.frames[length++] = cursor;
    }
    for (int i = length - 1; i >= 0; i--) {
        if (*outputCount >= c.maxWitness) return false;
        c.witness[4 + (*outputCount)++] = c.frames[i] / c.width + 1;
    }
    return true;
}

__device__ bool gpuSemanticLiveRecover(GpuSemanticLiveControl& c,
        int anchor, int component, int memberCount) {
    int prefixLength = 0;
    for (int cursor = anchor; cursor >= 0;
            cursor = c.predecessor[cursor]) {
        if (prefixLength >= c.productCount) return false;
        c.frames[prefixLength++] = cursor;
    }
    int output = 0;
    for (int i = prefixLength - 1; i >= 0; i--) {
        if (output >= c.maxWitness) return false;
        c.witness[4 + output++] = c.frames[i] / c.width + 1;
    }
    const int prefixOutput = output;
    if (output >= c.maxWitness) return false;
    c.witness[4 + output++] = anchor / c.width + 1;
    int serial = 0;
    for (int member = 0; member < memberCount; member++) {
        const int target = c.members[member];
        if (target == anchor) continue;
        if (!gpuSemanticLiveAppendPath(c, anchor, target, component,
                    &serial, &output)
                || !gpuSemanticLiveAppendPath(c, target, anchor, component,
                    &serial, &output)) return false;
    }
    unsigned long long missingActions = c.aa;
    while (missingActions != 0ULL) {
        const unsigned long long bit = missingActions
                & (~missingActions + 1ULL);
        int edgeSource = -1, edgeTarget = -1;
        for (int member = 0; member < memberCount && edgeSource < 0;
                member++) {
            const int source = c.members[member];
            const long long limit = gpuSemanticLiveLimit(c, source);
            for (long long edge = 0; edge < limit; edge++) {
                unsigned long long labels = 0ULL;
                const int target = gpuSemanticLiveSuccessor(c, source,
                        edge, true, &labels);
                if (target >= 0 && c.componentStamp[target] == component
                        && (labels & bit) != 0ULL) {
                    edgeSource = source;
                    edgeTarget = target;
                    break;
                }
            }
        }
        if (edgeSource < 0
                || !gpuSemanticLiveAppendPath(c, anchor, edgeSource,
                    component, &serial, &output)) return false;
        if (output >= c.maxWitness) return false;
        c.witness[4 + output++] = edgeTarget / c.width + 1;
        if (!gpuSemanticLiveAppendPath(c, edgeTarget, anchor, component,
                    &serial, &output)) return false;
        missingActions &= ~bit;
    }
    if (output == prefixOutput + 1) {
        // A singleton accepting component necessarily has an enabled self-loop.
        if (output >= c.maxWitness) return false;
        c.witness[4 + output++] = anchor / c.width + 1;
    }
    c.witness[0] = 1;
    c.witness[1] = prefixOutput;
    c.witness[2] = output - prefixOutput;
    c.witness[3] = anchor % c.width;
    return true;
}

__global__ void gpuSemanticLiveCheckKernel(GpuSemanticLiveControl c) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    c.witness[0] = 0;
    for (int product = 0; product < c.productCount; product++) {
        c.reachable[product] = 0U;
        c.predecessor[product] = -2;
        c.index[product] = 0;
        c.low[product] = 0;
        c.onStack[product] = 0U;
        c.componentStamp[product] = 0;
        c.workStamp[product] = 0;
    }

    int head = 0, tail = 0;
    for (int vertex = 0; vertex < c.vertices; vertex++) {
        if (c.initial[vertex] == 0) continue;
        for (int q = 0; q < c.initialCount; q++) {
            if (!gpuSemanticLiveConsistent(c, vertex, q)) continue;
            const int product = vertex * c.width + q;
            if (c.reachable[product] != 0U) continue;
            c.reachable[product] = 1U;
            c.predecessor[product] = -1;
            c.queue[tail++] = product;
        }
    }
    while (head < tail) {
        const int source = c.queue[head++];
        const long long limit = gpuSemanticLiveLimit(c, source);
        for (long long edge = 0; edge < limit; edge++) {
            const int target = gpuSemanticLiveSuccessor(c, source, edge,
                    false, NULL);
            if (target < 0 || c.reachable[target] != 0U) continue;
            c.reachable[target] = 1U;
            c.predecessor[target] = source;
            c.queue[tail++] = target;
        }
    }

    int stackTop = 0, frameDepth = 0, serial = 0, component = 0;
    for (int root = 0; root < c.productCount; root++) {
        const int rootVertex = root / c.width;
        if (c.index[root] != 0 || c.reachable[root] == 0U
                || c.active[rootVertex] == 0
                || !gpuSemanticLiveConsistent(c, rootVertex,
                        root % c.width)) continue;
        c.index[root] = c.low[root] = ++serial;
        c.onStack[root] = 1U;
        c.tarjanStack[stackTop++] = root;
        c.frames[frameDepth] = root;
        c.cursors[frameDepth++] = 0LL;
        while (frameDepth > 0) {
            const int frame = frameDepth - 1;
            const int source = c.frames[frame];
            const long long limit = gpuSemanticLiveLimit(c, source);
            bool descended = false;
            while (c.cursors[frame] < limit) {
                const int target = gpuSemanticLiveSuccessor(c, source,
                        c.cursors[frame]++, true, NULL);
                if (target < 0 || c.reachable[target] == 0U
                        || c.active[target / c.width] == 0) continue;
                if (c.index[target] == 0) {
                    c.index[target] = c.low[target] = ++serial;
                    c.onStack[target] = 1U;
                    c.tarjanStack[stackTop++] = target;
                    c.frames[frameDepth] = target;
                    c.cursors[frameDepth++] = 0LL;
                    descended = true;
                    break;
                }
                if (c.onStack[target] != 0U
                        && c.index[target] < c.low[source]) {
                    c.low[source] = c.index[target];
                }
            }
            if (descended) continue;
            frameDepth--;
            if (frameDepth > 0) {
                const int parent = c.frames[frameDepth - 1];
                if (c.low[source] < c.low[parent]) c.low[parent] = c.low[source];
            }
            if (c.low[source] != c.index[source]) continue;
            component++;
            int memberCount = 0;
            int member = -1;
            do {
                member = c.tarjanStack[--stackTop];
                c.onStack[member] = 0U;
                c.members[memberCount++] = member;
                c.componentStamp[member] = component;
            } while (member != source);
            bool cycle = memberCount > 1;
            unsigned long long states = 0ULL, actions = 0ULL,
                    promises = 0ULL;
            for (int i = 0; i < memberCount; i++) {
                const int product = c.members[i];
                states |= c.stateLabels[product / c.width];
                promises |= c.promises[product % c.width];
                const long long edgeLimit = gpuSemanticLiveLimit(c, product);
                for (long long edge = 0; edge < edgeLimit; edge++) {
                    unsigned long long labels = 0ULL;
                    const int target = gpuSemanticLiveSuccessor(c, product,
                            edge, true, &labels);
                    if (target >= 0
                            && c.componentStamp[target] == component) {
                        actions |= labels;
                        if (target == product) cycle = true;
                    }
                }
            }
            if (cycle && (states & c.as) == c.as
                    && (actions & c.aa) == c.aa
                    && (promises & c.allPromises) == c.allPromises) {
                if (!gpuSemanticLiveRecover(c, source, component,
                        memberCount)) c.witness[0] = -2;
                return;
            }
        }
    }
}

static bool gpuCsrCycleTrimActive(JNIEnv* env, GpuCsrCycleWorkspace* w,
        unsigned long long ea, unsigned long long aa,
        unsigned long long as) {
    cudaError_t error = cudaMemsetAsync(w->inDegree, 0,
            (size_t) w->vertices * sizeof(int), w->stream);
    if (error == cudaSuccess) error = cudaMemsetAsync(w->counts, 0,
            2 * sizeof(int), w->stream);
    if (gpuCsrCycleError(env, error, "semantic degree initialization")) {
        return false;
    }
    gpuCsrCycleDegreesKernel<<<(w->vertices + 127) / 128, 128, 0,
            w->stream>>>(w->vertices, w->rowFirst, w->rowLimit, w->targets,
            w->actionLabels, w->stateLabels, w->selfLabels, w->selfPresence,
            ea, aa, as, w->inDegree, w->outDegree, w->active,
            w->protectedSelf, true);
    gpuCsrCycleSeedKernel<<<(w->vertices + 127) / 128, 128, 0,
            w->stream>>>(w->vertices, w->inDegree, w->outDegree,
            w->protectedSelf, w->active, w->frontier[0], w->counts);
    int count = 0, slot = 0;
    error = cudaMemcpyAsync(&count, w->counts, sizeof(int),
            cudaMemcpyDeviceToHost, w->stream);
    if (error == cudaSuccess) error = cudaStreamSynchronize(w->stream);
    if (gpuCsrCycleError(env, error, "semantic trim seed")) return false;
    while (count > 0) {
        const int next = 1 - slot;
        error = cudaMemsetAsync(w->counts + next, 0, sizeof(int), w->stream);
        if (gpuCsrCycleError(env, error, "semantic trim reset")) return false;
        gpuCsrCyclePropagateKernel<<<(count + 127) / 128, 128, 0,
                w->stream>>>(w->frontier[slot], count, w->rowFirst,
                w->rowLimit, w->targets, w->actionLabels,
                w->incomingOffsets, w->incomingSources, w->incomingEdges,
                ea, w->protectedSelf, w->active, w->inDegree, w->outDegree,
                w->frontier[next], w->counts + next);
        error = cudaMemcpyAsync(&count, w->counts + next, sizeof(int),
                cudaMemcpyDeviceToHost, w->stream);
        if (error == cudaSuccess) error = cudaStreamSynchronize(w->stream);
        if (gpuCsrCycleError(env, error, "semantic trim")) return false;
        slot = next;
    }
    return true;
}

extern "C" JNIEXPORT jintArray JNICALL
Java_tlc2_tool_gpu_GPUCheckedKernel_csrCycleFilterAcceptingCycle(
        JNIEnv* env, jclass, jlong handle, jint initialCount,
        jintArray nextOffsetsArray, jintArray nextTargetsArray,
        jlongArray consistencyArray, jlongArray promisesArray,
        jlong allPromises, jlong ea, jlong aa, jlong as,
        jint maxWitnessStates) {
    GpuCsrCycleWorkspace* w = reinterpret_cast<GpuCsrCycleWorkspace*>(handle);
    if (w == NULL || !w->ready || nextOffsetsArray == NULL
            || nextTargetsArray == NULL || consistencyArray == NULL
            || promisesArray == NULL || maxWitnessStates <= 0
            || maxWitnessStates > 0x7ffffffb) {
        gpuCsrCycleInvalid(env, "invalid semantic liveness request");
        return NULL;
    }
    const int width = env->GetArrayLength(consistencyArray);
    const int promiseCount = env->GetArrayLength(promisesArray);
    const int offsetCount = env->GetArrayLength(nextOffsetsArray);
    const int targetCount = env->GetArrayLength(nextTargetsArray);
    if (width <= 0 || width > 64 || promiseCount != width
            || offsetCount != width + 1 || initialCount <= 0
            || initialCount > width) {
        gpuCsrCycleInvalid(env, "invalid semantic tableau dimensions");
        return NULL;
    }
    std::vector<jint> offsets(offsetCount), targets(targetCount);
    std::vector<jlong> consistency(width), promises(width);
    env->GetIntArrayRegion(nextOffsetsArray, 0, offsetCount, offsets.data());
    if (targetCount > 0) env->GetIntArrayRegion(nextTargetsArray, 0,
            targetCount, targets.data());
    env->GetLongArrayRegion(consistencyArray, 0, width, consistency.data());
    env->GetLongArrayRegion(promisesArray, 0, width, promises.data());
    bool valid = !env->ExceptionCheck() && offsets[0] == 0
            && offsets[width] == targetCount;
    for (int q = 0; valid && q < width; q++) {
        valid = offsets[q] <= offsets[q + 1];
    }
    for (int i = 0; valid && i < targetCount; i++) {
        valid = targets[i] >= 0 && targets[i] < width;
    }
    const long long productLong = (long long) w->vertices * width;
    if (!valid || productLong <= 0 || productLong > 0x7fffffffLL) {
        gpuCsrCycleInvalid(env, "semantic tableau product exceeds capacity");
        return NULL;
    }
    if (!gpuCsrCycleTrimActive(env, w, (unsigned long long) ea,
            (unsigned long long) aa, (unsigned long long) as)) return NULL;

    const int product = (int) productLong;
    size_t offset = 0;
    const size_t bytes = (size_t) product * (2U * sizeof(unsigned char)
            + 10U * sizeof(int) + sizeof(long long))
            + (size_t) (width + 1 + targetCount) * sizeof(int)
            + (size_t) width * 2U * sizeof(unsigned long long)
            + (size_t) (maxWitnessStates + 4) * sizeof(int) + 512U;
    size_t available = 0, total = 0;
    cudaError_t error = cudaMemGetInfo(&available, &total);
    if (gpuCsrCycleError(env, error, "semantic liveness capacity query")) {
        return NULL;
    }
    if (bytes > available - available / 5U) {
        jclass cls = env->FindClass("java/lang/OutOfMemoryError");
        if (cls != NULL) env->ThrowNew(cls,
                "GPU semantic tableau/SCC workspace exceeds available memory");
        return NULL;
    }
    GpuSemanticLiveAllocation allocation;
    error = cudaMalloc(&allocation.arena, bytes);
    if (gpuCsrCycleError(env, error, "semantic liveness allocation")) {
        return NULL;
    }
    GpuSemanticLiveControl& c = allocation.control;
    c.vertices = w->vertices; c.edges = w->edges; c.width = width;
    c.initialCount = initialCount; c.productCount = product;
    c.maxWitness = maxWitnessStates;
    c.rowFirst = w->rowFirst; c.rowLimit = w->rowLimit;
    c.targets = w->targets; c.selfPresence = w->selfPresence;
    c.initial = w->initial; c.stateLabels = w->stateLabels;
    c.selfLabels = w->selfLabels; c.actionLabels = w->actionLabels;
    c.active = w->active; c.allPromises = (unsigned long long) allPromises;
    c.ea = (unsigned long long) ea; c.aa = (unsigned long long) aa;
    c.as = (unsigned long long) as;
#define GPU_SEMANTIC_LIVE_SECTION(field, type, count) \
    c.field = gpuCsrCycleSection<type>(allocation.arena, &offset, (count))
    GPU_SEMANTIC_LIVE_SECTION(reachable, unsigned char, product);
    GPU_SEMANTIC_LIVE_SECTION(onStack, unsigned char, product);
    GPU_SEMANTIC_LIVE_SECTION(predecessor, int, product);
    GPU_SEMANTIC_LIVE_SECTION(queue, int, product);
    GPU_SEMANTIC_LIVE_SECTION(index, int, product);
    GPU_SEMANTIC_LIVE_SECTION(low, int, product);
    GPU_SEMANTIC_LIVE_SECTION(tarjanStack, int, product);
    GPU_SEMANTIC_LIVE_SECTION(frames, int, product);
    GPU_SEMANTIC_LIVE_SECTION(cursors, long long, product);
    GPU_SEMANTIC_LIVE_SECTION(members, int, product);
    GPU_SEMANTIC_LIVE_SECTION(componentStamp, int, product);
    GPU_SEMANTIC_LIVE_SECTION(workPredecessor, int, product);
    GPU_SEMANTIC_LIVE_SECTION(workStamp, int, product);
    GPU_SEMANTIC_LIVE_SECTION(tableauOffsets, int, width + 1);
    GPU_SEMANTIC_LIVE_SECTION(tableauTargets, int, targetCount);
    GPU_SEMANTIC_LIVE_SECTION(consistency, unsigned long long, width);
    GPU_SEMANTIC_LIVE_SECTION(promises, unsigned long long, width);
    GPU_SEMANTIC_LIVE_SECTION(witness, int, maxWitnessStates + 4);
#undef GPU_SEMANTIC_LIVE_SECTION
    if (offset > bytes) {
        gpuCsrCycleInvalid(env, "semantic liveness workspace layout overflow");
        return NULL;
    }
    error = cudaMemcpyAsync(const_cast<int*>(c.tableauOffsets),
            offsets.data(), (size_t) (width + 1) * sizeof(int),
            cudaMemcpyHostToDevice, w->stream);
    if (error == cudaSuccess && targetCount > 0) {
        error = cudaMemcpyAsync(const_cast<int*>(c.tableauTargets),
                targets.data(), (size_t) targetCount * sizeof(int),
                cudaMemcpyHostToDevice, w->stream);
    }
    if (error == cudaSuccess) error = cudaMemcpyAsync(
            const_cast<unsigned long long*>(c.consistency),
            consistency.data(), (size_t) width * sizeof(unsigned long long),
            cudaMemcpyHostToDevice, w->stream);
    if (error == cudaSuccess) error = cudaMemcpyAsync(
            const_cast<unsigned long long*>(c.promises), promises.data(),
            (size_t) width * sizeof(unsigned long long),
            cudaMemcpyHostToDevice, w->stream);
    if (gpuCsrCycleError(env, error, "semantic tableau upload")) return NULL;
    gpuSemanticLiveCheckKernel<<<1, 1, 0, w->stream>>>(c);
    int header[4] = { -1, 0, 0, 0 };
    error = cudaMemcpyAsync(header, c.witness, sizeof(header),
            cudaMemcpyDeviceToHost, w->stream);
    if (error == cudaSuccess) error = cudaStreamSynchronize(w->stream);
    if (gpuCsrCycleError(env, error, "semantic tableau/SCC")) return NULL;
    if (header[0] == -2) {
        gpuCsrCycleInvalid(env,
                "GPU semantic counterexample exceeds witness capacity");
        return NULL;
    }
    if (header[0] != 0 && header[0] != 1) {
        gpuCsrCycleInvalid(env, "invalid GPU semantic liveness result status");
        return NULL;
    }
    if (header[0] == 0) {
        jintArray none = env->NewIntArray(1);
        const jint zero = 0;
        if (none != NULL) env->SetIntArrayRegion(none, 0, 1, &zero);
        return none;
    }
    const long long resultLong = 4LL + header[1] + header[2];
    if (header[1] <= 0 || header[2] <= 1
            || resultLong > maxWitnessStates + 4LL) {
        gpuCsrCycleInvalid(env, "invalid GPU semantic liveness witness");
        return NULL;
    }
    const int resultCount = (int) resultLong;
    std::vector<jint> result(resultCount);
    error = cudaMemcpy(result.data(), c.witness,
            (size_t) resultCount * sizeof(int), cudaMemcpyDeviceToHost);
    if (gpuCsrCycleError(env, error, "semantic witness download")) return NULL;
    jintArray output = env->NewIntArray(resultCount);
    if (output != NULL) env->SetIntArrayRegion(output, 0, resultCount,
            result.data());
    return output;
}

extern "C" JNIEXPORT void JNICALL
Java_tlc2_tool_gpu_GPUCheckedKernel_csrCycleFilterDestroy(JNIEnv*, jclass, jlong handle) {
    delete reinterpret_cast<GpuCsrCycleWorkspace*>(handle);
}


// Generic TLA+ semantic value ABI. Java side emits a flat long heap where each
// object starts with a header word: tag[63:56], arity[55:32], aux[31:0].
// Compound payload words store child heap offsets; primitive payload words store
// immediate values or stable symbol ids. This is the base layer for the
// generic GPU IR evaluator and resident frontier.
static const int GPU_TLA_TAG_NULL = 0;
static const int GPU_TLA_TAG_BOOL = 1;
static const int GPU_TLA_TAG_INT = 2;
static const int GPU_TLA_TAG_MODEL = 3;
static const int GPU_TLA_TAG_TUPLE = 4;
static const int GPU_TLA_TAG_SET_ENUM = 5;
static const int GPU_TLA_TAG_FCN_RCD = 6;
static const int GPU_TLA_TAG_RECORD = 7;
static const int GPU_TLA_TAG_INTERVAL = 8;
static const int GPU_TLA_TAG_STRING = 9;
static const int GPU_TLA_TAG_OPAQUE = 255;

static const unsigned int GPU_TLA_SET_UNIQUE = 1U;
static const int GPU_TLA_FCN_DOMAIN_EXPLICIT = 0;
static const int GPU_TLA_FCN_DOMAIN_INTERVAL = 1;
static const size_t GPU_TLA_DEFAULT_STACK_BYTES = 65536;

struct GpuTlaValueRef {
    const long long* heap;
    int offset;
};

// Opt-in semantic backend metadata.  Host vectors are populated by
// semanticBackendPrepare and copied into checked-only device storage from
// genericFrontierInit.  No symbol below is referenced by legacy-fast.
static bool gSemanticPendingEnabled = false;
// VIEW metadata belongs to this backend instance. No buffers are allocated for
// ordinary full-state identities. Constants use the existing fixed IR prefix.
static int gSemanticViewMode = 0;
static int gSemanticIdentityMode = 0;
static constexpr int GPU_IDENTITY_NEW_LEGACY64 = 4;

static bool semanticIdentitySupported(int mode) {
    return (mode >= 0 && mode <= 2) || mode == GPU_IDENTITY_NEW_LEGACY64;
}

__host__ __device__ static bool semanticIdentitySingleKey(int mode) {
    return mode == 2 || mode == GPU_IDENTITY_NEW_LEGACY64;
}
static bool gSemanticIdentityConfigured = false;
static bool gSemanticIdentityStarted = false;
static int gSemanticPendingIdentityMode = 0;
static bool gSemanticIdentityPrepared = false;
static size_t gSemanticVisitedAllocatedBytes = 0;
static int gSemanticVisitedAllocations = 0;
static int gSemanticVisitedFailAfter = -1;
__device__ int dSemanticIdentityMode = 0;
struct FiniteStateDictionary {
    const long long* heap;
    const int* roots;
    const int* starts;
    int variables;
};
__device__ FiniteStateDictionary dFiniteStateDictionary;
struct FiniteStateDomainFailure {
    int variable;
    int roots[128];
};
__device__ FiniteStateDomainFailure dFiniteStateDomainFailure;
static long long* gFiniteStateHeap = NULL;
static int* gFiniteStateRoots = NULL;
static int* gFiniteStateStarts = NULL;
static bool gpuSegmentReportFiniteStateFailure(int heapTop);
__device__ bool dLegacy64KeyOnly = false;
constexpr int fingerprintOrderCacheSlots = 4096;
constexpr int fingerprintOrderCacheEntries = 32;
struct FingerprintOrderCacheEntry {
    unsigned long long key;
    int count;
    int indices[fingerprintOrderCacheEntries];
};
static FingerprintOrderCacheEntry* gFingerprintOrderCache = nullptr;
__device__ FingerprintOrderCacheEntry* dFingerprintOrderCache = nullptr;
__device__ const long long* dFingerprintOrderHeap = nullptr;
__device__ int dFingerprintOrderLimit = 0;
#ifdef TLC_INVARIANT_DIAGNOSTICS
__device__ unsigned long long fingerprintOrderCandidates, fingerprintOrderHits;
__device__ unsigned long long projectedCandidates, projectedWaves, cooperativeWaves;
__device__ unsigned long long plannedNextCandidates;
#endif

__global__ void resetFingerprintOrderCache(const long long* heap, int limit) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot == 0) {
        dFingerprintOrderHeap = heap;
        dFingerprintOrderLimit = limit;
    }
    dFingerprintOrderCache[slot].key = 0;
}

__device__ int* dFingerprintSortWords = NULL;
__device__ int dFingerprintSortStride = 0;
__device__ int dFingerprintSortSlots = 0;
__device__ int dFingerprintTraversalError = 0;
__device__ bool dFingerprintTraversalTrace = false;
__device__ unsigned long long dFingerprintTraversalHits[2];
static int* gFingerprintSortWords = NULL;
static int gFingerprintSortStride = 0;
static int gFingerprintSortSlots = 0;
static int gPendingFingerprintSortStride = 0;
static bool gPendingFingerprintTraversalTrace = false;
static int* gSemanticViewVariables = NULL;
static long long* gSemanticViewProgram = NULL;
static std::vector<long long> gSemanticViewConstants;
__device__ int dSemanticViewMode = 0;
__device__ int dSemanticViewCount = 0;
__device__ int* dSemanticViewVariables = NULL;
__device__ long long* dSemanticViewProgram = NULL;
__device__ int dSemanticViewProgramWords = 0;
__device__ int* dSemanticViewHeapTop = NULL;
__device__ int dSemanticViewHeapWords = 0;
static int gSemanticPendingModelCount = 0;
static int gSemanticPendingPermutationCount = 0;
static int gSemanticPendingPageShift = 20;
static unsigned long long gSemanticPendingFpPolynomial = 0ULL;
static int gSemanticPendingInvariantExprFirst = -1;
static int gSemanticPendingSnapshotOrdinal = -1;
static int gSemanticPendingOpsVariable = -1;
static int gSemanticPendingNoValModel = -1;
static int gSemanticPendingSnapshotCacheCapacity = 0;
static unsigned long long gSemanticPendingOperationField = 0ULL;
static unsigned long long gSemanticPendingKeyField = 0ULL;
static unsigned long long gSemanticPendingValueField = 0ULL;
static unsigned long long gSemanticPendingReadString = 0ULL;
static unsigned long long gSemanticPendingWriteString = 0ULL;
static std::vector<int> gSemanticPendingPermutations;
static std::vector<unsigned long long> gSemanticPendingModelStrings;
static std::vector<int> gSemanticPendingModelTypes;
static std::vector<unsigned long long> gSemanticPendingStringIds;
static std::vector<int> gSemanticPendingStringTokens;
static std::vector<int> gSemanticPendingStringOffsets;
static std::vector<unsigned short> gSemanticPendingStringChars;
static std::vector<int> gSemanticPendingInvariantOrdinals;

static int* gSemanticPermutationMap = NULL;
static unsigned long long* gSemanticModelStrings = NULL;
static int* gSemanticModelTypes = NULL;
static unsigned long long* gSemanticStringIds = NULL;
static int* gSemanticStringTokens = NULL;
static int* gSemanticStringOffsets = NULL;
static unsigned short* gSemanticStringChars = NULL;
static int* gSemanticInvariantOrdinals = NULL;
static unsigned long long** gSemanticVisitedKeyPages = NULL;
static unsigned long long** gSemanticVisitedDigestPages = NULL;
static int** gSemanticVisitedIdPages = NULL;
static std::vector<unsigned long long*> gSemanticVisitedKeyPageHost;
static std::vector<unsigned long long*> gSemanticVisitedDigestPageHost;
static std::vector<int*> gSemanticVisitedIdPageHost;
// Page directories also index slabs; only the slab bases own allocations.
static std::vector<void*> gSemanticVisitedSlabs;
static int* gSemanticNextStableId = NULL;
static unsigned long long* gSemanticSnapshotCacheKeys = NULL;
static unsigned long long* gSemanticSnapshotCacheDigests = NULL;
static int* gSemanticSnapshotCacheValues = NULL;

__constant__ unsigned long long cSemanticFpTable[256];
__device__ int dSemanticEnabled = 0;
__device__ bool dResumableVisitedProbe = false;
#ifdef TLC_VISITED_DIAGNOSTICS
struct VisitedProbeCounters {
    unsigned long long earlyHits, probes, cas, resumed, resumedPastSlot;
    unsigned long long stagedEdges, targetFingerprints, sourceFingerprints, searches, maxProbe;
};
__device__ VisitedProbeCounters dVisitedProbeCounters;
#endif
__device__ int dSemanticModelCount = 0;
__device__ int dSemanticPermutationCount = 0;
__device__ int dSemanticStringCount = 0;
__device__ int dSemanticPageShift = 20;
__device__ int dSemanticPageMask = (1 << 20) - 1;
__device__ int dSemanticVisitedCapacity = 0;
__device__ int dSemanticInvariantExprFirst = -1;
__device__ int dSemanticInvariantCount = 0;
__device__ int dSemanticSnapshotOrdinal = -1;
__device__ int dSemanticOpsVariable = -1;
__device__ int dSemanticNoValModel = -1;
__device__ int dSemanticSnapshotCacheCapacity = 0;
__device__ unsigned long long dSemanticFpPolynomial = 0ULL;
__device__ unsigned long long dSemanticOperationField = 0ULL;
__device__ unsigned long long dSemanticKeyField = 0ULL;
__device__ unsigned long long dSemanticValueField = 0ULL;
__device__ unsigned long long dSemanticReadString = 0ULL;
__device__ unsigned long long dSemanticWriteString = 0ULL;
__device__ int* dSemanticPermutationMap = NULL;
__device__ unsigned long long* dSemanticModelStrings = NULL;
__device__ int* dSemanticModelTypes = NULL;
__device__ unsigned long long* dSemanticStringIds = NULL;
__device__ int* dSemanticStringTokens = NULL;
__device__ int* dSemanticStringOffsets = NULL;
__device__ unsigned short* dSemanticStringChars = NULL;
__device__ int* dSemanticInvariantOrdinals = NULL;
__device__ unsigned long long** dSemanticVisitedKeyPages = NULL;
__device__ unsigned long long** dSemanticVisitedDigestPages = NULL;
__device__ int** dSemanticVisitedIdPages = NULL;
__device__ int* dSemanticNextStableId = NULL;
__device__ unsigned long long* dSemanticSnapshotCacheKeys = NULL;
__device__ unsigned long long* dSemanticSnapshotCacheDigests = NULL;
__device__ int* dSemanticSnapshotCacheValues = NULL;

__host__ __device__ __forceinline__ int gpuTlaTag(long long header) {
    return (int) ((((unsigned long long) header) >> 56) & 0xffULL);
}

__host__ __device__ __forceinline__ int gpuTlaArity(long long header) {
    return (int) ((((unsigned long long) header) >> 32) & 0x00ffffffULL);
}

__host__ __device__ __forceinline__ unsigned int gpuTlaAux(long long header) {
    return (unsigned int) (((unsigned long long) header) & 0xffffffffULL);
}

__host__ __device__ __forceinline__ long long gpuTlaMakeHeader(int tag, int arity, unsigned int aux) {
    return (long long) ((((unsigned long long) (tag & 0xff)) << 56)
            | (((unsigned long long) (arity & 0x00ffffff)) << 32)
            | ((unsigned long long) aux));
}

__host__ __device__ __forceinline__ long long gpuTlaHeader(const GpuTlaValueRef v) {
    return v.heap[v.offset];
}

__host__ __device__ __forceinline__ GpuTlaValueRef gpuTlaChild(const GpuTlaValueRef v, int index) {
    GpuTlaValueRef child;
    child.heap = v.heap;
    child.offset = (int) v.heap[v.offset + 1 + index];
    return child;
}


__host__ __device__ bool gpuTlaEquals(const GpuTlaValueRef a, const GpuTlaValueRef b);
__device__ __noinline__ bool newLegacyEqual(GpuTlaValueRef left, GpuTlaValueRef right);
__host__ __device__ bool gpuTlaMember(const GpuTlaValueRef elem, const GpuTlaValueRef set);
__host__ __device__ bool gpuTlaFcnApply(const GpuTlaValueRef fcn, const GpuTlaValueRef arg, GpuTlaValueRef* out);
__host__ __device__ unsigned long long gpuTlaFingerprint(const GpuTlaValueRef v);

__host__ __device__ __forceinline__ long long gpuTlaPayload(const GpuTlaValueRef v, int index) {
    return v.heap[v.offset + 1 + index];
}

__host__ __device__ __forceinline__ int gpuTlaSignedAux(long long header) {
    return (int) gpuTlaAux(header);
}

__host__ __device__ __forceinline__ bool gpuTlaRecordFieldMatches(long long fieldId, const GpuTlaValueRef key) {
    const long long kh = gpuTlaHeader(key);
    const int tag = gpuTlaTag(kh);
    if (tag == GPU_TLA_TAG_STRING) return fieldId == gpuTlaPayload(key, 0);
    if (tag == GPU_TLA_TAG_OPAQUE) return ((unsigned int) fieldId) == gpuTlaAux(kh);
    return false;
}

__host__ __device__ __forceinline__ unsigned long long gpuTlaMix64(unsigned long long x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

__host__ __device__ __forceinline__ unsigned long long gpuTlaTagSalt(int tag) {
    return 0x9e3779b97f4a7c15ULL ^ ((unsigned long long) tag * 0x100000001b3ULL);
}

__host__ __device__ __forceinline__ unsigned long long gpuTlaFoldCommutative(unsigned long long seed,
        unsigned long long sum, unsigned long long xors, int arity) {
    const unsigned long long rotated = (xors << 17) | (xors >> 47);
    return gpuTlaMix64(seed ^ gpuTlaMix64(sum + 0x9e3779b97f4a7c15ULL)
            ^ rotated ^ ((unsigned long long) arity << 48));
}

__host__ __device__ __forceinline__ int gpuTlaIntervalSize(const GpuTlaValueRef interval) {
    const int low = (int) gpuTlaPayload(interval, 0);
    const int high = (int) gpuTlaPayload(interval, 1);
    return high < low ? 0 : high - low + 1;
}

__host__ __device__ __forceinline__ bool gpuTlaIsMapping(int tag) {
    return tag == GPU_TLA_TAG_TUPLE || tag == GPU_TLA_TAG_FCN_RCD || tag == GPU_TLA_TAG_RECORD;
}

__host__ __device__ bool gpuTlaTupleEqualsFcnInterval(const GpuTlaValueRef tuple, const GpuTlaValueRef fcn) {
    const int tupleArity = gpuTlaArity(gpuTlaHeader(tuple));
    const int fcnArity = gpuTlaArity(gpuTlaHeader(fcn));
    if (gpuTlaAux(gpuTlaHeader(fcn)) != GPU_TLA_FCN_DOMAIN_INTERVAL || tupleArity != fcnArity) return false;
    const int low = (int) gpuTlaPayload(fcn, 0);
    const int high = (int) gpuTlaPayload(fcn, 1);
    if (low != 1 || high != tupleArity) return false;
    for (int i = 0; i < tupleArity; i++) {
        GpuTlaValueRef fcnValue;
        fcnValue.heap = fcn.heap;
        fcnValue.offset = (int) gpuTlaPayload(fcn, 2 + i);
        if (!gpuTlaEquals(gpuTlaChild(tuple, i), fcnValue)) return false;
    }
    return true;
}

__host__ __device__ bool gpuTlaIntervalEqualsSet(const GpuTlaValueRef interval, const GpuTlaValueRef set) {
    const int setArity = gpuTlaArity(gpuTlaHeader(set));
    if (gpuTlaIntervalSize(interval) != setArity) return false;
    for (int i = 0; i < setArity; i++) {
        if (!gpuTlaMember(gpuTlaChild(set, i), interval)) return false;
    }
    return true;
}

__host__ __device__ __forceinline__ bool gpuTlaEqualIntervalEndpoints(
        const GpuTlaValueRef a, const GpuTlaValueRef b) {
    const long long lowA = gpuTlaPayload(a, 0), highA = gpuTlaPayload(a, 1);
    const long long lowB = gpuTlaPayload(b, 0), highB = gpuTlaPayload(b, 1);
#ifdef __CUDA_ARCH__
    // Function application must accept any empty interval as a key for the
    // retained representative of a deduplicated empty domain member.
    if (dSemanticIdentityMode == GPU_IDENTITY_NEW_LEGACY64 && highA < lowA && highB < lowB) return true;
#endif
    return lowA == lowB && highA == highB;
}

// Keep recursive composite comparisons behind a stable device call boundary.
// Inlining clones into both IR variants can exceed the existing thread stack.
__host__ __device__ __noinline__ bool gpuTlaEquals(const GpuTlaValueRef a, const GpuTlaValueRef b) {
#ifdef __CUDA_ARCH__
    if (dSemanticIdentityMode == GPU_IDENTITY_NEW_LEGACY64) return newLegacyEqual(a, b);
#endif
    const long long ah = gpuTlaHeader(a);
    const long long bh = gpuTlaHeader(b);
    const int at = gpuTlaTag(ah);
    const int bt = gpuTlaTag(bh);

    if (at != bt) {
        if (at == GPU_TLA_TAG_INTERVAL && bt == GPU_TLA_TAG_SET_ENUM) return gpuTlaIntervalEqualsSet(a, b);
        if (at == GPU_TLA_TAG_SET_ENUM && bt == GPU_TLA_TAG_INTERVAL) return gpuTlaIntervalEqualsSet(b, a);
        if (at == GPU_TLA_TAG_TUPLE && bt == GPU_TLA_TAG_FCN_RCD) return gpuTlaTupleEqualsFcnInterval(a, b);
        if (at == GPU_TLA_TAG_FCN_RCD && bt == GPU_TLA_TAG_TUPLE) return gpuTlaTupleEqualsFcnInterval(b, a);
        return false;
    }

    const int arity = gpuTlaArity(ah);
    if (arity != gpuTlaArity(bh)) return false;

    switch (at) {
    case GPU_TLA_TAG_NULL:
    case GPU_TLA_TAG_BOOL:
    case GPU_TLA_TAG_INT:
        return ah == bh;
    case GPU_TLA_TAG_STRING:
        return gpuTlaPayload(a, 0) == gpuTlaPayload(b, 0);
    case GPU_TLA_TAG_MODEL:
        return ah == bh && gpuTlaPayload(a, 0) == gpuTlaPayload(b, 0) && gpuTlaPayload(a, 1) == gpuTlaPayload(b, 1);
    case GPU_TLA_TAG_INTERVAL:
        return gpuTlaEqualIntervalEndpoints(a, b);
    case GPU_TLA_TAG_TUPLE:
        for (int i = 0; i < arity; i++) {
            if (!gpuTlaEquals(gpuTlaChild(a, i), gpuTlaChild(b, i))) return false;
        }
        return true;
    case GPU_TLA_TAG_SET_ENUM:
        for (int i = 0; i < arity; i++) {
            if (!gpuTlaMember(gpuTlaChild(a, i), b)) return false;
        }
        return true;
    case GPU_TLA_TAG_FCN_RCD:
        if (gpuTlaAux(ah) != gpuTlaAux(bh)) return false;
        if (gpuTlaAux(ah) == GPU_TLA_FCN_DOMAIN_INTERVAL) {
            if (gpuTlaPayload(a, 0) != gpuTlaPayload(b, 0) || gpuTlaPayload(a, 1) != gpuTlaPayload(b, 1)) return false;
            for (int i = 0; i < arity; i++) {
                GpuTlaValueRef av;
                av.heap = a.heap;
                av.offset = (int) gpuTlaPayload(a, 2 + i);
                GpuTlaValueRef bv;
                bv.heap = b.heap;
                bv.offset = (int) gpuTlaPayload(b, 2 + i);
                if (!gpuTlaEquals(av, bv)) return false;
            }
            return true;
        }
        if (gpuTlaAux(ah) != GPU_TLA_FCN_DOMAIN_EXPLICIT) return false;
        for (int i = 0; i < arity; i++) {
            GpuTlaValueRef ad;
            ad.heap = a.heap;
            ad.offset = (int) gpuTlaPayload(a, i);
            GpuTlaValueRef av;
            av.heap = a.heap;
            av.offset = (int) gpuTlaPayload(a, arity + i);
            bool found = false;
            for (int j = 0; j < arity; j++) {
                GpuTlaValueRef bd;
                bd.heap = b.heap;
                bd.offset = (int) gpuTlaPayload(b, j);
                if (!gpuTlaEquals(ad, bd)) continue;
                GpuTlaValueRef bv;
                bv.heap = b.heap;
                bv.offset = (int) gpuTlaPayload(b, arity + j);
                if (!gpuTlaEquals(av, bv)) return false;
                found = true;
                break;
            }
            if (!found) return false;
        }
        return true;
    case GPU_TLA_TAG_RECORD:
        for (int i = 0; i < arity; i++) {
            const long long field = gpuTlaPayload(a, i);
            GpuTlaValueRef av;
            av.heap = a.heap;
            av.offset = (int) gpuTlaPayload(a, arity + i);
            bool found = false;
            for (int j = 0; j < arity; j++) {
                if (field != gpuTlaPayload(b, j)) continue;
                GpuTlaValueRef bv;
                bv.heap = b.heap;
                bv.offset = (int) gpuTlaPayload(b, arity + j);
                if (!gpuTlaEquals(av, bv)) return false;
                found = true;
                break;
            }
            if (!found) return false;
        }
        return true;
    case GPU_TLA_TAG_OPAQUE:
        return ah == bh && gpuTlaPayload(a, 0) == gpuTlaPayload(b, 0);
    default:
        return false;
    }
}

// Avoid entering the recursive equality routine for leaf values. Besides being
// cheaper, this keeps the IR evaluator's large live frame out of a recursive
// device call for common guards such as x = 1.
__host__ __device__ __forceinline__ bool gpuTlaTryLeafEquals(
        const GpuTlaValueRef a, const GpuTlaValueRef b, bool* handled) {
    const long long ah = gpuTlaHeader(a);
    const long long bh = gpuTlaHeader(b);
    const int at = gpuTlaTag(ah);
    const int bt = gpuTlaTag(bh);
    if (at != bt) {
        if ((at == GPU_TLA_TAG_INTERVAL && bt == GPU_TLA_TAG_SET_ENUM)
                || (at == GPU_TLA_TAG_SET_ENUM && bt == GPU_TLA_TAG_INTERVAL)
                || (at == GPU_TLA_TAG_TUPLE && bt == GPU_TLA_TAG_FCN_RCD)
                || (at == GPU_TLA_TAG_FCN_RCD && bt == GPU_TLA_TAG_TUPLE)
#ifdef __CUDA_ARCH__
                || (gpuTlaIsMapping(at) && gpuTlaIsMapping(bt)
                        && dSemanticIdentityMode == GPU_IDENTITY_NEW_LEGACY64)
#endif
                ) {
            *handled = false;
            return false;
        }
        *handled = true;
        return false;
    }
    *handled = true;
    switch (at) {
    case GPU_TLA_TAG_NULL:
    case GPU_TLA_TAG_BOOL:
    case GPU_TLA_TAG_INT:
        return ah == bh;
    case GPU_TLA_TAG_STRING:
        return gpuTlaPayload(a, 0) == gpuTlaPayload(b, 0);
    case GPU_TLA_TAG_MODEL:
        return ah == bh && gpuTlaPayload(a, 0) == gpuTlaPayload(b, 0)
                && gpuTlaPayload(a, 1) == gpuTlaPayload(b, 1);
    case GPU_TLA_TAG_INTERVAL:
        return gpuTlaEqualIntervalEndpoints(a, b);
    case GPU_TLA_TAG_OPAQUE:
        return ah == bh && gpuTlaPayload(a, 0) == gpuTlaPayload(b, 0);
    default:
        *handled = false;
        return false;
    }
}

__host__ __device__ __forceinline__ bool gpuTlaEqualsDispatch(
        const GpuTlaValueRef a, const GpuTlaValueRef b) {
    bool handled = false;
    const bool equal = gpuTlaTryLeafEquals(a, b, &handled);
    return handled ? equal : gpuTlaEquals(a, b);
}

__host__ __device__ bool gpuTlaMember(const GpuTlaValueRef elem, const GpuTlaValueRef set) {
    const long long sh = gpuTlaHeader(set);
    const int st = gpuTlaTag(sh);
    if (st == GPU_TLA_TAG_SET_ENUM) {
        const int arity = gpuTlaArity(sh);
        for (int i = 0; i < arity; i++) {
            if (gpuTlaEqualsDispatch(elem, gpuTlaChild(set, i))) return true;
        }
        return false;
    }
    if (st == GPU_TLA_TAG_INTERVAL) {
        if (gpuTlaTag(gpuTlaHeader(elem)) != GPU_TLA_TAG_INT) return false;
        const int x = gpuTlaSignedAux(gpuTlaHeader(elem));
        const int low = (int) gpuTlaPayload(set, 0);
        const int high = (int) gpuTlaPayload(set, 1);
        return x >= low && x <= high;
    }
    return false;
}

__host__ __device__ bool gpuTlaFcnApply(const GpuTlaValueRef fcn, const GpuTlaValueRef arg, GpuTlaValueRef* out) {
    const long long fh = gpuTlaHeader(fcn);
    const int ft = gpuTlaTag(fh);
    const int arity = gpuTlaArity(fh);
    out->heap = fcn.heap;
    out->offset = -1;

    if (ft == GPU_TLA_TAG_TUPLE) {
        if (gpuTlaTag(gpuTlaHeader(arg)) != GPU_TLA_TAG_INT) return false;
        const int index = gpuTlaSignedAux(gpuTlaHeader(arg));
        if (index < 1 || index > arity) return false;
        *out = gpuTlaChild(fcn, index - 1);
        return true;
    }

    if (ft == GPU_TLA_TAG_RECORD) {
        for (int i = 0; i < arity; i++) {
            if (!gpuTlaRecordFieldMatches(gpuTlaPayload(fcn, i), arg)) continue;
            out->offset = (int) gpuTlaPayload(fcn, arity + i);
            return true;
        }
        return false;
    }

    if (ft != GPU_TLA_TAG_FCN_RCD) return false;

    if (gpuTlaAux(fh) == GPU_TLA_FCN_DOMAIN_INTERVAL) {
        if (gpuTlaTag(gpuTlaHeader(arg)) != GPU_TLA_TAG_INT) return false;
        const int x = gpuTlaSignedAux(gpuTlaHeader(arg));
        const int low = (int) gpuTlaPayload(fcn, 0);
        const int high = (int) gpuTlaPayload(fcn, 1);
        if (x < low || x > high) return false;
        out->offset = (int) gpuTlaPayload(fcn, 2 + (x - low));
        return true;
    }

    if (gpuTlaAux(fh) != GPU_TLA_FCN_DOMAIN_EXPLICIT) return false;

    for (int i = 0; i < arity; i++) {
        GpuTlaValueRef domain;
        domain.heap = fcn.heap;
        domain.offset = (int) gpuTlaPayload(fcn, i);
        if (!gpuTlaEqualsDispatch(domain, arg)) continue;
        out->offset = (int) gpuTlaPayload(fcn, arity + i);
        return true;
    }
    return false;
}

__host__ __device__ unsigned long long gpuTlaFingerprint(const GpuTlaValueRef v) {
    const long long h = gpuTlaHeader(v);
    const int tag = gpuTlaTag(h);
    const int arity = gpuTlaArity(h);
    const auto identityHeader = (unsigned long long)h
            & ~(tag == GPU_TLA_TAG_SET_ENUM ? (unsigned long long)GPU_TLA_SET_UNIQUE : 0ULL);
    unsigned long long fp = gpuTlaMix64(gpuTlaTagSalt(tag) ^ identityHeader);

    switch (tag) {
    case GPU_TLA_TAG_NULL:
    case GPU_TLA_TAG_BOOL:
    case GPU_TLA_TAG_INT:
        return fp;
    case GPU_TLA_TAG_STRING:
        return gpuTlaMix64(fp ^ gpuTlaMix64((unsigned long long) gpuTlaPayload(v, 0)));
    case GPU_TLA_TAG_MODEL:
    case GPU_TLA_TAG_INTERVAL:
        for (int i = 0; i < 2; i++) fp ^= gpuTlaMix64((unsigned long long) gpuTlaPayload(v, i) + ((unsigned long long) i << 32));
        return gpuTlaMix64(fp);
    case GPU_TLA_TAG_OPAQUE:
        fp ^= gpuTlaMix64((unsigned long long) gpuTlaPayload(v, 0));
        return gpuTlaMix64(fp);
    case GPU_TLA_TAG_TUPLE:
        for (int i = 0; i < arity; i++) {
            fp ^= gpuTlaMix64(gpuTlaFingerprint(gpuTlaChild(v, i)) + 0x9e3779b97f4a7c15ULL + ((unsigned long long) i << 32));
        }
        return gpuTlaMix64(fp);
    case GPU_TLA_TAG_SET_ENUM: {
        unsigned long long sum = 0ULL;
        unsigned long long xors = 0ULL;
        for (int i = 0; i < arity; i++) {
            const unsigned long long child = gpuTlaFingerprint(gpuTlaChild(v, i));
            sum += child;
            xors ^= gpuTlaMix64(child + 0x517cc1b727220a95ULL);
        }
        return gpuTlaFoldCommutative(fp, sum, xors, arity);
    }
    case GPU_TLA_TAG_FCN_RCD: {
        if (gpuTlaAux(h) == GPU_TLA_FCN_DOMAIN_INTERVAL) {
            fp ^= gpuTlaMix64((unsigned long long) gpuTlaPayload(v, 0));
            fp ^= gpuTlaMix64((unsigned long long) gpuTlaPayload(v, 1) + 1ULL);
            for (int i = 0; i < arity; i++) {
                GpuTlaValueRef val;
                val.heap = v.heap;
                val.offset = (int) gpuTlaPayload(v, 2 + i);
                fp ^= gpuTlaMix64(gpuTlaFingerprint(val) + ((unsigned long long) i << 32));
            }
            return gpuTlaMix64(fp);
        }
        if (gpuTlaAux(h) != GPU_TLA_FCN_DOMAIN_EXPLICIT) return fp;
        unsigned long long sum = 0ULL;
        unsigned long long xors = 0ULL;
        for (int i = 0; i < arity; i++) {
            GpuTlaValueRef domain;
            domain.heap = v.heap;
            domain.offset = (int) gpuTlaPayload(v, i);
            GpuTlaValueRef val;
            val.heap = v.heap;
            val.offset = (int) gpuTlaPayload(v, arity + i);
            const unsigned long long pair = gpuTlaMix64(gpuTlaFingerprint(domain) ^ gpuTlaMix64(gpuTlaFingerprint(val) + 0x94d049bb133111ebULL));
            sum += pair;
            xors ^= pair;
        }
        return gpuTlaFoldCommutative(fp, sum, xors, arity);
    }
    case GPU_TLA_TAG_RECORD: {
        unsigned long long sum = 0ULL;
        unsigned long long xors = 0ULL;
        for (int i = 0; i < arity; i++) {
            GpuTlaValueRef val;
            val.heap = v.heap;
            val.offset = (int) gpuTlaPayload(v, arity + i);
            const unsigned long long pair = gpuTlaMix64((unsigned long long) gpuTlaPayload(v, i) ^ gpuTlaFingerprint(val));
            sum += pair;
            xors ^= pair;
        }
        return gpuTlaFoldCommutative(fp, sum, xors, arity);
    }
    default:
        return fp;
    }
}

__device__ __forceinline__ bool gpuTlaLeafFingerprint(
        const GpuTlaValueRef v, long long h, unsigned long long* out) {
    const int tag = gpuTlaTag(h);
    unsigned long long fp = gpuTlaMix64(gpuTlaTagSalt(tag) ^ (unsigned long long) h);
    switch (tag) {
    case GPU_TLA_TAG_NULL:
    case GPU_TLA_TAG_BOOL:
    case GPU_TLA_TAG_INT:
        *out = fp;
        return true;
    case GPU_TLA_TAG_STRING:
        *out = gpuTlaMix64(fp ^ gpuTlaMix64((unsigned long long) gpuTlaPayload(v, 0)));
        return true;
    case GPU_TLA_TAG_MODEL:
    case GPU_TLA_TAG_INTERVAL:
        for (int i = 0; i < 2; i++) {
            fp ^= gpuTlaMix64((unsigned long long) gpuTlaPayload(v, i)
                    + ((unsigned long long) i << 32));
        }
        *out = gpuTlaMix64(fp);
        return true;
    case GPU_TLA_TAG_OPAQUE:
        fp ^= gpuTlaMix64((unsigned long long) gpuTlaPayload(v, 0));
        *out = gpuTlaMix64(fp);
        return true;
    default:
        return false;
    }
}

__device__ __forceinline__ bool gpuTlaLeafFingerprint(
        const GpuTlaValueRef v, unsigned long long* out) {
    return gpuTlaLeafFingerprint(v, gpuTlaHeader(v), out);
}

__device__ __noinline__ bool gpuTlaShallowFingerprint(
        const GpuTlaValueRef v, unsigned long long* out) {
    if (gpuTlaLeafFingerprint(v, out)) return true;
    const long long h = gpuTlaHeader(v);
    const int tag = gpuTlaTag(h);
    const int arity = gpuTlaArity(h);
    const auto identityHeader = (unsigned long long)h
            & ~(tag == GPU_TLA_TAG_SET_ENUM ? (unsigned long long)GPU_TLA_SET_UNIQUE : 0ULL);
    unsigned long long fp = gpuTlaMix64(gpuTlaTagSalt(tag) ^ identityHeader);
    if (tag == GPU_TLA_TAG_TUPLE) {
        for (int i = 0; i < arity; i++) {
            unsigned long long child = 0ULL;
            if (!gpuTlaLeafFingerprint(gpuTlaChild(v, i), &child)) return false;
            fp ^= gpuTlaMix64(child + 0x9e3779b97f4a7c15ULL
                    + ((unsigned long long) i << 32));
        }
        *out = gpuTlaMix64(fp);
        return true;
    }
    if (tag == GPU_TLA_TAG_SET_ENUM) {
        unsigned long long sum = 0ULL;
        unsigned long long xors = 0ULL;
        for (int i = 0; i < arity; i++) {
            unsigned long long child = 0ULL;
            if (!gpuTlaLeafFingerprint(gpuTlaChild(v, i), &child)) return false;
            sum += child;
            xors ^= gpuTlaMix64(child + 0x517cc1b727220a95ULL);
        }
        *out = gpuTlaFoldCommutative(fp, sum, xors, arity);
        return true;
    }
    if (tag == GPU_TLA_TAG_FCN_RCD) {
        if (gpuTlaAux(h) == GPU_TLA_FCN_DOMAIN_INTERVAL) {
            fp ^= gpuTlaMix64((unsigned long long) gpuTlaPayload(v, 0));
            fp ^= gpuTlaMix64((unsigned long long) gpuTlaPayload(v, 1) + 1ULL);
            for (int i = 0; i < arity; i++) {
                GpuTlaValueRef value;
                value.heap = v.heap;
                value.offset = (int) gpuTlaPayload(v, 2 + i);
                unsigned long long child = 0ULL;
                if (!gpuTlaLeafFingerprint(value, &child)) return false;
                fp ^= gpuTlaMix64(child + ((unsigned long long) i << 32));
            }
            *out = gpuTlaMix64(fp);
            return true;
        }
        if (gpuTlaAux(h) != GPU_TLA_FCN_DOMAIN_EXPLICIT) {
            *out = fp;
            return true;
        }
        unsigned long long sum = 0ULL;
        unsigned long long xors = 0ULL;
        for (int i = 0; i < arity; i++) {
            GpuTlaValueRef domain;
            domain.heap = v.heap;
            domain.offset = (int) gpuTlaPayload(v, i);
            GpuTlaValueRef value;
            value.heap = v.heap;
            value.offset = (int) gpuTlaPayload(v, arity + i);
            unsigned long long domainFp = 0ULL;
            unsigned long long valueFp = 0ULL;
            if (!gpuTlaLeafFingerprint(domain, &domainFp)
                    || !gpuTlaLeafFingerprint(value, &valueFp)) return false;
            const unsigned long long pair = gpuTlaMix64(domainFp
                    ^ gpuTlaMix64(valueFp + 0x94d049bb133111ebULL));
            sum += pair;
            xors ^= pair;
        }
        *out = gpuTlaFoldCommutative(fp, sum, xors, arity);
        return true;
    }
    if (tag == GPU_TLA_TAG_RECORD) {
        unsigned long long sum = 0ULL;
        unsigned long long xors = 0ULL;
        for (int i = 0; i < arity; i++) {
            GpuTlaValueRef value;
            value.heap = v.heap;
            value.offset = (int) gpuTlaPayload(v, arity + i);
            unsigned long long valueFp = 0ULL;
            if (!gpuTlaLeafFingerprint(value, &valueFp)) return false;
            const unsigned long long pair = gpuTlaMix64(
                    (unsigned long long) gpuTlaPayload(v, i) ^ valueFp);
            sum += pair;
            xors ^= pair;
        }
        *out = gpuTlaFoldCommutative(fp, sum, xors, arity);
        return true;
    }
    return false;
}

__device__ __forceinline__ unsigned long long gpuTlaFingerprintDispatch(
        const GpuTlaValueRef v) {
    unsigned long long fp = 0ULL;
    return gpuTlaShallowFingerprint(v, &fp) ? fp : gpuTlaFingerprint(v);
}

// A semantic reference can denote a heap value or one of the virtual values
// used while normalizing intervals, tuple domains, and record field names.
struct GpuSemanticRef {
    const long long* heap;
    int offset;
    int permutation;
    int virtualTag;
    int virtualInt;
    unsigned long long virtualString;
};

__device__ __forceinline__ GpuSemanticRef semanticHeapRef(
        const long long* heap, int offset, int permutation) {
    GpuSemanticRef ref;
    ref.heap = heap;
    ref.offset = offset;
    ref.permutation = permutation;
    ref.virtualTag = -1;
    ref.virtualInt = 0;
    ref.virtualString = 0ULL;
    return ref;
}

__device__ __forceinline__ GpuSemanticRef semanticIntRef(int value) {
    GpuSemanticRef ref;
    ref.heap = NULL;
    ref.offset = -1;
    ref.permutation = 0;
    ref.virtualTag = GPU_TLA_TAG_INT;
    ref.virtualInt = value;
    ref.virtualString = 0ULL;
    return ref;
}

__device__ __forceinline__ GpuSemanticRef semanticStringRef(
        unsigned long long value) {
    GpuSemanticRef ref;
    ref.heap = NULL;
    ref.offset = -1;
    ref.permutation = 0;
    ref.virtualTag = GPU_TLA_TAG_STRING;
    ref.virtualInt = 0;
    ref.virtualString = value;
    return ref;
}

__device__ __forceinline__ GpuSemanticRef semanticModelRef(
        int modelIndex, int permutation) {
    GpuSemanticRef ref;
    ref.heap = NULL;
    ref.offset = -1;
    ref.permutation = permutation;
    ref.virtualTag = GPU_TLA_TAG_MODEL;
    ref.virtualInt = modelIndex;
    ref.virtualString = 0ULL;
    return ref;
}

__device__ __forceinline__ int semanticTag(const GpuSemanticRef& ref) {
    return ref.virtualTag >= 0 ? ref.virtualTag
            : gpuTlaTag(ref.heap[ref.offset]);
}

__device__ __forceinline__ int semanticArity(const GpuSemanticRef& ref) {
    return ref.virtualTag >= 0 ? 0 : gpuTlaArity(ref.heap[ref.offset]);
}

__device__ __forceinline__ int semanticIntValue(const GpuSemanticRef& ref) {
    return ref.virtualTag == GPU_TLA_TAG_INT ? ref.virtualInt
            : gpuTlaSignedAux(ref.heap[ref.offset]);
}

__device__ __forceinline__ unsigned long long semanticStringId(
        const GpuSemanticRef& ref) {
    return ref.virtualTag == GPU_TLA_TAG_STRING ? ref.virtualString
            : (unsigned long long) ref.heap[ref.offset + 1];
}

#include "GPUCheckedNewLegacy64.cuh"

__device__ int semanticStringIndex(unsigned long long id) {
    int low = 0;
    int high = dSemanticStringCount;
    while (low < high) {
        const int mid = low + ((high - low) >> 1);
        const unsigned long long candidate = dSemanticStringIds[mid];
        if (candidate < id) low = mid + 1;
        else high = mid;
    }
    return low < dSemanticStringCount && dSemanticStringIds[low] == id
            ? low : -1;
}

__device__ bool semanticStringToken(unsigned long long id, int* token) {
    const int index = semanticStringIndex(id);
    if (index < 0) return false;
    *token = dSemanticStringTokens[index];
    return true;
}

__device__ bool semanticModel(const GpuSemanticRef& ref, int* index,
        int* type, unsigned long long* stringId, int* token) {
    if (semanticTag(ref) != GPU_TLA_TAG_MODEL) {
        return false;
    }
    int model = ref.virtualTag == GPU_TLA_TAG_MODEL
            ? ref.virtualInt : (int) ref.heap[ref.offset + 1];
    if (model < 0 || model >= dSemanticModelCount) return false;
    if (ref.permutation < 0
            || ref.permutation >= dSemanticPermutationCount) return false;
    model = dSemanticPermutationMap[
            ref.permutation * dSemanticModelCount + model];
    if (model < 0 || model >= dSemanticModelCount) return false;
    *index = model;
    *type = dSemanticModelTypes[model];
    *stringId = dSemanticModelStrings[model];
    return semanticStringToken(*stringId, token);
}

// Check scalar/interval shape before semantic equality can discard a duplicate.
// References themselves retain the checked encoder/IR's existing validity contract.
__device__ bool normalizedShape64(const GpuSemanticRef& value) {
    const int tag = semanticTag(value);
    if (tag == GPU_TLA_TAG_BOOL)
        return gpuTlaAux(value.heap[value.offset]) <= 1;
    if (tag == GPU_TLA_TAG_INTERVAL
            || (tag == GPU_TLA_TAG_FCN_RCD
                && gpuTlaAux(value.heap[value.offset]) == GPU_TLA_FCN_DOMAIN_INTERVAL)) {
        const long long low = value.heap[value.offset + 1];
        const long long high = value.heap[value.offset + 2];
        if (low < (-2147483647LL - 1) || low > 2147483647LL
                || high < (-2147483647LL - 1) || high > 2147483647LL) return false;
        return tag == GPU_TLA_TAG_INTERVAL
                || (high < low ? 0LL : high - low + 1LL) == semanticArity(value);
    }
    return tag != GPU_TLA_TAG_FCN_RCD
            || gpuTlaAux(value.heap[value.offset]) == GPU_TLA_FCN_DOMAIN_EXPLICIT;
}

// Keep the recursive comparison out of its value walkers and ordering callers.
__device__ __noinline__ bool semanticCompare(const GpuSemanticRef& left,
        const GpuSemanticRef& right, int depth, int* comparison);

__device__ bool semanticSetNext(const GpuSemanticRef& set,
        bool hasPrevious, const GpuSemanticRef& previous,
        int depth, GpuSemanticRef* result) {
    if (depth > 128) return false;
    const int tag = semanticTag(set);
    if (tag == GPU_TLA_TAG_INTERVAL) {
        const int low = (int) set.heap[set.offset + 1];
        const int high = (int) set.heap[set.offset + 2];
        const long long value = hasPrevious
                ? (long long) semanticIntValue(previous) + 1LL : (long long) low;
        if (value < low || value > high) return false;
        *result = semanticIntRef((int) value);
        return true;
    }
    if (tag != GPU_TLA_TAG_SET_ENUM) return false;
    const int arity = semanticArity(set);
    bool found = false;
    GpuSemanticRef best = semanticIntRef(0);
    for (int i = 0; i < arity; i++) {
        const GpuSemanticRef candidate = semanticHeapRef(set.heap,
                (int) set.heap[set.offset + 1 + i], set.permutation);
        int cmp = 0;
        if (hasPrevious) {
            if (!semanticCompare(candidate, previous, depth + 1, &cmp)) {
                return false;
            }
            if (cmp <= 0) continue;
        }
        if (!found) {
            best = candidate;
            found = true;
            continue;
        }
        if (!semanticCompare(candidate, best, depth + 1, &cmp)) return false;
        if (cmp < 0) best = candidate;
    }
    if (found) *result = best;
    return found;
}

__device__ bool semanticSetCardinality(const GpuSemanticRef& set,
        int depth, int* cardinality) {
    if (depth > 128) return false;
    const int tag = semanticTag(set);
    if (tag == GPU_TLA_TAG_INTERVAL) {
        const int low = (int) set.heap[set.offset + 1];
        const int high = (int) set.heap[set.offset + 2];
        const long long size = high < low ? 0LL : (long long) high - low + 1LL;
        if (size > 2147483647LL) return false;
        *cardinality = (int) size;
        return true;
    }
    if (tag != GPU_TLA_TAG_SET_ENUM) return false;
    int count = 0;
    for (int element = 0; element < semanticArity(set); element++) {
        const GpuSemanticRef candidate = semanticHeapRef(set.heap,
                (int) set.heap[set.offset + 1 + element], set.permutation);
        bool duplicate = false;
        for (int prior = 0; prior < element; prior++) {
            const GpuSemanticRef other = semanticHeapRef(set.heap,
                    (int) set.heap[set.offset + 1 + prior], set.permutation);
            int comparison = 0;
            if (!semanticCompare(candidate, other, depth + 1, &comparison)) return false;
            if (comparison == 0) { duplicate = true; break; }
        }
        if (!duplicate) count++;
    }
    *cardinality = count;
    return true;
}

__device__ bool semanticRecordPair(const GpuSemanticRef& record,
        int ordinal, GpuSemanticRef* name, GpuSemanticRef* value);

__device__ bool semanticFunctionPair(const GpuSemanticRef& function,
        int ordinal, int depth, GpuSemanticRef* domain,
        GpuSemanticRef* value) {
    if (depth > 128) return false;
    const int tag = semanticTag(function);
    const int arity = semanticArity(function);
    if (ordinal < 0 || ordinal >= arity) return false;
    if (tag == GPU_TLA_TAG_RECORD) {
        return semanticRecordPair(function, ordinal, domain, value);
    }
    if (tag == GPU_TLA_TAG_TUPLE) {
        *domain = semanticIntRef(ordinal + 1);
        *value = semanticHeapRef(function.heap,
                (int) function.heap[function.offset + 1 + ordinal],
                function.permutation);
        return true;
    }
    if (tag != GPU_TLA_TAG_FCN_RCD) return false;
    const unsigned int kind = gpuTlaAux(function.heap[function.offset]);
    if (kind == GPU_TLA_FCN_DOMAIN_INTERVAL) {
        *domain = semanticIntRef(
                (int) function.heap[function.offset + 1] + ordinal);
        *value = semanticHeapRef(function.heap,
                (int) function.heap[function.offset + 3 + ordinal],
                function.permutation);
        return true;
    }
    if (kind != GPU_TLA_FCN_DOMAIN_EXPLICIT) return false;
    bool havePrevious = false;
    GpuSemanticRef previous = semanticIntRef(0);
    int selected = -1;
    for (int rank = 0; rank <= ordinal; rank++) {
        bool found = false;
        GpuSemanticRef best = semanticIntRef(0);
        selected = -1;
        for (int i = 0; i < arity; i++) {
            const GpuSemanticRef candidate = semanticHeapRef(function.heap,
                    (int) function.heap[function.offset + 1 + i],
                    function.permutation);
            int cmp = 0;
            if (havePrevious) {
                if (!semanticCompare(candidate, previous, depth + 1, &cmp)) {
                    return false;
                }
                if (cmp <= 0) continue;
            }
            if (!found) {
                found = true;
                best = candidate;
                selected = i;
            } else {
                if (!semanticCompare(candidate, best, depth + 1, &cmp)) {
                    return false;
                }
                if (cmp < 0) {
                    best = candidate;
                    selected = i;
                }
            }
        }
        if (!found) return false;
        previous = best;
        havePrevious = true;
    }
    *domain = previous;
    *value = semanticHeapRef(function.heap,
            (int) function.heap[function.offset + 1 + arity + selected],
            function.permutation);
    return true;
}

__device__ bool semanticRecordPair(const GpuSemanticRef& record,
        int ordinal, GpuSemanticRef* name, GpuSemanticRef* value) {
    if (semanticTag(record) != GPU_TLA_TAG_RECORD) return false;
    const int arity = semanticArity(record);
    if (ordinal < 0 || ordinal >= arity) return false;
    int previousToken = 0;
    bool havePrevious = false;
    int selected = -1;
    unsigned long long selectedId = 0ULL;
    for (int rank = 0; rank <= ordinal; rank++) {
        bool found = false;
        int bestToken = 0;
        for (int i = 0; i < arity; i++) {
            const unsigned long long id = (unsigned long long)
                    record.heap[record.offset + 1 + i];
            int token = 0;
            if (!semanticStringToken(id, &token)) return false;
            if (havePrevious && token <= previousToken) continue;
            if (!found || token < bestToken) {
                found = true;
                bestToken = token;
                selected = i;
                selectedId = id;
            }
        }
        if (!found) return false;
        previousToken = bestToken;
        havePrevious = true;
    }
    *name = semanticStringRef(selectedId);
    *value = semanticHeapRef(record.heap,
            (int) record.heap[record.offset + 1 + arity + selected],
            record.permutation);
    return true;
}

// Sequential fingerprint walks retain the previous key instead of replaying ranks.
__device__ bool semanticFunctionNext(const GpuSemanticRef& function,
        int ordinal, bool havePrevious, const GpuSemanticRef& previous,
        int depth, GpuSemanticRef* domain, GpuSemanticRef* value) {
    if (depth > 128) return false;
    if (semanticTag(function) != GPU_TLA_TAG_FCN_RCD
            || gpuTlaAux(function.heap[function.offset]) != GPU_TLA_FCN_DOMAIN_EXPLICIT) {
        return semanticFunctionPair(function, ordinal, depth, domain, value);
    }
    const int arity = semanticArity(function);
    if (ordinal < 0 || ordinal >= arity) return false;
    bool found = false;
    GpuSemanticRef best = semanticIntRef(0);
    int selected = -1;
    for (int i = 0; i < arity; i++) {
        const GpuSemanticRef candidate = semanticHeapRef(function.heap,
                (int) function.heap[function.offset + 1 + i],
                function.permutation);
        int cmp = 0;
        if (havePrevious) {
            if (!semanticCompare(candidate, previous, depth + 1, &cmp)) return false;
            if (cmp <= 0) continue;
        }
        if (!found) {
            found = true;
            best = candidate;
            selected = i;
        } else {
            if (!semanticCompare(candidate, best, depth + 1, &cmp)) return false;
            if (cmp < 0) {
                best = candidate;
                selected = i;
            }
        }
    }
    if (!found) return false;
    *domain = best;
    *value = semanticHeapRef(function.heap,
            (int) function.heap[function.offset + 1 + arity + selected],
            function.permutation);
    return true;
}

__device__ bool semanticRecordNext(const GpuSemanticRef& record,
        bool havePrevious, int previousToken, int* nextToken,
        GpuSemanticRef* name, GpuSemanticRef* value) {
    if (semanticTag(record) != GPU_TLA_TAG_RECORD) return false;
    const int arity = semanticArity(record);
    bool found = false;
    int bestToken = 0;
    int selected = -1;
    unsigned long long selectedId = 0ULL;
    for (int i = 0; i < arity; i++) {
        const unsigned long long id = (unsigned long long)
                record.heap[record.offset + 1 + i];
        int token = 0;
        if (!semanticStringToken(id, &token)) return false;
        if (havePrevious && token <= previousToken) continue;
        if (!found || token < bestToken) {
            found = true;
            bestToken = token;
            selected = i;
            selectedId = id;
        }
    }
    if (!found) return false;
    *nextToken = bestToken;
    *name = semanticStringRef(selectedId);
    *value = semanticHeapRef(record.heap,
            (int) record.heap[record.offset + 1 + arity + selected],
            record.permutation);
    return true;
}

struct SemanticPairCursor {
    GpuSemanticRef previous = semanticIntRef(0);
    int previousToken = 0;
};

__device__ bool semanticPairNext(const GpuSemanticRef& container, int ordinal, int depth,
        SemanticPairCursor* cursor, GpuSemanticRef* key, GpuSemanticRef* value) {
    if (depth > 128) return false;
    if (semanticTag(container) == GPU_TLA_TAG_RECORD) {
        return semanticRecordNext(container, ordinal != 0, cursor->previousToken,
                &cursor->previousToken, key, value);
    }
    if (!semanticFunctionNext(container, ordinal, ordinal != 0, cursor->previous,
            depth, key, value)) return false;
    cursor->previous = *key;
    return true;
}

__device__ bool semanticComparePairs(const GpuSemanticRef& left, const GpuSemanticRef& right,
        int size, int depth, int* comparison) {
    // TLC compares all keys before comparing any corresponding values.
    for (int pass = 0; pass < 2; pass++) {
        SemanticPairCursor leftCursor, rightCursor;
        for (int i = 0; i < size; i++) {
            GpuSemanticRef lk, lv, rk, rv;
            if (!semanticPairNext(left, i, depth, &leftCursor, &lk, &lv)
                    || !semanticPairNext(right, i, depth, &rightCursor, &rk, &rv)) return false;
            int cmp = 0;
            if (!semanticCompare(pass == 0 ? lk : lv, pass == 0 ? rk : rv,
                    depth, &cmp)) return false;
            if (cmp != 0) {
                *comparison = cmp;
                return true;
            }
        }
    }
    *comparison = 0;
    return true;
}

__device__ __noinline__ bool semanticCompare(const GpuSemanticRef& left,
        const GpuSemanticRef& right, int depth, int* comparison) {
    if (depth > 128) return false;
    if (dSemanticIdentityMode == 2
            && (!normalizedShape64(left) || !normalizedShape64(right))) return false;
    const int leftTag = semanticTag(left);
    const int rightTag = semanticTag(right);
    // TLC equates all empty function representations, including empty record/tuple.
    // Keep the default comparator's existing behavior; normalize this cross-tag
    // equality only for the experimental stream's set/domain ordering.
    if (dSemanticIdentityMode == 2
            && (leftTag == GPU_TLA_TAG_TUPLE || leftTag == GPU_TLA_TAG_RECORD || leftTag == GPU_TLA_TAG_FCN_RCD)
            && (rightTag == GPU_TLA_TAG_TUPLE || rightTag == GPU_TLA_TAG_RECORD || rightTag == GPU_TLA_TAG_FCN_RCD)
            && semanticArity(left) == 0 && semanticArity(right) == 0) {
        *comparison = 0;
        return true;
    }
    const bool leftSet = leftTag == GPU_TLA_TAG_SET_ENUM
            || leftTag == GPU_TLA_TAG_INTERVAL;
    const bool rightSet = rightTag == GPU_TLA_TAG_SET_ENUM
            || rightTag == GPU_TLA_TAG_INTERVAL;
    const bool leftFcn = leftTag == GPU_TLA_TAG_TUPLE
            || leftTag == GPU_TLA_TAG_FCN_RCD
            || (leftTag == GPU_TLA_TAG_RECORD && rightTag == GPU_TLA_TAG_FCN_RCD);
    const bool rightFcn = rightTag == GPU_TLA_TAG_TUPLE
            || rightTag == GPU_TLA_TAG_FCN_RCD
            || (rightTag == GPU_TLA_TAG_RECORD
                && (leftTag == GPU_TLA_TAG_TUPLE || leftTag == GPU_TLA_TAG_FCN_RCD));
    if (leftTag == GPU_TLA_TAG_MODEL || rightTag == GPU_TLA_TAG_MODEL) {
        if (leftTag == GPU_TLA_TAG_MODEL && rightTag == GPU_TLA_TAG_MODEL) {
            int li = 0, lt = 0, ltoken = 0;
            int ri = 0, rt = 0, rtoken = 0;
            unsigned long long ls = 0ULL, rs = 0ULL;
            if (!semanticModel(left, &li, &lt, &ls, &ltoken)
                    || !semanticModel(right, &ri, &rt, &rs, &rtoken)) {
                return false;
            }
            if (lt != 0 && rt != 0 && lt != rt) return false;
            *comparison = ltoken < rtoken ? -1 : (ltoken > rtoken ? 1 : 0);
            return true;
        }
        const GpuSemanticRef& model = leftTag == GPU_TLA_TAG_MODEL
                ? left : right;
        int index = 0, type = 0, token = 0;
        unsigned long long id = 0ULL;
        if (!semanticModel(model, &index, &type, &id, &token)
                || type != 0) return false;
        *comparison = leftTag == GPU_TLA_TAG_MODEL ? -1 : 1;
        return true;
    }
    if (leftSet || rightSet) {
        if (!leftSet || !rightSet) return false;
        int leftSize = 0, rightSize = 0;
        if (!semanticSetCardinality(left, depth + 1, &leftSize)
                || !semanticSetCardinality(right, depth + 1, &rightSize)) {
            return false;
        }
        if (leftSize != rightSize) {
            *comparison = leftSize < rightSize ? -1 : 1;
            return true;
        }
        bool haveLeft = false, haveRight = false;
        GpuSemanticRef lp = semanticIntRef(0), rp = semanticIntRef(0);
        for (int i = 0; i < leftSize; i++) {
            GpuSemanticRef ln, rn;
            if (!semanticSetNext(left, haveLeft, lp, depth + 1, &ln)
                    || !semanticSetNext(right, haveRight, rp, depth + 1, &rn)) {
                return false;
            }
            int cmp = 0;
            if (!semanticCompare(ln, rn, depth + 1, &cmp)) return false;
            if (cmp != 0) {
                *comparison = cmp;
                return true;
            }
            lp = ln; rp = rn; haveLeft = true; haveRight = true;
        }
        *comparison = 0;
        return true;
    }
    if (leftFcn || rightFcn) {
        if (!leftFcn || !rightFcn) return false;
        // RecordValue.compareTo first requires the other value's toRcd()
        // conversion, even when the function cardinalities are different.
        if (leftTag == GPU_TLA_TAG_RECORD) {
            SemanticPairCursor rightCursor;
            for (int element = 0; element < semanticArity(right); element++) {
                GpuSemanticRef domain, child;
                if (!semanticPairNext(right, element, depth + 1, &rightCursor, &domain, &child)
                        || semanticTag(domain) != GPU_TLA_TAG_STRING) return false;
            }
        }
        const int leftSize = semanticArity(left);
        const int rightSize = semanticArity(right);
        if (leftSize != rightSize) {
            *comparison = leftSize < rightSize ? -1 : 1;
            return true;
        }
        return semanticComparePairs(left, right, leftSize, depth + 1, comparison);
    }
    if (leftTag != rightTag) return false;
    switch (leftTag) {
    case GPU_TLA_TAG_NULL:
        *comparison = 0;
        return true;
    case GPU_TLA_TAG_BOOL: {
        const int l = (int) gpuTlaAux(left.heap[left.offset]);
        const int r = (int) gpuTlaAux(right.heap[right.offset]);
        *comparison = l < r ? -1 : (l > r ? 1 : 0);
        return true;
    }
    case GPU_TLA_TAG_INT: {
        const int l = semanticIntValue(left), r = semanticIntValue(right);
        *comparison = l < r ? -1 : (l > r ? 1 : 0);
        return true;
    }
    case GPU_TLA_TAG_STRING: {
        int l = 0, r = 0;
        if (!semanticStringToken(semanticStringId(left), &l)
                || !semanticStringToken(semanticStringId(right), &r)) {
            return false;
        }
        *comparison = l < r ? -1 : (l > r ? 1 : 0);
        return true;
    }
    case GPU_TLA_TAG_RECORD: {
        const int leftSize = semanticArity(left);
        const int rightSize = semanticArity(right);
        if (leftSize != rightSize) {
            *comparison = leftSize < rightSize ? -1 : 1;
            return true;
        }
        return semanticComparePairs(left, right, leftSize, depth + 1, comparison);
    }
    default:
        return false;
    }
}

__device__ __forceinline__ unsigned long long semanticFpByte(
        unsigned long long fp, unsigned int value, bool digest = false) {
    if (digest) return (fp ^ (value & 0xffU)) * 0x100000001b3ULL;
    return (fp >> 8) ^ cSemanticFpTable[(value ^ (unsigned int) fp) & 0xffU];
}

__device__ unsigned long long semanticFpInt(unsigned long long fp, int value,
        bool digest = false) {
    unsigned int x = (unsigned int) value;
    for (int i = 0; i < 4; i++) {
        fp = semanticFpByte(fp, x & 0xffU, digest);
        x >>= 8;
    }
    return fp;
}

__device__ bool semanticFpString(unsigned long long fp,
        unsigned long long id, unsigned long long* result, bool digest = false) {
    const int index = semanticStringIndex(id);
    if (index < 0) return false;
    const int start = dSemanticStringOffsets[index];
    const int limit = dSemanticStringOffsets[index + 1];
    fp = semanticFpByte(fp, 3U, digest);
    fp = semanticFpInt(fp, limit - start, digest);
    for (int i = start; i < limit; i++) {
        const unsigned int character = dSemanticStringChars[i];
        fp = semanticFpByte(fp, character, digest);
        if (digest) fp = semanticFpByte(fp, character >> 8, true);
    }
    *result = fp;
    return true;
}

__device__ bool semanticValueFingerprint(const GpuSemanticRef& value,
        unsigned long long fp, int depth, unsigned long long* result,
        bool digest = false) {
    if (depth > 128) return false;
    const int tag = semanticTag(value);
    switch (tag) {
    case GPU_TLA_TAG_BOOL:
        fp = semanticFpByte(fp, 0U, digest);
        fp = semanticFpByte(fp, gpuTlaAux(value.heap[value.offset]) != 0
                ? (unsigned int) 't' : (unsigned int) 'f', digest);
        *result = fp;
        return true;
    case GPU_TLA_TAG_INT:
        fp = semanticFpByte(fp, 1U, digest);
        *result = semanticFpInt(fp, semanticIntValue(value), digest);
        return true;
    case GPU_TLA_TAG_STRING:
        return semanticFpString(fp, semanticStringId(value), result, digest);
    case GPU_TLA_TAG_MODEL: {
        int index = 0, type = 0, token = 0;
        unsigned long long id = 0ULL;
        if (!semanticModel(value, &index, &type, &id, &token)) return false;
        fp = semanticFpByte(fp, 21U, digest);
        if (digest) return semanticFpString(fp, id, result, true);
        // TLC ModelValue fingerprints the interned token, not its printed name.
        *result = semanticFpInt(fp, token);
        return true;
    }
    case GPU_TLA_TAG_SET_ENUM:
    case GPU_TLA_TAG_INTERVAL: {
        int size = 0;
        if (!semanticSetCardinality(value, depth + 1, &size)) return false;
        fp = semanticFpByte(fp, 5U, digest);
        fp = semanticFpInt(fp, size, digest);
        bool havePrevious = false;
        GpuSemanticRef previous = semanticIntRef(0);
        for (int i = 0; i < size; i++) {
            GpuSemanticRef next;
            if (!semanticSetNext(value, havePrevious, previous,
                    depth + 1, &next)
                    || !semanticValueFingerprint(next, fp, depth + 1, &fp, digest)) {
                return false;
            }
            previous = next;
            havePrevious = true;
        }
        *result = fp;
        return true;
    }
    case GPU_TLA_TAG_TUPLE:
    case GPU_TLA_TAG_FCN_RCD: {
        const int size = semanticArity(value);
        fp = semanticFpByte(fp, 9U, digest);
        fp = semanticFpInt(fp, size, digest);
        bool havePrevious = false;
        GpuSemanticRef previous = semanticIntRef(0);
        for (int i = 0; i < size; i++) {
            GpuSemanticRef domain, child;
            if (!semanticFunctionNext(value, i, havePrevious, previous, depth + 1,
                    &domain, &child)
                    || !semanticValueFingerprint(domain, fp, depth + 1, &fp, digest)
                    || !semanticValueFingerprint(child, fp, depth + 1, &fp, digest)) {
                return false;
            }
            previous = domain;
            havePrevious = true;
        }
        *result = fp;
        return true;
    }
    case GPU_TLA_TAG_RECORD: {
        const int size = semanticArity(value);
        fp = semanticFpByte(fp, 9U, digest);
        fp = semanticFpInt(fp, size, digest);
        bool havePrevious = false;
        int previousToken = 0;
        for (int i = 0; i < size; i++) {
            GpuSemanticRef name, child;
            if (!semanticRecordNext(value, havePrevious, previousToken, &previousToken, &name, &child)
                    || !semanticValueFingerprint(name, fp, depth + 1, &fp, digest)
                    || !semanticValueFingerprint(child, fp, depth + 1, &fp, digest)) {
                return false;
            }
            havePrevious = true;
        }
        *result = fp;
        return true;
    }
    default:
        return false;
    }
}

// Share semantic ordering while preserving the distinct FP64 and digest byte streams.
struct GpuSemanticFingerprintPair {
    unsigned long long fp, digest;
    __device__ void byte(unsigned int value) {
        fp = semanticFpByte(fp, value);
        digest = semanticFpByte(digest, value, true);
    }
    __device__ void integer(int value) {
        unsigned int x = (unsigned int) value;
        for (int i = 0; i < 4; i++, x >>= 8) byte(x);
    }
    __device__ bool string(unsigned long long id) {
        const int index = semanticStringIndex(id);
        if (index < 0) return false;
        const int start = dSemanticStringOffsets[index];
        const int limit = dSemanticStringOffsets[index + 1];
        byte(3U);
        integer(limit - start);
        for (int i = start; i < limit; i++) {
            const unsigned int character = dSemanticStringChars[i];
            byte(character);
            digest = semanticFpByte(digest, character >> 8, true);
        }
        return true;
    }
};

__device__ bool semanticValueFingerprintPair(const GpuSemanticRef& value,
        GpuSemanticFingerprintPair* pair, int depth) {
    if (depth > 128) return false;
    switch (semanticTag(value)) {
    case GPU_TLA_TAG_BOOL:
        pair->byte(0U);
        pair->byte(gpuTlaAux(value.heap[value.offset]) != 0 ? 't' : 'f');
        return true;
    case GPU_TLA_TAG_INT:
        pair->byte(1U);
        pair->integer(semanticIntValue(value));
        return true;
    case GPU_TLA_TAG_STRING:
        return pair->string(semanticStringId(value));
    case GPU_TLA_TAG_MODEL: {
        int index = 0, type = 0, token = 0;
        unsigned long long id = 0;
        if (!semanticModel(value, &index, &type, &id, &token)) return false;
        pair->fp = semanticFpInt(semanticFpByte(pair->fp, 21U), token);
        pair->digest = semanticFpByte(pair->digest, 21U, true);
        return semanticFpString(pair->digest, id, &pair->digest, true);
    }
    case GPU_TLA_TAG_SET_ENUM:
    case GPU_TLA_TAG_INTERVAL: {
        int size = 0;
        if (!semanticSetCardinality(value, depth + 1, &size)) return false;
        pair->byte(5U);
        pair->integer(size);
        bool havePrevious = false;
        GpuSemanticRef previous = semanticIntRef(0);
        for (int i = 0; i < size; i++) {
            GpuSemanticRef next;
            if (!semanticSetNext(value, havePrevious, previous, depth + 1, &next)
                    || !semanticValueFingerprintPair(next, pair, depth + 1)) return false;
            previous = next;
            havePrevious = true;
        }
        return true;
    }
    case GPU_TLA_TAG_TUPLE:
    case GPU_TLA_TAG_FCN_RCD: {
        const int size = semanticArity(value);
        pair->byte(9U);
        pair->integer(size);
        bool havePrevious = false;
        GpuSemanticRef previous = semanticIntRef(0);
        for (int i = 0; i < size; i++) {
            GpuSemanticRef domain, child;
            if (!semanticFunctionNext(value, i, havePrevious, previous, depth + 1, &domain, &child)
                    || !semanticValueFingerprintPair(domain, pair, depth + 1)
                    || !semanticValueFingerprintPair(child, pair, depth + 1)) return false;
            previous = domain;
            havePrevious = true;
        }
        return true;
    }
    case GPU_TLA_TAG_RECORD: {
        const int size = semanticArity(value);
        pair->byte(9U);
        pair->integer(size);
        bool havePrevious = false;
        int previousToken = 0;
        for (int i = 0; i < size; i++) {
            GpuSemanticRef name, child;
            if (!semanticRecordNext(value, havePrevious, previousToken, &previousToken, &name, &child)
                    || !semanticValueFingerprintPair(name, pair, depth + 1)
                    || !semanticValueFingerprintPair(child, pair, depth + 1)) return false;
            havePrevious = true;
        }
        return true;
    }
    default:
        return false;
    }
}

__device__ bool fingerprintSingle(const GpuSemanticRef&, unsigned long long,
        unsigned long long*, bool = false);
__device__ bool fingerprintPair(const GpuSemanticRef&, GpuSemanticFingerprintPair*);

template<typename Root>
__device__ bool semanticCanonicalFingerprint(const long long* heap,
        const Root* roots, int varCount, unsigned long long* result,
        unsigned long long* digest = NULL) {
    if (!dSemanticEnabled || dSemanticPermutationCount <= 0
            || varCount <= 0 || varCount > 128) return false;
    int best = 0;
    for (int permutation = 1; permutation < dSemanticPermutationCount;
            permutation++) {
        int stateCmp = 0;
        for (int var = 0; var < varCount; var++) {
            const GpuSemanticRef candidate = semanticHeapRef(heap,
                    (int) roots[var], permutation);
            const GpuSemanticRef current = semanticHeapRef(heap,
                    (int) roots[var], best);
            int cmp = 0;
            if (!semanticCompare(candidate, current, 0, &cmp)) return false;
            if (cmp != 0) {
                stateCmp = cmp;
                break;
            }
        }
        if (stateCmp < 0) best = permutation;
    }
    unsigned long long fp = dSemanticFpPolynomial;
    unsigned long long secondary = 0xcbf29ce484222325ULL;
    for (int var = 0; var < varCount; var++) {
        const GpuSemanticRef value = semanticHeapRef(heap, (int) roots[var], best);
        if (digest != NULL) {
            GpuSemanticFingerprintPair pair = {fp, secondary};
            if (!fingerprintPair(value, &pair)) return false;
            fp = pair.fp;
            secondary = pair.digest;
        } else if (!fingerprintSingle(value, fp, &fp)) return false;
    }
    *result = fp;
    if (digest != NULL) *digest = secondary;
    return true;
}

__device__ bool semanticCanonicalFingerprint32(const long long* heap,
        const int* roots, int varCount, unsigned long long* result,
        unsigned long long* digest = NULL) {
    return semanticCanonicalFingerprint(heap, roots, varCount, result, digest);
}



static const int GPU_TLA_IR_LOAD_CONST = 1;
static const int GPU_TLA_IR_LOAD_VAR = 2;
static const int GPU_TLA_IR_LOAD_NEXT_VAR = 3;
static const int GPU_TLA_IR_EQ = 4;
static const int GPU_TLA_IR_MEMBER = 5;
static const int GPU_TLA_IR_FCN_APPLY = 6;
static const int GPU_TLA_IR_AND = 7;
static const int GPU_TLA_IR_OR = 8;
static const int GPU_TLA_IR_NOT = 9;
static const int GPU_TLA_IR_NEQ = 10;
static const int GPU_TLA_IR_NOT_MEMBER = 11;
static const int GPU_TLA_IR_IMPLIES = 12;
static const int GPU_TLA_IR_EQUIV = 13;
static const int GPU_TLA_IR_SUBSETEQ = 14;
static const int GPU_TLA_IR_JUMP_IF_FALSE = 15;
static const int GPU_TLA_IR_JUMP = 16;
static const int GPU_TLA_IR_RETURN = 17;
static const int GPU_TLA_IR_ADD = 18;
static const int GPU_TLA_IR_SUB = 19;
static const int GPU_TLA_IR_MUL = 20;
static const int GPU_TLA_IR_LT = 21;
static const int GPU_TLA_IR_LE = 22;
static const int GPU_TLA_IR_GT = 23;
static const int GPU_TLA_IR_GE = 24;
static const int GPU_TLA_IR_INTERVAL = 25;
static const int GPU_TLA_IR_NEG = 26;
static const int GPU_TLA_IR_DOMAIN = 27;
static const int GPU_TLA_IR_UNION = 28;
static const int GPU_TLA_IR_SUBSET = 29;
static const int GPU_TLA_IR_SET_UNION = 30;
static const int GPU_TLA_IR_SET_INTERSECT = 31;
static const int GPU_TLA_IR_SET_DIFF = 32;
static const int GPU_TLA_IR_SET_ENUM = 33;
static const int GPU_TLA_IR_RECORD_ONE = 34;
static const int GPU_TLA_IR_RECORD_APPEND = 35;
static const int GPU_TLA_IR_RECORD_SELECT = 36;
static const int GPU_TLA_IR_EXCEPT_UPDATE = 37;
static const int GPU_TLA_IR_RECORD_SET_ONE = 38;
static const int GPU_TLA_IR_RECORD_SET_APPEND = 39;
static const int GPU_TLA_IR_SET_OF_FCNS = 40;
static const int GPU_TLA_IR_LOAD_LOCAL = 41;
static const int GPU_TLA_IR_TUPLE = 42;
static const int GPU_TLA_IR_EXISTS_BEGIN = 43;
static const int GPU_TLA_IR_EXISTS_NEXT = 44;
static const int GPU_TLA_IR_FORALL_BEGIN = 45;
static const int GPU_TLA_IR_FORALL_NEXT = 46;
static const int GPU_TLA_IR_FILTER_BEGIN = 47;
static const int GPU_TLA_IR_FILTER_NEXT = 48;
static const int GPU_TLA_IR_MAP_BEGIN = 49;
static const int GPU_TLA_IR_MAP_NEXT = 50;
static const int GPU_TLA_IR_EXCEPT_SAVE_AT = 51;
static const int GPU_TLA_IR_SAVE_LOCAL = 52;
static const int GPU_TLA_IR_CHOOSE_CHECK = 53;
static const int GPU_TLA_IR_CHOOSE_BEGIN = 54;
static const int GPU_TLA_IR_CHOOSE_NEXT = 55;
static const int GPU_TLA_IR_FCN_BEGIN = 56;
static const int GPU_TLA_IR_FCN_NEXT = 57;
static const int GPU_TLA_IR_CARTESIAN = 58;
static const int GPU_TLA_IR_DIV = 59;
static const int GPU_TLA_IR_MOD = 60;
static const int GPU_TLA_IR_FCN_FROM_PAIRS = 61;
static const int GPU_TLA_IR_CARDINALITY = 62;
static const int GPU_TLA_IR_LEN = 63;
static const int GPU_TLA_IR_CONCAT = 64;
static const int GPU_TLA_IR_SELECT_SEQ_BEGIN = 65;
static const int GPU_TLA_IR_SELECT_SEQ_NEXT = 66;
static const int GPU_TLA_IR_FCN_SET_MEMBER = 67;
static const int GPU_TLA_IR_RECORD_ARITY_EQ = 68;
static const int GPU_TLA_IR_RECORD_FIELD_MEMBER = 69;
static const int GPU_TLA_IR_SET_TO_SEQ = 70;
static const int GPU_TLA_IR_CALL = 71;
static const int GPU_TLA_IR_THUNK = 72;
static const int GPU_TLA_IR_BIND_ARGUMENT = 73;
static const int GPU_TLA_IR_FORCE_LOCAL = 74;
static const int GPU_TLA_IR_SUBRETURN = 75;
static const int GPU_TLA_IR_FUNCTION = 76;
static const int GPU_TLA_IR_TAILCALL = 77;
static const int GPU_TLA_IR_EVAL_ARGUMENT = 78;
static const int GPU_TLA_IR_POWERSET_MEMBER = 79;
static const int GPU_TLA_IR_FCN_POWERSET_MEMBER = 80;
static const int GPU_TLA_IR_INVARIANT_MEMO_BEGIN = 81;
static const int GPU_TLA_IR_INVARIANT_MEMO_END = 82;
#ifdef TLC_RUST_IR
static const int GPU_TLA_IR_CACHED_PAIR_MEMBER = 83;
extern "C" size_t tlc_plan_pair_members(long long*, size_t);
#ifdef TLC_VERIFY_RUST_IR
__device__ unsigned int rustPairSamples[2] = {};
#endif
#endif
// Packed by GpuCheckedTlaSuccessorIR.semanticDeviceExprLens. The low word
// remains the length; bare lengths keep the launch-selected interpreter.
static constexpr unsigned long long GPU_TLA_EXPR_PLAIN = 1ULL << 32;
static constexpr int GPU_TLA_EXPR_LOCAL_PREFIX_SHIFT = 33;
static constexpr unsigned int GPU_TLA_EXPR_LOCAL_PREFIX_MASK = 0x7f;
static constexpr unsigned long long GPU_TLA_EXPR_REUSE = 1ULL << 40;

static bool gpuTlaProgramHasCalls(const long long* code, int words) {
    if (code == NULL || words < 0 || words % 2 != 0) return false;
    for (int pc = 0; pc < words; pc += 2) {
        if (code[pc] >= GPU_TLA_IR_CALL && code[pc] <= GPU_TLA_IR_EVAL_ARGUMENT) return true;
    }
    return false;
}
static bool gGenericHasCalls = false;
static constexpr unsigned long long GPU_TLA_ENUM_PARTITION = 1ULL << 41;
static constexpr unsigned long long GPU_TLA_INVARIANT_FUNCTION_UPDATE = 1ULL << 41;
static constexpr unsigned long long GPU_TLA_INVARIANT_SUBSET = 1ULL << 61;
static constexpr unsigned long long GPU_TLA_INVARIANT_DEPENDENCIES = 1ULL << 62;
static constexpr unsigned long long GPU_TLA_INVARIANT_NO_ALLOC = 1ULL << 63;
__device__ bool dInvariantDependencyProjection = false;
__device__ bool dPreviouslyCheckedInputs = false;
static int gGenericEnumParts = 1;
static int gGenerationLayout = 0;
static bool gGenerationAdjacentSources = false;
static bool gSizeGenerationByCapacity = false;
static int gPeakWordsPerSource = 0;
static int gPeakAcceptedPerSource = 0;

static const int GPU_TLA_IR_STATUS_OK = 0;
static const int GPU_TLA_IR_STATUS_STACK_OVERFLOW = 1;
static const int GPU_TLA_IR_STATUS_STACK_UNDERFLOW = 2;
static const int GPU_TLA_IR_STATUS_TYPE_ERROR = 3;
static const int GPU_TLA_IR_STATUS_BAD_OPCODE = 4;
static const int GPU_TLA_IR_STATUS_APPLY_FAILED = 5;
static const int GPU_TLA_IR_STATUS_NO_RETURN = 6;
static const int GPU_TLA_IR_STATUS_HEAP_OVERFLOW = 7;
static const int GPU_TLA_IR_STATUS_CHOOSE_FAILED = 8;
static const int GPU_TLA_IR_STATUS_ARITHMETIC_ERROR = 9;
static const int GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED = 10;

struct GpuTlaEvalSlot {
    GpuTlaValueRef ref;
    int kind; // 0=value ref, 1=bool, 2=lazy argument (calls entry only)
    bool boolean;
};
// Internal temporary slots never cross JNI or enter the encoded value heap.
// Keep the pointer first to avoid two alignment holes in every stack/loop slot.
static_assert(sizeof(GpuTlaEvalSlot) == 24, "unexpected IR temporary slot layout");

__device__ bool gpuTlaSlotToBool(const GpuTlaEvalSlot slot, bool* out) {
    if (slot.kind == 1) {
        *out = slot.boolean;
        return true;
    }
    const long long header = gpuTlaHeader(slot.ref);
    if (gpuTlaTag(header) != GPU_TLA_TAG_BOOL) return false;
    *out = gpuTlaAux(header) != 0U;
    return true;
}

__device__ bool gpuTlaPop(GpuTlaEvalSlot* stack, int* sp, GpuTlaEvalSlot* out) {
    if (*sp <= 0) return false;
    *out = stack[--(*sp)];
    return true;
}

__device__ bool gpuTlaPush(GpuTlaEvalSlot* stack, int* sp, const GpuTlaEvalSlot slot) {
    if (*sp >= 256) return false;
    stack[(*sp)++] = slot;
    return true;
}

__device__ GpuTlaEvalSlot gpuTlaRefSlot(const long long* heap, int offset) {
    GpuTlaEvalSlot slot;
    slot.kind = 0;
    slot.ref.heap = heap;
    slot.ref.offset = offset;
    slot.boolean = false;
    return slot;
}

__device__ GpuTlaEvalSlot gpuTlaBoolSlot(bool value) {
    GpuTlaEvalSlot slot;
    slot.kind = 1;
    slot.ref.heap = NULL;
    slot.ref.offset = -1;
    slot.boolean = value;
    return slot;
}

__device__ bool gpuTlaSlotToInt(const GpuTlaEvalSlot slot, int* out) {
    if (slot.kind != 0) return false;
    const long long header = gpuTlaHeader(slot.ref);
    if (gpuTlaTag(header) != GPU_TLA_TAG_INT) return false;
    *out = gpuTlaSignedAux(header);
    return true;
}

// The suffix of the resident heap has the same offset ABI as ordinary values.
// One lane owns its slice until the boolean predicate returns. No successor
// root or edge stores a predicate result offset.
static constexpr int invariantSliceWords = 16384;
static int gInvariantLanes = 0;
__device__ int dInvariantLanes = 0;

static constexpr int invariantMemoSlots = 8;

struct InvariantSourceMemo {
    const long long* site = nullptr;
    int root = -1;
    bool value = false;
};

struct InvariantArena {
    int next;
    int end;
    int* sharedTop;
    unsigned memoValid;
    int memoDomains[8], memoResults[8];
    InvariantSourceMemo* sourceMemo;
    int expressionValid;
    int expressionKeys[invariantMemoSlots];
    int expressionValues[invariantMemoSlots];
#ifdef TLC_INVARIANT_DIAGNOSTICS
    int ordinal;
    int opcode;
    unsigned long long allocated;
    int memoSlot = -1;
#endif
};

#ifdef TLC_INVARIANT_DIAGNOSTICS
struct InvariantMetric {
    unsigned long long calls, words, high;
};
static constexpr int diagnosticOrdinals = 32;
static constexpr int diagnosticOpcodes = 128;
__device__ InvariantMetric invariantMetrics[diagnosticOrdinals][diagnosticOpcodes];
__device__ unsigned long long invariantInvocations[diagnosticOrdinals];
__device__ unsigned long long checkedCandidateLanes, checkedLeaders;
__device__ unsigned long long invariantReuseChecks, invariantReused;
__device__ unsigned long long powersetLanes, powersetElements;
struct InvariantMemoMetric {
    unsigned long long attempts, localHits, sourceHits, instructions, elements, constructors, words;
};
__device__ InvariantMemoMetric invariantMemoMetrics[diagnosticOrdinals][invariantMemoSlots];
#endif

__device__ bool gpuTlaHeapExhausted(int* top, int capacity) {
    if (!top) return false;
    if (capacity < 0) {
        top = reinterpret_cast<InvariantArena*>(top)->sharedTop;
        capacity = ~capacity;
    }
    return atomicAdd(top, 0) >= capacity;
}

__device__ bool gpuTlaAllocWords(long long* heap, int* heapTop, int heapWords, int words, int* outOffset) {
    if (!heap || !heapTop || words <= 0) return false;
    if (heapWords < 0) {
        InvariantArena* arena = reinterpret_cast<InvariantArena*>(heapTop);
#ifdef TLC_INVARIANT_DIAGNOSTICS
        arena->allocated += words;
        if (arena->ordinal < diagnosticOrdinals && arena->memoSlot >= 0) {
            atomicAdd(&invariantMemoMetrics[arena->ordinal][arena->memoSlot].words,
                    (unsigned long long) words);
        }
        if (arena->ordinal < diagnosticOrdinals && arena->opcode < diagnosticOpcodes) {
            auto& metric = invariantMetrics[arena->ordinal][arena->opcode];
            atomicAdd(&metric.words, (unsigned long long) words);
            atomicMax(&metric.high, arena->allocated);
        }
#endif
        if (words <= arena->end - arena->next) {
            *outOffset = arena->next;
            arena->next += words;
            return true;
        }
        // Larger predicates may still allocate from the ordinary segment heap.
        heapTop = arena->sharedTop;
        heapWords = ~heapWords;
    }
    const int off = atomicAdd(heapTop, words);
    if (off < 0 || off > heapWords - words) return false;
    *outOffset = off;
    return true;
}

// Predicate instructions keep booleans unboxed on the evaluation stack.
// Aggregate values must instead reference a normal value in the existing heap ABI.
__device__ int gpuTlaMaterializeSlot(GpuTlaEvalSlot* slot, long long* heap,
        int* heapTop, int heapWords) {
    if (slot->kind == 0) return GPU_TLA_IR_STATUS_OK;
    if (slot->kind != 1) return GPU_TLA_IR_STATUS_TYPE_ERROR;
    int offset = -1;
    if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1, &offset)) {
        return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
    }
    heap[offset] = gpuTlaMakeHeader(GPU_TLA_TAG_BOOL, 0, slot->boolean ? 1U : 0U);
    *slot = gpuTlaRefSlot(heap, offset);
    return GPU_TLA_IR_STATUS_OK;
}

__device__ bool gpuTlaAllocInt(long long* heap, int* heapTop, int heapWords, int value, GpuTlaValueRef* out) {
    int off = -1;
    if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1, &off)) return false;
    heap[off] = gpuTlaMakeHeader(GPU_TLA_TAG_INT, 0, (unsigned int) value);
    out->heap = heap;
    out->offset = off;
    return true;
}

__device__ bool gpuTlaAllocInterval(long long* heap, int* heapTop, int heapWords, int low, int high, GpuTlaValueRef* out) {
    int off = -1;
    if (!gpuTlaAllocWords(heap, heapTop, heapWords, 3, &off)) return false;
    heap[off] = gpuTlaMakeHeader(GPU_TLA_TAG_INTERVAL, 0, 0U);
    heap[off + 1] = (long long) low;
    heap[off + 2] = (long long) high;
    out->heap = heap;
    out->offset = off;
    return true;
}

template<typename Offset>
__device__ int gpuTlaCopyNarrowIntegerSet(const long long* heap, const Offset* elems, int count,
        long long* output) {
    int low = INT_MAX, high = INT_MIN;
    int unique = 0;
    unsigned long long seen = 0;
    for (int i = 0; i < count; ++i) {
        const long long header = heap[elems[i]];
        if (gpuTlaTag(header) != GPU_TLA_TAG_INT) return -1;
        const int number = gpuTlaSignedAux(header);
        low = min(low, number);
        high = max(high, number);
        if ((long long)high - low >= 64) return -1;
        // In a span of at most 63, distinct integers have distinct low six bits.
        const auto bit = 1ULL << (static_cast<unsigned int>(number) & 63U);
        if ((seen & bit) == 0) {
            output[unique++] = elems[i];
            seen |= bit;
        }
    }
    return unique;
}

template<typename Offset>
__device__ int gpuTlaCopyBooleanSet(const long long* heap, const Offset* elems, int count,
        long long* output) {
    unsigned seen = 0;
    int unique = 0;
    for (int i = 0; i < count; ++i) {
        const long long header = heap[elems[i]];
        if (gpuTlaTag(header) != GPU_TLA_TAG_BOOL) return -1;
        const unsigned bit = gpuTlaAux(header) == 0 ? 1U : 2U;
        if ((seen & bit) == 0) {
            output[unique++] = elems[i];
            seen |= bit;
        }
    }
    return unique;
}

template<int Tag>
__device__ __forceinline__ uint64_t gpuTlaScalarSetMemberKey(const long long* heap, int offset) {
    if constexpr (Tag == GPU_TLA_TAG_INT) {
        return gpuTlaAux(heap[offset]);
    } else if constexpr (Tag == GPU_TLA_TAG_INTERVAL) {
        const int low = (int)heap[offset + 1], high = (int)heap[offset + 2];
        if (high < low) return UINT32_MAX; // (0, -1)
        return (uint64_t(uint32_t(low)) << 32) | uint32_t(high);
    } else if constexpr (Tag == GPU_TLA_TAG_MODEL) {
        // TLC interns each model value at a unique index. Include its type,
        // and compare the rest of the encoding when a probe matches.
        return (uint64_t(uint32_t(heap[offset + 1])) << 32) | uint32_t(heap[offset + 2]);
    } else {
        static_assert(Tag == GPU_TLA_TAG_STRING);
        return (uint64_t)heap[offset + 1];
    }
}

template<int Tag>
__device__ __forceinline__ bool gpuTlaScalarSetMemberMatches(const long long* heap, int existing,
        int candidate, uint64_t key) {
    if (key != gpuTlaScalarSetMemberKey<Tag>(heap, existing)) return false;
    if constexpr (Tag == GPU_TLA_TAG_MODEL) return heap[existing] == heap[candidate];
    return true;
}

template<int Tag>
__device__ __noinline__ bool gpuTlaGrowScalarTable(const long long* heap, const long long* output,
        int unique, int*& slots, int& capacity, NewLegacyExpansionLease& lease) {
    NewLegacyExpansionLease next;
    const int nextCapacity = capacity * 2;
    if (!next.acquire(nextCapacity)) {
        NEW_LEGACY_DIAGNOSTIC(atomicAdd(&dNewLegacyTableCounters.growFailures, 1ULL));
        return false;
    }
    lease.replace(next);
    capacity = nextCapacity;
    slots = reinterpret_cast<int*>(lease.storage);
    const unsigned mask = capacity - 1;
    for (int i = 0; i < capacity; ++i) slots[i] = -1;
    for (int i = 0; i < unique; ++i) {
        const auto key = gpuTlaScalarSetMemberKey<Tag>(heap, (int)output[i]);
        unsigned bucket = (unsigned)gpuTlaMix64(key) & mask;
        while (slots[bucket] >= 0) bucket = (bucket + 1) & mask;
        slots[bucket] = i;
    }
    NEW_LEGACY_DIAGNOSTIC(atomicAdd(&dNewLegacyTableCounters.grows, 1ULL));
    return true;
}

// The table stores ordinals in the compact output, so every probe can compare
// the original scalar encoding without a second key array.
template<int Tag, typename Offset>
__device__ __noinline__ int gpuTlaCopyScalarSetWithTable(const long long* heap, const Offset* elems,
        int count, long long* output) {
    int localSlots[NEW_LEGACY_SET_SLOTS];
    int* slots = localSlots;
    NewLegacyExpansionLease lease;
    bool canGrow = true;
    NEW_LEGACY_DIAGNOSTIC({
        atomicAdd(&dNewLegacyTableCounters.tables, 1ULL);
        atomicAdd(&dNewLegacyTableCounters.physical[newLegacySizeBucket(count)], 1ULL);
    });
    int capacity = 2;
    while (capacity < 2 * count && capacity < NEW_LEGACY_SET_SLOTS) capacity *= 2;
    for (int i = 0; i < capacity; ++i) slots[i] = -1;
    int unique = 0;
    for (int i = 0; i < count; ++i) {
        const int reference = (int)elems[i];
        if (gpuTlaTag(heap[reference]) != Tag) return -1;
        const auto key = gpuTlaScalarSetMemberKey<Tag>(heap, reference);
        bool duplicate = false;
        unsigned bucket = (unsigned)gpuTlaMix64(key) & (capacity - 1);
#ifdef TLC_NEW_LEGACY_DIAGNOSTICS
        unsigned long long probes = 1;
#endif
        while (slots[bucket] >= 0) {
            if (gpuTlaScalarSetMemberMatches<Tag>(heap, (int)output[slots[bucket]], reference, key)) {
                duplicate = true;
                break;
            }
            bucket = (bucket + 1) & (capacity - 1);
            NEW_LEGACY_DIAGNOSTIC(++probes);
        }
        if (!duplicate && unique >= capacity / 2 && canGrow) {
            canGrow = gpuTlaGrowScalarTable<Tag>(heap, output, unique, slots, capacity, lease);
            if (canGrow) {
                bucket = (unsigned)gpuTlaMix64(key) & (capacity - 1);
                NEW_LEGACY_DIAGNOSTIC(++probes);
                while (slots[bucket] >= 0) {
                    bucket = (bucket + 1) & (capacity - 1);
                    NEW_LEGACY_DIAGNOSTIC(++probes);
                }
            }
        }
        NEW_LEGACY_DIAGNOSTIC({
            atomicAdd(&dNewLegacyTableCounters.probes, probes);
            atomicAdd(&dNewLegacyTableCounters.searches, 1ULL);
            atomicMax(&dNewLegacyTableCounters.maxProbe, probes);
        });
        if (!duplicate && unique < capacity / 2) slots[bucket] = unique;
        else if (!duplicate) {
            NEW_LEGACY_DIAGNOSTIC(atomicAdd(&dNewLegacyTableCounters.fallbacks, 1ULL));
            for (int j = 0; j < unique; ++j) {
                NEW_LEGACY_DIAGNOSTIC(atomicAdd(&dNewLegacyTableCounters.comparisons, 1ULL));
                if (gpuTlaScalarSetMemberMatches<Tag>(heap, (int)output[j], reference, key)) {
                    duplicate = true;
                    break;
                }
            }
        }
        if (!duplicate) output[unique++] = reference;
    }
    NEW_LEGACY_DIAGNOSTIC({
        atomicAdd(&dNewLegacyTableCounters.distinct[newLegacySizeBucket(unique)], 1ULL);
        atomicMax(&dNewLegacyTableCounters.maxDistinct, (unsigned long long)unique);
    });
    return unique;
}

template<typename Offset>
__device__ int gpuTlaCopyDistinctScalarSet(const long long* heap, const Offset* elems, int count,
        long long* output) {
    const int tag = gpuTlaTag(heap[elems[0]]);
    switch (tag) {
    case GPU_TLA_TAG_INT: {
        const int unique = gpuTlaCopyNarrowIntegerSet(heap, elems, count, output);
        if (unique >= 0) return unique;
        return gpuTlaCopyScalarSetWithTable<GPU_TLA_TAG_INT>(heap, elems, count, output);
    }
    case GPU_TLA_TAG_INTERVAL:
        return gpuTlaCopyScalarSetWithTable<GPU_TLA_TAG_INTERVAL>(heap, elems, count, output);
    case GPU_TLA_TAG_BOOL:
        return gpuTlaCopyBooleanSet(heap, elems, count, output);
    case GPU_TLA_TAG_MODEL:
        return gpuTlaCopyScalarSetWithTable<GPU_TLA_TAG_MODEL>(heap, elems, count, output);
    case GPU_TLA_TAG_STRING:
        return gpuTlaCopyScalarSetWithTable<GPU_TLA_TAG_STRING>(heap, elems, count, output);
    default:
        return -1;
    }
}

// A null output counts distinct members without allocating another heap object.
template<typename Offset>
__device__ __noinline__ int gpuTlaDistinctSetWithTable(const long long* heap, const Offset* elems,
        int count, long long* output) {
    NewLegacySetSlot localSlots[NEW_LEGACY_SET_SLOTS];
    NewLegacySetSlot* slots = localSlots;
    NewLegacyExpansionLease lease;
    bool canGrow = true;
    NEW_LEGACY_DIAGNOSTIC({
        atomicAdd(&dNewLegacyTableCounters.tables, 1ULL);
        atomicAdd(&dNewLegacyTableCounters.physical[newLegacySizeBucket(count)], 1ULL);
    });
    int capacity = 4;
    while (capacity < 2 * count && capacity < NEW_LEGACY_SET_SLOTS) capacity *= 2;
    for (int i = 0; i < capacity; ++i) slots[i].ordinal = -1;
    int unique = 0;
    for (int i = 0; i < count; ++i) {
        const GpuTlaValueRef candidate{heap, (int)elems[i]};
        bool duplicate = false;
        const unsigned signature = (unsigned)newLegacyChildFingerprint(candidate, nullptr, 0);
        unsigned bucket = signature & (capacity - 1);
#ifdef TLC_NEW_LEGACY_DIAGNOSTICS
        unsigned long long probes = 1;
#endif
        while (slots[bucket].ordinal >= 0) {
            if (slots[bucket].signature == signature
                    && newLegacyEqual(candidate, {heap, (int)elems[slots[bucket].ordinal]})) {
                duplicate = true;
                break;
            }
            bucket = (bucket + 1) & (capacity - 1);
            NEW_LEGACY_DIAGNOSTIC(++probes);
        }
        if (!duplicate && unique >= capacity / 2 && canGrow) {
            canGrow = newLegacyGrowTable(slots, capacity, lease);
            if (canGrow) {
                bucket = signature & (capacity - 1);
                NEW_LEGACY_DIAGNOSTIC(++probes);
                while (slots[bucket].ordinal >= 0) {
                    bucket = (bucket + 1) & (capacity - 1);
                    NEW_LEGACY_DIAGNOSTIC(++probes);
                }
            }
        }
        NEW_LEGACY_DIAGNOSTIC({
            atomicAdd(&dNewLegacyTableCounters.probes, probes);
            atomicAdd(&dNewLegacyTableCounters.searches, 1ULL);
            atomicMax(&dNewLegacyTableCounters.maxProbe, probes);
        });
        if (!duplicate && unique < capacity / 2) slots[bucket] = {signature, i};
        else if (!duplicate) {
            NEW_LEGACY_DIAGNOSTIC(atomicAdd(&dNewLegacyTableCounters.fallbacks, 1ULL));
            const int limit = output ? unique : i;
            for (int j = 0; j < limit; ++j) {
                NEW_LEGACY_DIAGNOSTIC(atomicAdd(&dNewLegacyTableCounters.comparisons, 1ULL));
                const int existing = (int)(output ? output[j] : elems[j]);
                if (newLegacyEqual(candidate, {heap, existing})) {
                    duplicate = true;
                    break;
                }
            }
        }
        if (!duplicate) {
            if (output) output[unique] = candidate.offset;
            ++unique;
        }
    }
    NEW_LEGACY_DIAGNOSTIC({
        atomicAdd(&dNewLegacyTableCounters.distinct[newLegacySizeBucket(unique)], 1ULL);
        atomicMax(&dNewLegacyTableCounters.maxDistinct, (unsigned long long)unique);
    });
    return unique;
}

template<typename Offset>
__device__ int gpuTlaDistinctSet(const long long* heap, const Offset* elems, int count,
        long long* output) {
    if (output) {
        const int scalarCount = gpuTlaCopyDistinctScalarSet(heap, elems, count, output);
        if (scalarCount >= 0) return scalarCount;
    }
    if (count == 2) {
        const bool equal = newLegacyEqual({heap, (int)elems[0]}, {heap, (int)elems[1]});
        if (output) {
            output[0] = elems[0];
            if (!equal) output[1] = elems[1];
        }
        return equal ? 1 : 2;
    }
    // Scalar construction may have written a prefix. Restart from the original input.
    return gpuTlaDistinctSetWithTable(heap, elems, count, output);
}

__device__ __forceinline__ unsigned gpuTlaProvenUniqueSetAux() {
    return dSemanticIdentityMode == GPU_IDENTITY_NEW_LEGACY64 ? GPU_TLA_SET_UNIQUE : 0U;
}

// FILTER and MAP compare each retained value against their output.
__device__ __forceinline__ void gpuTlaFinalizeDerivedSet(long long* heap, int offset, int count) {
    heap[offset] = gpuTlaMakeHeader(GPU_TLA_TAG_SET_ENUM, count, gpuTlaProvenUniqueSetAux());
}

enum class GpuTlaSetConstruction { Unchecked, Literal, ProvenUnique };

__device__ bool gpuTlaAllocSetEnum(long long* heap, int* heapTop, int heapWords, const int* elems, int count,
        GpuTlaValueRef* out, GpuTlaSetConstruction construction = GpuTlaSetConstruction::Unchecked) {
    if (count < 0) return false;
    int off = -1;
    if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + count, &off)) return false;
    int unique = -1;
    if (count > 1 && construction == GpuTlaSetConstruction::Literal
            && dSemanticIdentityMode == GPU_IDENTITY_NEW_LEGACY64) {
        unique = gpuTlaDistinctSet(heap, elems, count, heap + off + 1);
    }
    if (unique >= 0) {
        heap[off] = gpuTlaMakeHeader(GPU_TLA_TAG_SET_ENUM, unique, GPU_TLA_SET_UNIQUE);
    } else {
        for (int i = 0; i < count; i++) heap[off + 1 + i] = (long long) elems[i];
        const unsigned aux = count <= 1 || construction == GpuTlaSetConstruction::ProvenUnique
                ? gpuTlaProvenUniqueSetAux() : 0U;
        heap[off] = gpuTlaMakeHeader(GPU_TLA_TAG_SET_ENUM, count, aux);
    }
    out->heap = heap;
    out->offset = off;
    return true;
}

__device__ __noinline__ bool gpuTlaCopyDistinctDomain(long long* heap, int* heapTop, int heapWords,
        GpuTlaValueRef* domain, int count) {
    // The evaluator uses one heap with offsets shared by constants, inputs and new values.
    if (domain->heap != heap) return false;
    const auto* elems = heap + domain->offset + 1;
    int offset = -1;
    if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + count, &offset)) return false;
    const int unique = gpuTlaDistinctSet(heap, elems, count, heap + offset + 1);
    heap[offset] = gpuTlaMakeHeader(GPU_TLA_TAG_SET_ENUM, unique, GPU_TLA_SET_UNIQUE);
    *domain = {heap, offset};
    return true;
}

__device__ __forceinline__ bool gpuTlaPrepareSetDomain(long long* heap, int* heapTop, int heapWords,
        GpuTlaValueRef* domain) {
    if (dSemanticIdentityMode != GPU_IDENTITY_NEW_LEGACY64) return true;
    const auto header = gpuTlaHeader(*domain);
    const int count = gpuTlaArity(header);
    if (gpuTlaTag(header) != GPU_TLA_TAG_SET_ENUM || count < 2
            || (gpuTlaAux(header) & GPU_TLA_SET_UNIQUE) != 0) return true;
    return gpuTlaCopyDistinctDomain(heap, heapTop, heapWords, domain, count);
}

__device__ bool gpuTlaAllocTuple(long long* heap, int* heapTop, int heapWords, const int* elems, int count,
        GpuTlaValueRef* out) {
    if (count < 0) return false;
    int off = -1;
    if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + count, &off)) return false;
    heap[off] = gpuTlaMakeHeader(GPU_TLA_TAG_TUPLE, count, 0U);
    for (int i = 0; i < count; i++) heap[off + 1 + i] = (long long) elems[i];
    out->heap = heap;
    out->offset = off;
    return true;
}

__device__ bool gpuTlaAppendUniqueOffset(const long long* heap, int* elems, int* count,
        int maxCount, int candidate, int* capacityError) {
    GpuTlaValueRef cand;
    cand.heap = heap;
    cand.offset = candidate;
    for (int i = 0; i < *count; i++) {
        GpuTlaValueRef existing;
        existing.heap = heap;
        existing.offset = elems[i];
        if (gpuTlaEqualsDispatch(existing, cand)) return true;
    }
    if (*count >= maxCount) {
        if (capacityError != NULL) *capacityError = 1;
        return false;
    }
    elems[(*count)++] = candidate;
    return true;
}

__device__ bool gpuTlaCollectSetElements(long long* heap, int* heapTop, int heapWords, const GpuTlaValueRef set,
        int* elems, int* count, int maxCount, int* capacityError) {
    const int tag = gpuTlaTag(gpuTlaHeader(set));
    if (tag == GPU_TLA_TAG_SET_ENUM) {
        const int arity = gpuTlaArity(gpuTlaHeader(set));
        for (int i = 0; i < arity; i++) {
            if (!gpuTlaAppendUniqueOffset(heap, elems, count, maxCount,
                    gpuTlaChild(set, i).offset, capacityError)) return false;
        }
        return true;
    }
    if (tag == GPU_TLA_TAG_INTERVAL) {
        const int low = (int) gpuTlaPayload(set, 0);
        const int size = gpuTlaIntervalSize(set);
        for (int i = 0; i < size; i++) {
            GpuTlaValueRef iv;
            if (!gpuTlaAllocInt(heap, heapTop, heapWords, low + i, &iv)) return false;
            if (!gpuTlaAppendUniqueOffset(heap, elems, count, maxCount, iv.offset, capacityError)) return false;
        }
        return true;
    }
    return false;
}

__device__ bool gpuTlaDomain(long long* heap, int* heapTop, int heapWords,
        const GpuTlaValueRef value, GpuTlaValueRef* out, int* capacityError) {
    const long long h = gpuTlaHeader(value);
    const int tag = gpuTlaTag(h);
    const int arity = gpuTlaArity(h);
    if (tag == GPU_TLA_TAG_TUPLE) {
        return gpuTlaAllocInterval(heap, heapTop, heapWords, 1, arity, out);
    }
    if (tag == GPU_TLA_TAG_RECORD) {
        const int setWords = 1 + arity;
        int offset;
        if (!gpuTlaAllocWords(heap, heapTop, heapWords, setWords + 2 * arity, &offset)) return false;
        heap[offset] = gpuTlaMakeHeader(GPU_TLA_TAG_SET_ENUM, arity, GPU_TLA_SET_UNIQUE);
        for (int i = 0; i < arity; ++i) {
            const int field = offset + setWords + 2 * i;
            const auto id = gpuTlaPayload(value, i);
            heap[offset + 1 + i] = field;
            heap[field] = gpuTlaMakeHeader(GPU_TLA_TAG_STRING, 0, (unsigned int)id);
            heap[field + 1] = id;
        }
        *out = {heap, offset};
        return true;
    }
    if (tag == GPU_TLA_TAG_FCN_RCD) {
        if (gpuTlaAux(h) == GPU_TLA_FCN_DOMAIN_INTERVAL) {
            return gpuTlaAllocInterval(heap, heapTop, heapWords, (int) gpuTlaPayload(value, 0), (int) gpuTlaPayload(value, 1), out);
        }
        if (arity > 256) {
            if (capacityError != NULL) *capacityError = 1;
            return false;
        }
        int elems[256];
        int count = 0;
        for (int i = 0; i < arity; i++) {
            if (!gpuTlaAppendUniqueOffset(heap, elems, &count, 256,
                    (int) gpuTlaPayload(value, i), capacityError)) return false;
        }
        return gpuTlaAllocSetEnum(heap, heapTop, heapWords, elems, count, out,
            GpuTlaSetConstruction::ProvenUnique);
    }
    return false;
}

__device__ bool gpuTlaUnion(long long* heap, int* heapTop, int heapWords,
        const GpuTlaValueRef setOfSets, GpuTlaValueRef* out, int* capacityError) {
    if (gpuTlaTag(gpuTlaHeader(setOfSets)) != GPU_TLA_TAG_SET_ENUM) return false;
    const int outer = gpuTlaArity(gpuTlaHeader(setOfSets));
    int elems[512];
    int count = 0;
    for (int i = 0; i < outer; i++) {
        GpuTlaValueRef child = gpuTlaChild(setOfSets, i);
        const int tag = gpuTlaTag(gpuTlaHeader(child));
        if (tag == GPU_TLA_TAG_SET_ENUM) {
            const int arity = gpuTlaArity(gpuTlaHeader(child));
            for (int j = 0; j < arity; j++) {
                if (!gpuTlaAppendUniqueOffset(heap, elems, &count, 512,
                        gpuTlaChild(child, j).offset, capacityError)) return false;
            }
        } else if (tag == GPU_TLA_TAG_INTERVAL) {
            const int low = (int) gpuTlaPayload(child, 0);
            const int size = gpuTlaIntervalSize(child);
            for (int j = 0; j < size; j++) {
                GpuTlaValueRef iv;
                if (!gpuTlaAllocInt(heap, heapTop, heapWords, low + j, &iv)) return false;
                if (!gpuTlaAppendUniqueOffset(heap, elems, &count, 512, iv.offset, capacityError)) return false;
            }
        } else {
            return false;
        }
    }
    return gpuTlaAllocSetEnum(heap, heapTop, heapWords, elems, count, out,
            GpuTlaSetConstruction::ProvenUnique);
}

__device__ bool gpuTlaAllocRecord(long long* heap, int* heapTop, int heapWords, const long long* fields,
        const int* values, int count, GpuTlaValueRef* out) {
    if (count < 0) return false;
    int off = -1;
    if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + 2 * count, &off)) return false;
    heap[off] = gpuTlaMakeHeader(GPU_TLA_TAG_RECORD, count, 0U);
    for (int i = 0; i < count; i++) {
        heap[off + 1 + i] = fields[i];
        heap[off + 1 + count + i] = (long long) values[i];
    }
    out->heap = heap;
    out->offset = off;
    return true;
}

__device__ bool gpuTlaAllocFcnRcdExplicit(long long* heap, int* heapTop, int heapWords, const long long* domains,
        const int* values, int count, GpuTlaValueRef* out) {
    if (count < 0) return false;
    int off = -1;
    if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + 2 * count, &off)) return false;
    heap[off] = gpuTlaMakeHeader(GPU_TLA_TAG_FCN_RCD, count, GPU_TLA_FCN_DOMAIN_EXPLICIT);
    for (int i = 0; i < count; i++) {
        heap[off + 1 + i] = domains[i];
        heap[off + 1 + count + i] = (long long) values[i];
    }
    out->heap = heap;
    out->offset = off;
    return true;
}

__device__ __noinline__ bool gpuTlaAllocRecordSetOne(long long* heap, int* heapTop, int heapWords, long long fieldId,
        const GpuTlaValueRef valuesSet, GpuTlaValueRef* out, int* capacityError) {
    int elems[512];
    int count = 0;
    if (!gpuTlaCollectSetElements(heap, heapTop, heapWords, valuesSet,
            elems, &count, 512, capacityError)) return false;
    int off = -1;
    if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + count, &off)) return false;
    // Distinct field values give distinct one-field records.
    heap[off] = gpuTlaMakeHeader(GPU_TLA_TAG_SET_ENUM, count, gpuTlaProvenUniqueSetAux());
    for (int i = 0; i < count; i++) {
        long long fields[1];
        int values[1];
        fields[0] = fieldId;
        values[0] = elems[i];
        GpuTlaValueRef rec;
        if (!gpuTlaAllocRecord(heap, heapTop, heapWords, fields, values, 1, &rec)) return false;
        heap[off + 1 + i] = (long long) rec.offset;
    }
    out->heap = heap;
    out->offset = off;
    return true;
}

__device__ bool gpuTlaRecordAppend(long long* heap, int* heapTop, int heapWords, const GpuTlaValueRef record,
        long long fieldId, const GpuTlaValueRef value, GpuTlaValueRef* out, int* capacityError);

__device__ __noinline__ bool gpuTlaAllocRecordSetAppend(long long* heap, int* heapTop, int heapWords, const GpuTlaValueRef recordSet,
        long long fieldId, const GpuTlaValueRef valuesSet, GpuTlaValueRef* out, int* capacityError) {
    int records[512];
    int recordCount = 0;
    int elems[512];
    int valueCount = 0;
    if (!gpuTlaCollectSetElements(heap, heapTop, heapWords, recordSet,
            records, &recordCount, 512, capacityError)) return false;
    if (!gpuTlaCollectSetElements(heap, heapTop, heapWords, valuesSet,
            elems, &valueCount, 512, capacityError)) return false;
    const long long total64 = (long long) recordCount * (long long) valueCount;
    if (total64 < 0 || total64 > 512) {
        if (capacityError != NULL) *capacityError = 1;
        return false;
    }
    const int total = (int) total64;
    int off = -1;
    if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + total, &off)) return false;
    heap[off] = gpuTlaMakeHeader(GPU_TLA_TAG_SET_ENUM, total, 0U);
    int pos = 0;
    for (int i = 0; i < recordCount; i++) {
        GpuTlaValueRef record;
        record.heap = heap;
        record.offset = records[i];
        for (int j = 0; j < valueCount; j++) {
            GpuTlaValueRef value;
            value.heap = heap;
            value.offset = elems[j];
            GpuTlaValueRef rec;
            if (!gpuTlaRecordAppend(heap, heapTop, heapWords, record,
                    fieldId, value, &rec, capacityError)) return false;
            heap[off + 1 + pos++] = (long long) rec.offset;
        }
    }
    out->heap = heap;
    out->offset = off;
    return true;
}

__device__ __noinline__ bool gpuTlaAllocSetOfFcns(long long* heap, int* heapTop, int heapWords, const GpuTlaValueRef domainSet,
        const GpuTlaValueRef rangeSet, GpuTlaValueRef* out, int* capacityError) {
    int domainOffsets[256];
    long long domains[256];
    int domainCount = 0;
    int elems[256];
    int valueCount = 0;
    GpuTlaValueRef domain = domainSet;
    if (!gpuTlaPrepareSetDomain(heap, heapTop, heapWords, &domain)) return false;
    if (!gpuTlaCollectSetElements(heap, heapTop, heapWords, domain,
            domainOffsets, &domainCount, 256, capacityError)) return false;
    for (int i = 0; i < domainCount; i++) domains[i] = (long long) domainOffsets[i];
    if (!gpuTlaCollectSetElements(heap, heapTop, heapWords, rangeSet,
            elems, &valueCount, 256, capacityError)) return false;
    long long total64 = 1LL;
    for (int i = 0; i < domainCount; i++) {
        total64 *= (long long) valueCount;
        if (total64 < 0 || total64 > 512) {
            if (capacityError != NULL) *capacityError = 1;
            return false;
        }
    }
    const int total = (int) total64;
    int off = -1;
    if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + total, &off)) return false;
    // Each combination assigns different values on the same distinct keys.
    heap[off] = gpuTlaMakeHeader(GPU_TLA_TAG_SET_ENUM, total, gpuTlaProvenUniqueSetAux());
    int values[256];
    for (int combo = 0; combo < total; combo++) {
        long long q = combo;
        for (int i = 0; i < domainCount; i++) {
            const int choice = (int) (q % valueCount);
            q /= valueCount;
            values[i] = elems[choice];
        }
        GpuTlaValueRef fcn;
        if (!gpuTlaAllocFcnRcdExplicit(heap, heapTop, heapWords, domains, values, domainCount, &fcn)) return false;
        heap[off + 1 + combo] = (long long) fcn.offset;
    }
    out->heap = heap;
    out->offset = off;
    return true;
}

__device__ __noinline__ bool gpuTlaFcnFromPairs(long long* heap, int* heapTop, int heapWords,
        const GpuTlaValueRef pairSet, GpuTlaValueRef* out, int* capacityError) {
    if (gpuTlaTag(gpuTlaHeader(pairSet)) != GPU_TLA_TAG_SET_ENUM) return false;
    const int pairCount = gpuTlaArity(gpuTlaHeader(pairSet));
    if (pairCount > 512) {
        if (capacityError != NULL) *capacityError = 1;
        return false;
    }
    long long domains[512];
    int values[512];
    int count = 0;
    for (int i = 0; i < pairCount; i++) {
        const GpuTlaValueRef pair = gpuTlaChild(pairSet, i);
        if (gpuTlaTag(gpuTlaHeader(pair)) != GPU_TLA_TAG_TUPLE
                || gpuTlaArity(gpuTlaHeader(pair)) != 2) return false;
        const GpuTlaValueRef domain = gpuTlaChild(pair, 0);
        const GpuTlaValueRef value = gpuTlaChild(pair, 1);
        int duplicate = -1;
        for (int j = 0; j < count; j++) {
            GpuTlaValueRef existing;
            existing.heap = heap;
            existing.offset = (int) domains[j];
            if (gpuTlaEqualsDispatch(existing, domain)) {
                duplicate = j;
                break;
            }
        }
        if (duplicate >= 0) {
            GpuTlaValueRef existingValue;
            existingValue.heap = heap;
            existingValue.offset = values[duplicate];
            if (!gpuTlaEqualsDispatch(existingValue, value)) return false;
            continue;
        }
        domains[count] = (long long) domain.offset;
        values[count] = value.offset;
        count++;
    }
    return gpuTlaAllocFcnRcdExplicit(heap, heapTop, heapWords, domains, values, count, out);
}

__device__ bool gpuTlaRecordAppend(long long* heap, int* heapTop, int heapWords, const GpuTlaValueRef record,
        long long fieldId, const GpuTlaValueRef value, GpuTlaValueRef* out, int* capacityError) {
    if (gpuTlaTag(gpuTlaHeader(record)) != GPU_TLA_TAG_RECORD) return false;
    const int arity = gpuTlaArity(gpuTlaHeader(record));
    if (arity >= 256) {
        if (capacityError != NULL) *capacityError = 1;
        return false;
    }
    int off = -1;
    if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + 2 * (arity + 1), &off)) return false;
    heap[off] = gpuTlaMakeHeader(GPU_TLA_TAG_RECORD, arity + 1, 0U);
    for (int i = 0; i < arity; i++) {
        heap[off + 1 + i] = gpuTlaPayload(record, i);
        heap[off + 1 + arity + 1 + i] = gpuTlaPayload(record, arity + i);
    }
    heap[off + 1 + arity] = fieldId;
    heap[off + 1 + 2 * arity + 1] = (long long) value.offset;
    out->heap = heap;
    out->offset = off;
    return true;
}

__device__ __noinline__ bool gpuTlaExplicitFunctionSelectField(
        GpuTlaValueRef function, int arity, long long fieldId, GpuTlaValueRef* out) {
    for (int i = 0; i < arity; ++i) {
        const auto key = gpuTlaChild(function, i);
        if (gpuTlaTag(gpuTlaHeader(key)) == GPU_TLA_TAG_STRING && gpuTlaPayload(key, 0) == fieldId) {
            *out = gpuTlaChild(function, arity + i);
            return true;
        }
    }
    return false;
}

__device__ bool gpuTlaRecordSelectByField(const GpuTlaValueRef record, long long fieldId, GpuTlaValueRef* out) {
    const auto header = gpuTlaHeader(record);
    const int arity = gpuTlaArity(header);
    const int tag = gpuTlaTag(header);
    if (tag != GPU_TLA_TAG_RECORD) {
        return tag == GPU_TLA_TAG_FCN_RCD && gpuTlaAux(header) == GPU_TLA_FCN_DOMAIN_EXPLICIT
                && dSemanticIdentityMode == GPU_IDENTITY_NEW_LEGACY64
                && gpuTlaExplicitFunctionSelectField(record, arity, fieldId, out);
    }
    for (int i = 0; i < arity; i++) {
        if (gpuTlaPayload(record, i) == fieldId) {
            out->heap = record.heap;
            out->offset = (int) gpuTlaPayload(record, arity + i);
            return true;
        }
    }
    return false;
}

__device__ bool gpuTlaExceptUpdate(long long* heap, int* heapTop, int heapWords, const GpuTlaValueRef base,
        const int* path, int pathLen, const GpuTlaValueRef rhs, GpuTlaValueRef* out,
        int* capacityError) {
    if (pathLen <= 0) {
        *out = rhs;
        return true;
    }
    GpuTlaValueRef key;
    key.heap = heap;
    key.offset = path[0];
    const int tag = gpuTlaTag(gpuTlaHeader(base));
    const int arity = gpuTlaArity(gpuTlaHeader(base));

    if (tag == GPU_TLA_TAG_FCN_RCD) {
        if (arity > 512) {
            if (capacityError != NULL) *capacityError = 1;
            return false;
        }
        int hit = -1;
        if (gpuTlaAux(gpuTlaHeader(base)) == GPU_TLA_FCN_DOMAIN_INTERVAL) {
            if (gpuTlaTag(gpuTlaHeader(key)) != GPU_TLA_TAG_INT) return false;
            const int x = gpuTlaSignedAux(gpuTlaHeader(key));
            const int low = (int) gpuTlaPayload(base, 0);
            const int high = (int) gpuTlaPayload(base, 1);
            if (x < low || x > high) return false;
            hit = x - low;
            GpuTlaValueRef oldVal;
            oldVal.heap = heap;
            oldVal.offset = (int) gpuTlaPayload(base, 2 + hit);
            GpuTlaValueRef newVal;
            if (!gpuTlaExceptUpdate(heap, heapTop, heapWords, oldVal,
                    path + 1, pathLen - 1, rhs, &newVal, capacityError)) return false;
            int off = -1;
            if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + 2 + arity, &off)) return false;
            heap[off] = gpuTlaMakeHeader(GPU_TLA_TAG_FCN_RCD, arity, GPU_TLA_FCN_DOMAIN_INTERVAL);
            heap[off + 1] = gpuTlaPayload(base, 0);
            heap[off + 2] = gpuTlaPayload(base, 1);
            for (int i = 0; i < arity; i++) heap[off + 3 + i] = gpuTlaPayload(base, 2 + i);
            heap[off + 3 + hit] = (long long) newVal.offset;
            out->heap = heap;
            out->offset = off;
            return true;
        }
        if (gpuTlaAux(gpuTlaHeader(base)) != GPU_TLA_FCN_DOMAIN_EXPLICIT) return false;
        for (int i = 0; i < arity; i++) {
            GpuTlaValueRef domain;
            domain.heap = heap;
            domain.offset = (int) gpuTlaPayload(base, i);
            if (gpuTlaEqualsDispatch(domain, key)) hit = i;
        }
        if (hit < 0) return false;
        GpuTlaValueRef oldVal;
        oldVal.heap = heap;
        oldVal.offset = (int) gpuTlaPayload(base, arity + hit);
        GpuTlaValueRef newVal;
        if (!gpuTlaExceptUpdate(heap, heapTop, heapWords, oldVal,
                path + 1, pathLen - 1, rhs, &newVal, capacityError)) return false;
        int off = -1;
        if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + 2 * arity, &off)) return false;
        heap[off] = gpuTlaMakeHeader(GPU_TLA_TAG_FCN_RCD, arity, GPU_TLA_FCN_DOMAIN_EXPLICIT);
        for (int i = 0; i < arity; i++) {
            heap[off + 1 + i] = gpuTlaPayload(base, i);
            heap[off + 1 + arity + i] = i == hit
                    ? (long long) newVal.offset : gpuTlaPayload(base, arity + i);
        }
        out->heap = heap;
        out->offset = off;
        return true;
    }

    if (tag == GPU_TLA_TAG_TUPLE) {
        if (gpuTlaTag(gpuTlaHeader(key)) != GPU_TLA_TAG_INT) return false;
        const int index = gpuTlaSignedAux(gpuTlaHeader(key));
        if (index < 1 || index > arity) return false;
        if (arity > 512) {
            if (capacityError != NULL) *capacityError = 1;
            return false;
        }
        GpuTlaValueRef oldVal = gpuTlaChild(base, index - 1);
        GpuTlaValueRef newVal;
        if (!gpuTlaExceptUpdate(heap, heapTop, heapWords, oldVal,
                path + 1, pathLen - 1, rhs, &newVal, capacityError)) return false;
        int off = -1;
        if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + arity, &off)) return false;
        heap[off] = gpuTlaMakeHeader(GPU_TLA_TAG_TUPLE, arity, 0U);
        for (int i = 0; i < arity; i++) {
            heap[off + 1 + i] = i == index - 1
                    ? (long long) newVal.offset : gpuTlaPayload(base, i);
        }
        out->heap = heap;
        out->offset = off;
        return true;
    }

    if (tag == GPU_TLA_TAG_RECORD) {
        if (arity > 512) {
            if (capacityError != NULL) *capacityError = 1;
            return false;
        }
        int hit = -1;
        for (int i = 0; i < arity; i++) {
            if (gpuTlaRecordFieldMatches(gpuTlaPayload(base, i), key)) hit = i;
        }
        if (hit < 0) return false;
        GpuTlaValueRef oldVal;
        oldVal.heap = heap;
        oldVal.offset = (int) gpuTlaPayload(base, arity + hit);
        GpuTlaValueRef newVal;
        if (!gpuTlaExceptUpdate(heap, heapTop, heapWords, oldVal,
                path + 1, pathLen - 1, rhs, &newVal, capacityError)) return false;
        int off = -1;
        if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + 2 * arity, &off)) return false;
        heap[off] = gpuTlaMakeHeader(GPU_TLA_TAG_RECORD, arity, 0U);
        for (int i = 0; i < arity; i++) {
            heap[off + 1 + i] = gpuTlaPayload(base, i);
            heap[off + 1 + arity + i] = i == hit
                    ? (long long) newVal.offset : gpuTlaPayload(base, arity + i);
        }
        out->heap = heap;
        out->offset = off;
        return true;
    }

    return false;
}

__device__ bool gpuTlaSetUnion(long long* heap, int* heapTop, int heapWords, const GpuTlaValueRef left,
        const GpuTlaValueRef right, GpuTlaValueRef* out, int* capacityError) {
    int elems[512];
    int count = 0;
    if (!gpuTlaCollectSetElements(heap, heapTop, heapWords, left,
            elems, &count, 512, capacityError)) return false;
    if (!gpuTlaCollectSetElements(heap, heapTop, heapWords, right,
            elems, &count, 512, capacityError)) return false;
    return gpuTlaAllocSetEnum(heap, heapTop, heapWords, elems, count, out,
            GpuTlaSetConstruction::ProvenUnique);
}

__device__ bool gpuTlaSetIntersect(long long* heap, int* heapTop, int heapWords, const GpuTlaValueRef left,
        const GpuTlaValueRef right, GpuTlaValueRef* out, int* capacityError) {
    int leftElems[512];
    int leftCount = 0;
    int elems[512];
    int count = 0;
    if (!gpuTlaCollectSetElements(heap, heapTop, heapWords, left,
            leftElems, &leftCount, 512, capacityError)) return false;
    for (int i = 0; i < leftCount; i++) {
        GpuTlaValueRef elem;
        elem.heap = heap;
        elem.offset = leftElems[i];
        if (gpuTlaMember(elem, right)) {
            if (!gpuTlaAppendUniqueOffset(heap, elems, &count, 512,
                    elem.offset, capacityError)) return false;
        }
    }
    return gpuTlaAllocSetEnum(heap, heapTop, heapWords, elems, count, out,
            GpuTlaSetConstruction::ProvenUnique);
}

__device__ bool gpuTlaSetDiff(long long* heap, int* heapTop, int heapWords, const GpuTlaValueRef left,
        const GpuTlaValueRef right, GpuTlaValueRef* out, int* capacityError) {
    int leftElems[512];
    int leftCount = 0;
    int elems[512];
    int count = 0;
    if (!gpuTlaCollectSetElements(heap, heapTop, heapWords, left,
            leftElems, &leftCount, 512, capacityError)) return false;
    for (int i = 0; i < leftCount; i++) {
        GpuTlaValueRef elem;
        elem.heap = heap;
        elem.offset = leftElems[i];
        if (!gpuTlaMember(elem, right)) {
            if (!gpuTlaAppendUniqueOffset(heap, elems, &count, 512,
                    elem.offset, capacityError)) return false;
        }
    }
    return gpuTlaAllocSetEnum(heap, heapTop, heapWords, elems, count, out,
            GpuTlaSetConstruction::ProvenUnique);
}

__device__ bool gpuTlaSubset(long long* heap, int* heapTop, int heapWords,
        const GpuTlaValueRef baseSet, GpuTlaValueRef* out, int* capacityError) {
    int elems[16];
    int count = 0;
    const int tag = gpuTlaTag(gpuTlaHeader(baseSet));
    if (tag == GPU_TLA_TAG_SET_ENUM) {
        const int arity = gpuTlaArity(gpuTlaHeader(baseSet));
        if (arity > 16) {
            if (capacityError != NULL) *capacityError = 1;
            return false;
        }
        for (int i = 0; i < arity; i++) {
            if (!gpuTlaAppendUniqueOffset(heap, elems, &count, 16,
                    gpuTlaChild(baseSet, i).offset, capacityError)) return false;
        }
    } else if (tag == GPU_TLA_TAG_INTERVAL) {
        const int size = gpuTlaIntervalSize(baseSet);
        if (size > 16) {
            if (capacityError != NULL) *capacityError = 1;
            return false;
        }
        const int low = (int) gpuTlaPayload(baseSet, 0);
        for (int i = 0; i < size; i++) {
            GpuTlaValueRef iv;
            if (!gpuTlaAllocInt(heap, heapTop, heapWords, low + i, &iv)) return false;
            elems[count++] = iv.offset;
        }
    } else {
        return false;
    }

    const int subsetCount = 1 << count;
    int outOff = -1;
    if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + subsetCount, &outOff)) return false;
    // A different mask selects a different subset of the distinct base members.
    heap[outOff] = gpuTlaMakeHeader(GPU_TLA_TAG_SET_ENUM, subsetCount, gpuTlaProvenUniqueSetAux());
    out->heap = heap;
    out->offset = outOff;
    for (int mask = 0; mask < subsetCount; mask++) {
        int memberOffsets[16];
        int memberCount = 0;
        for (int i = 0; i < count; i++) {
            if (((mask >> i) & 1) != 0) memberOffsets[memberCount++] = elems[i];
        }
        GpuTlaValueRef subset;
        if (!gpuTlaAllocSetEnum(heap, heapTop, heapWords, memberOffsets, memberCount, &subset,
                GpuTlaSetConstruction::ProvenUnique)) return false;
        heap[outOff + 1 + mask] = (long long) subset.offset;
    }
    return true;
}

__device__ int gpuTlaPushIntResult(GpuTlaEvalSlot* stack, int* sp, long long value, long long* heap,
        int* heapTop, int heapWords) {
    if (value < -2147483648LL || value > 2147483647LL) return GPU_TLA_IR_STATUS_ARITHMETIC_ERROR;
    GpuTlaValueRef ref;
    if (!gpuTlaAllocInt(heap, heapTop, heapWords, (int) value, &ref)) return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
    if (!gpuTlaPush(stack, sp, gpuTlaRefSlot(ref.heap, ref.offset))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
    return GPU_TLA_IR_STATUS_OK;
}

__device__ bool gpuTlaEnumSize(const GpuTlaValueRef setRef, int* outSize) {
    const int tag = gpuTlaTag(gpuTlaHeader(setRef));
    if (tag == GPU_TLA_TAG_SET_ENUM) {
        *outSize = gpuTlaArity(gpuTlaHeader(setRef));
        return true;
    }
    if (tag == GPU_TLA_TAG_INTERVAL) {
        *outSize = gpuTlaIntervalSize(setRef);
        return true;
    }
    return false;
}

__device__ bool gpuTlaSetCardinality(const GpuTlaValueRef set, int* size) {
    if (!gpuTlaEnumSize(set, size)) return false;
    const auto header = gpuTlaHeader(set);
    if (dSemanticIdentityMode == GPU_IDENTITY_NEW_LEGACY64 && *size > 1
            && gpuTlaTag(header) == GPU_TLA_TAG_SET_ENUM
            && (gpuTlaAux(header) & GPU_TLA_SET_UNIQUE) == 0) {
        *size = gpuTlaDistinctSet(set.heap, set.heap + set.offset + 1, *size, nullptr);
    }
    return true;
}

__device__ bool gpuTlaSetContainsInt(const GpuTlaValueRef setRef, int value) {
    const int tag = gpuTlaTag(gpuTlaHeader(setRef));
    if (tag == GPU_TLA_TAG_INTERVAL) {
        return value >= (int) gpuTlaPayload(setRef, 0)
                && value <= (int) gpuTlaPayload(setRef, 1);
    }
    if (tag != GPU_TLA_TAG_SET_ENUM) return false;
    const int arity = gpuTlaArity(gpuTlaHeader(setRef));
    for (int i = 0; i < arity; i++) {
        const GpuTlaValueRef candidate = gpuTlaChild(setRef, i);
        const long long header = gpuTlaHeader(candidate);
        if (gpuTlaTag(header) == GPU_TLA_TAG_INT
                && gpuTlaSignedAux(header) == value) return true;
    }
    return false;
}

// Keep the same supported base types and size bound as the value-producing
// SUBSET instruction. The boolean consumer does not need an allocated set.
__device__ int gpuTlaPowersetBaseStatus(const GpuTlaValueRef base) {
    const long long header = gpuTlaHeader(base);
    long long size;
    switch (gpuTlaTag(header)) {
    case GPU_TLA_TAG_SET_ENUM:
        size = gpuTlaArity(header);
        break;
    case GPU_TLA_TAG_INTERVAL:
        size = (long long) gpuTlaPayload(base, 1) - (long long) gpuTlaPayload(base, 0) + 1;
        break;
    default:
        return GPU_TLA_IR_STATUS_TYPE_ERROR;
    }
    return size <= 16 ? GPU_TLA_IR_STATUS_OK : GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
}

__device__ bool gpuTlaPowersetMember(const GpuTlaValueRef element, const GpuTlaValueRef base) {
    const long long header = gpuTlaHeader(element);
    switch (gpuTlaTag(header)) {
    case GPU_TLA_TAG_SET_ENUM:
        for (int i = 0; i < gpuTlaArity(header); ++i) {
            if (!gpuTlaMember(gpuTlaChild(element, i), base)) return false;
        }
        return true;
    case GPU_TLA_TAG_INTERVAL: {
        const long long low = (int) gpuTlaPayload(element, 0);
        const long long high = (int) gpuTlaPayload(element, 1);
        if (high - low + 1 > 16) return false; // The base has at most 16 elements.
        for (long long i = low; i <= high; ++i) {
            if (!gpuTlaSetContainsInt(base, (int) i)) return false;
        }
        return true;
    }
    default:
        return false;
    }
}

template<bool PowersetRange = false>
__device__ __forceinline__ bool gpuTlaFunctionRangeMember(
        const GpuTlaValueRef value, const GpuTlaValueRef range) {
    if constexpr (PowersetRange) return gpuTlaPowersetMember(value, range);
    return gpuTlaMember(value, range);
}

__device__ bool gpuTlaExplicitSetContainsField(GpuTlaValueRef domain, long long fieldId) {
    for (int i = 0, count = gpuTlaArity(gpuTlaHeader(domain)); i < count; ++i) {
        const auto key = gpuTlaChild(domain, i);
        if (gpuTlaTag(gpuTlaHeader(key)) == GPU_TLA_TAG_STRING && gpuTlaPayload(key, 0) == fieldId) {
            return true;
        }
    }
    return false;
}

template<bool PowersetRange>
__device__ __noinline__ bool gpuTlaRecordInFunctionSet(GpuTlaValueRef record, int arity,
        GpuTlaValueRef domain, GpuTlaValueRef range) {
    if (arity == 0) return true;
    if (gpuTlaTag(gpuTlaHeader(domain)) != GPU_TLA_TAG_SET_ENUM) return false;
    for (int i = 0; i < arity; ++i) {
        if (!gpuTlaExplicitSetContainsField(domain, gpuTlaPayload(record, i))
                || !gpuTlaFunctionRangeMember<PowersetRange>(gpuTlaChild(record, arity + i), range)) return false;
    }
    return true;
}

template<bool PowersetRange = false>
__device__ bool gpuTlaFunctionInSet(const GpuTlaValueRef function,
        const GpuTlaValueRef domainSet, const GpuTlaValueRef rangeSet) {
    const long long header = gpuTlaHeader(function);
    const int tag = gpuTlaTag(header);
    const int arity = gpuTlaArity(header);
    int domainSize = 0;
    if (!gpuTlaSetCardinality(domainSet, &domainSize) || domainSize != arity) return false;

    if (tag == GPU_TLA_TAG_TUPLE) {
        for (int i = 0; i < arity; i++) {
            if (!gpuTlaSetContainsInt(domainSet, i + 1)
                    || !gpuTlaFunctionRangeMember<PowersetRange>(gpuTlaChild(function, i), rangeSet)) return false;
        }
        return true;
    }
    if (tag == GPU_TLA_TAG_RECORD && dSemanticIdentityMode == GPU_IDENTITY_NEW_LEGACY64) {
        return gpuTlaRecordInFunctionSet<PowersetRange>(function, arity, domainSet, rangeSet);
    }
    if (tag != GPU_TLA_TAG_FCN_RCD) return false;

    const unsigned int domainKind = gpuTlaAux(header);
    if (domainKind == GPU_TLA_FCN_DOMAIN_INTERVAL) {
        const int low = (int) gpuTlaPayload(function, 0);
        const int high = (int) gpuTlaPayload(function, 1);
        if (gpuTlaIntervalSize(function) != arity) return false;
        for (int i = 0; i < arity; i++) {
            GpuTlaValueRef value;
            value.heap = function.heap;
            value.offset = (int) gpuTlaPayload(function, 2 + i);
            if (!gpuTlaSetContainsInt(domainSet, low + i)
                    || !gpuTlaFunctionRangeMember<PowersetRange>(value, rangeSet)) return false;
        }
        return high < low ? arity == 0 : high - low + 1 == arity;
    }
    if (domainKind != GPU_TLA_FCN_DOMAIN_EXPLICIT) return false;
    for (int i = 0; i < arity; i++) {
        GpuTlaValueRef domain;
        domain.heap = function.heap;
        domain.offset = (int) gpuTlaPayload(function, i);
        GpuTlaValueRef value;
        value.heap = function.heap;
        value.offset = (int) gpuTlaPayload(function, arity + i);
        if (!gpuTlaMember(domain, domainSet)
                || !gpuTlaFunctionRangeMember<PowersetRange>(value, rangeSet)) return false;
    }
    return true;
}

__device__ bool gpuTlaEnumChoiceOffset(long long* heap, int* heapTop, int heapWords, const GpuTlaValueRef setRef,
        int choice, int* outOffset) {
    const int tag = gpuTlaTag(gpuTlaHeader(setRef));
    if (tag == GPU_TLA_TAG_SET_ENUM) {
        if (choice < 0 || choice >= gpuTlaArity(gpuTlaHeader(setRef))) return false;
        *outOffset = gpuTlaChild(setRef, choice).offset;
        return true;
    }
    if (tag == GPU_TLA_TAG_INTERVAL) {
        const int low = (int) gpuTlaPayload(setRef, 0);
        const int size = gpuTlaIntervalSize(setRef);
        if (choice < 0 || choice >= size) return false;
        GpuTlaValueRef ref;
        if (!gpuTlaAllocInt(heap, heapTop, heapWords, low + choice, &ref)) return false;
        *outOffset = ref.offset;
        return true;
    }
    return false;
}

// CHOOSE must depend on the mathematical set, not its storage order. Reuse
// unified's TLC-compatible ordering without sorting/copying every other loop.
__device__ int gpuTlaChooseOffset(long long* heap, int* heapTop, int heapWords,
        const GpuTlaValueRef domain, bool hasPrevious, int previousOffset, int* outOffset) {
    const GpuSemanticRef set = semanticHeapRef(domain.heap, domain.offset, 0);
    const GpuSemanticRef previous = hasPrevious
            ? semanticHeapRef(heap, previousOffset, 0) : semanticIntRef(0);
    GpuSemanticRef next;
    if (!semanticSetNext(set, hasPrevious, previous, 0, &next)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
    if (next.virtualTag == GPU_TLA_TAG_INT) {
        GpuTlaValueRef value;
        if (!gpuTlaAllocInt(heap, heapTop, heapWords, next.virtualInt, &value)) {
            return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
        }
        *outOffset = value.offset;
    } else if (next.virtualTag < 0) {
        *outOffset = next.offset;
    } else return GPU_TLA_IR_STATUS_TYPE_ERROR;
    return GPU_TLA_IR_STATUS_OK;
}

// Sequences are represented by tuples whenever possible.  A function whose
// domain is exactly 1..n is also a TLA+ sequence; this is the representation
// produced by the bounded CHOOSE used by SetToSeq in the KV-store model.
__device__ bool gpuTlaSequenceLength(const GpuTlaValueRef value, int* outLength) {
    const long long header = gpuTlaHeader(value);
    const int tag = gpuTlaTag(header);
    if (tag == GPU_TLA_TAG_TUPLE) {
        *outLength = gpuTlaArity(header);
        return true;
    }
    if (tag != GPU_TLA_TAG_FCN_RCD) return false;
    const int arity = gpuTlaArity(header);
    if (gpuTlaAux(header) == GPU_TLA_FCN_DOMAIN_INTERVAL) {
        *outLength = ((int) gpuTlaPayload(value, 0) == 1)
                ? gpuTlaIntervalSize(value) : -1;
        return *outLength >= 0;
    }
    if (gpuTlaAux(header) != GPU_TLA_FCN_DOMAIN_EXPLICIT) return false;
    if (arity > 512) return false;
    bool seen[512];
    for (int i = 0; i < arity; i++) seen[i] = false;
    for (int i = 0; i < arity; i++) {
        GpuTlaValueRef domain;
        domain.heap = value.heap;
        domain.offset = (int) gpuTlaPayload(value, i);
        const long long domainHeader = gpuTlaHeader(domain);
        if (gpuTlaTag(domainHeader) != GPU_TLA_TAG_INT) return false;
        const int index = gpuTlaSignedAux(domainHeader);
        if (index < 1 || index > arity || seen[index - 1]) return false;
        seen[index - 1] = true;
    }
    *outLength = arity;
    return true;
}

__device__ bool gpuTlaSequenceElement(const GpuTlaValueRef value, int index, int* outOffset) {
    const long long header = gpuTlaHeader(value);
    const int tag = gpuTlaTag(header);
    const int arity = gpuTlaArity(header);
    if (index < 1) return false;
    if (tag == GPU_TLA_TAG_TUPLE) {
        if (index > arity) return false;
        *outOffset = (int) gpuTlaPayload(value, index - 1);
        return true;
    }
    if (tag != GPU_TLA_TAG_FCN_RCD) return false;
    if (gpuTlaAux(header) == GPU_TLA_FCN_DOMAIN_INTERVAL) {
        const int low = (int) gpuTlaPayload(value, 0);
        const int high = (int) gpuTlaPayload(value, 1);
        if (low != 1 || index > high) return false;
        *outOffset = (int) gpuTlaPayload(value, 2 + index - 1);
        return true;
    }
    if (gpuTlaAux(header) != GPU_TLA_FCN_DOMAIN_EXPLICIT || index > arity) return false;
    for (int i = 0; i < arity; i++) {
        GpuTlaValueRef domain;
        domain.heap = value.heap;
        domain.offset = (int) gpuTlaPayload(value, i);
        const long long domainHeader = gpuTlaHeader(domain);
        if (gpuTlaTag(domainHeader) == GPU_TLA_TAG_INT
                && gpuTlaSignedAux(domainHeader) == index) {
            *outOffset = (int) gpuTlaPayload(value, arity + i);
            return true;
        }
    }
    return false;
}

__device__ bool gpuTlaConcatSequences(long long* heap, int* heapTop, int heapWords,
        const GpuTlaValueRef left, const GpuTlaValueRef right, GpuTlaValueRef* out) {
    int leftLength = 0;
    int rightLength = 0;
    if (!gpuTlaSequenceLength(left, &leftLength)
            || !gpuTlaSequenceLength(right, &rightLength)) return false;
    if (leftLength < 0 || rightLength < 0
            || leftLength > 0x00ffffff - rightLength) return false;
    const int total = leftLength + rightLength;
    int offset = -1;
    if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + total, &offset)) return false;
    heap[offset] = gpuTlaMakeHeader(GPU_TLA_TAG_TUPLE, total, 0U);
    for (int i = 1; i <= leftLength; i++) {
        int child = -1;
        if (!gpuTlaSequenceElement(left, i, &child)) return false;
        heap[offset + i] = child;
    }
    for (int i = 1; i <= rightLength; i++) {
        int child = -1;
        if (!gpuTlaSequenceElement(right, i, &child)) return false;
        heap[offset + leftLength + i] = child;
    }
    out->heap = heap;
    out->offset = offset;
    return true;
}

__device__ bool gpuTlaExceptLookup(const GpuTlaValueRef base, const GpuTlaValueRef key, GpuTlaValueRef* out) {
    const int tag = gpuTlaTag(gpuTlaHeader(base));
    const int arity = gpuTlaArity(gpuTlaHeader(base));
    if (tag == GPU_TLA_TAG_TUPLE) {
        if (gpuTlaTag(gpuTlaHeader(key)) != GPU_TLA_TAG_INT) return false;
        const int index = gpuTlaSignedAux(gpuTlaHeader(key));
        if (index < 1 || index > arity) return false;
        *out = gpuTlaChild(base, index - 1);
        return true;
    }
    if (tag == GPU_TLA_TAG_RECORD) {
        for (int i = 0; i < arity; i++) {
            if (gpuTlaRecordFieldMatches((long long) gpuTlaPayload(base, i), key)) {
                out->heap = base.heap;
                out->offset = (int) gpuTlaPayload(base, arity + i);
                return true;
            }
        }
        return false;
    }
    if (tag == GPU_TLA_TAG_FCN_RCD) {
        if (gpuTlaAux(gpuTlaHeader(base)) == GPU_TLA_FCN_DOMAIN_INTERVAL) {
            if (gpuTlaTag(gpuTlaHeader(key)) != GPU_TLA_TAG_INT) return false;
            const int x = gpuTlaSignedAux(gpuTlaHeader(key));
            const int low = (int) gpuTlaPayload(base, 0);
            const int high = (int) gpuTlaPayload(base, 1);
            if (x < low || x > high) return false;
            out->heap = base.heap;
            out->offset = (int) gpuTlaPayload(base, 2 + x - low);
            return true;
        }
        for (int i = 0; i < arity; i++) {
            GpuTlaValueRef domain;
            domain.heap = base.heap;
            domain.offset = (int) gpuTlaPayload(base, i);
            if (gpuTlaEqualsDispatch(domain, key)) {
                out->heap = base.heap;
                out->offset = (int) gpuTlaPayload(base, arity + i);
                return true;
            }
        }
    }
    return false;
}

__device__ bool gpuTlaExceptSelect(const GpuTlaValueRef base, const int* path, int pathLen, GpuTlaValueRef* out) {
    GpuTlaValueRef cur = base;
    for (int i = 0; i < pathLen; i++) {
        GpuTlaValueRef key;
        key.heap = base.heap;
        key.offset = path[i];
        if (!gpuTlaExceptLookup(cur, key, &cur)) return false;
    }
    *out = cur;
    return true;
}

struct GpuTlaLoopFrame {
    int kind;
    int slot;
    int domainOffset;
    int size;
    int index;
    int baseSp;
    int bodyPc;
    int endPc;
    int outputOffset;
    int outputCount;
};

// Only the HasCalls=true evaluator owns this storage. A suspended frame is
// immutable while an argument is forced in its captured environment.
template<bool HasCalls> struct GpuTlaCallStorage {};
struct GpuTlaCallData {
    static const int FRAMES = 64, THUNKS = 512;
    long long locals[FRAMES][64];
    int returnPc[FRAMES], operandBase[FRAMES], loopBase[FRAMES];
    int reclaimThunks[FRAMES], forceId[FRAMES];
    struct Thunk { int entry, environment, ready; GpuTlaEvalSlot value; } thunks[THUNKS];
    int depth, thunkTop;
};

template<> struct GpuTlaCallStorage<true> { GpuTlaCallData* state; };
static GpuTlaCallData* gCallScratch = NULL;
static size_t gCallScratchCount = 0;
__device__ GpuTlaCallData* dCallScratch = NULL;
__device__ int dCallScratchCount = 0;

// Host-owned arena. Sequential launches on the existing compute stream reuse it.
// Each launched lane owns one slice. No allocation occurs on CALL or RETURN.
static bool gpuTlaEnsureCallScratch(JNIEnv* env, size_t lanes) {
    if (lanes == 0 || lanes > 2147483647ULL || lanes > SIZE_MAX / sizeof(GpuTlaCallData)) return false;
    if (lanes <= gCallScratchCount) return true;
    GpuTlaCallData* fresh = NULL;
    cudaError_t error = cudaMalloc(&fresh, lanes * sizeof(GpuTlaCallData));
    if (error == cudaSuccess) {
        error = cudaMemcpyToSymbol(dCallScratch, &fresh, sizeof(fresh));
        const int count = (int) lanes;
        if (error == cudaSuccess) error = cudaMemcpyToSymbol(dCallScratchCount, &count, sizeof(count));
    }
    if (error != cudaSuccess) {
        if (fresh) cudaFree(fresh);
        jclass exception = env->FindClass("java/lang/IllegalStateException");
        if (exception) env->ThrowNew(exception, "GPU recursive call arena allocation/publication failed");
        return false;
    }
    if (gCallScratch) cudaFree(gCallScratch);
    gCallScratch = fresh; gCallScratchCount = lanes;
    return true;
}

__device__ __noinline__ void gpuTlaCopyCallLocals(long long* destination, const long long* source, int count) {
    #pragma unroll 1
    for (int i = 0; i < count; i++) destination[i] = source[i];
}

// Keep the evaluator's explicit stacks out of its callers' frames so the
// evaluator and later fingerprint phases do not share one device-stack peak.
#define GPU_TLA_EVAL_CALLS 0
__device__ __noinline__ int gpuTlaEvalIrDevice(const long long* program, int programLen, long long* heap,
        const long long* currentRoots, const long long* nextRoots, int varCount,
        long long* localRoots, int localCount,
        long long* outBool, long long* outOffset, long long* outFingerprint, int* heapTop, int heapWords,
        bool requireValue = false)
#include "GPUCheckedTlaEvalBody.cuh"
#undef GPU_TLA_EVAL_CALLS

#define GPU_TLA_EVAL_CALLS 1
__device__ __noinline__ int gpuTlaEvalIrCallsDevice(const long long* program, int programLen, long long* heap,
        const long long* currentRoots, const long long* nextRoots, int varCount,
        long long* localRoots, int localCount, int copiedLocalCount,
        long long* outBool, long long* outOffset, long long* outFingerprint, int* heapTop, int heapWords,
        bool requireValue = false)
#include "GPUCheckedTlaEvalBody.cuh"
#undef GPU_TLA_EVAL_CALLS

// Launch-selected adapter; no call machinery enters the plain evaluator.
template<bool HasCalls = false>
__device__ __forceinline__ int gpuTlaEvalIrDevice(const long long* program, int programLen, long long* heap,
        const long long* currentRoots, const long long* nextRoots, int varCount,
        long long* localRoots, int localCount,
        long long* outBool, long long* outOffset, long long* outFingerprint, int* heapTop, int heapWords,
        int localPrefix = 64, bool requireValue = false) {
    if constexpr (HasCalls) return gpuTlaEvalIrCallsDevice(program, programLen, heap, currentRoots, nextRoots,
            varCount, localRoots, localCount, localPrefix < localCount ? localPrefix : localCount,
            outBool, outOffset, outFingerprint, heapTop, heapWords, requireValue);
    else return gpuTlaEvalIrDevice(program, programLen, heap, currentRoots, nextRoots, varCount, localRoots, localCount, outBool, outOffset, outFingerprint, heapTop, heapWords, requireValue);
}

template<bool HasCalls = false>
__global__ void gpuTlaEvalIrKernel(const long long* program, int programLen, long long* heap,
        const long long* currentRoots, const long long* nextRoots, int varCount,
        long long* out, int* heapTop, int heapWords) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    long long localRoots[64];
    for (int i = 0; i < 64; i++) localRoots[i] = -1LL;
    const int localCount = 64;
    long long boolResult = 0LL;
    long long offsetResult = -1LL;
    long long fingerprint = 0LL;
    const int status = gpuTlaEvalIrDevice<HasCalls>(program, programLen, heap, currentRoots, nextRoots, varCount,
            localRoots, localCount,
            &boolResult, &offsetResult, &fingerprint, heapTop, heapWords);
    out[0] = (long long) status;
    out[1] = boolResult;
    out[2] = offsetResult;
    out[3] = fingerprint;
}


static const int GPU_TLA_SUCC_ASSIGN = 1;
static const int GPU_TLA_SUCC_ENUM = 2;
static const int GPU_TLA_SUCC_FILTER = 3;
static const int GPU_TLA_SUCC_ENUM_LOCAL = 4;
static const int GPU_TLA_SUCC_ENUM_LOCAL_NESTED = 5;
static const int GPU_TLA_SUCC_RELATION_EXISTS = 6;
static const int GPU_TLA_SUCC_ENUM_NESTED = 7;

static const int GPU_TLA_SUCC_STATUS_OK = 0;
static const int GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED = 1;
static const int GPU_TLA_SUCC_STATUS_BAD_PROGRAM = 2;
static const int GPU_TLA_SUCC_STATUS_UNSUPPORTED_ENUM = 3;
static const int GPU_TLA_SUCC_STATUS_EVAL_FAILED = 4;
static const int GPU_TLA_SUCC_STATUS_SHARE_OVERFLOW = 6;
static const int GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW = 5;
static const int GPU_TLA_SUCC_STATUS_ARITHMETIC_ERROR = 7;
static const int GPU_TLA_SUCC_STATUS_RELATION_CAPACITY_EXCEEDED = 8;
static const int GPU_TLA_SUCC_STATUS_VALUE_CAPACITY_EXCEEDED = 9;
static const int GPU_TLA_SUCC_STATUS_INVARIANT_VIOLATED = 10;
static const int GPU_TLA_SUCC_STATUS_ACTION_PROPERTY_VIOLATED = 11;
static const int GPU_TLA_SUCC_STATUS_EDGE_CAPACITY_EXCEEDED = 12;
static const int GPU_TLA_SUCC_STATUS_DEADLOCK = 13;

__host__ __device__ int gpuTlaSuccStatusForEval(const int evalStatus) {
    if (evalStatus == GPU_TLA_IR_STATUS_HEAP_OVERFLOW) return GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW;
    if (evalStatus == GPU_TLA_IR_STATUS_ARITHMETIC_ERROR) return GPU_TLA_SUCC_STATUS_ARITHMETIC_ERROR;
    if (evalStatus == GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED) return GPU_TLA_SUCC_STATUS_VALUE_CAPACITY_EXCEEDED;
    return GPU_TLA_SUCC_STATUS_EVAL_FAILED;
}

__device__ int gpuTlaPublishEvalStatus(int* statusOut, const int evalStatus) {
    const int successorStatus = gpuTlaSuccStatusForEval(evalStatus);
    // Heap exhaustion is terminal for this resident arena.  It has priority
    // over an earlier ordinary evaluation failure from another GPU thread.
    return successorStatus == GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW
            ? atomicExch(statusOut, successorStatus)
            : atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, successorStatus);
}

__device__ unsigned long long gpuTlaStateFingerprint(const long long* heap, const long long* roots, int varCount) {
    unsigned long long fp = 0x6a09e667f3bcc909ULL ^ (unsigned long long) varCount;
    for (int i = 0; i < varCount; i++) {
        GpuTlaValueRef ref;
        ref.heap = heap;
        ref.offset = (int) roots[i];
        fp ^= gpuTlaMix64(gpuTlaFingerprintDispatch(ref) + 0x9e3779b97f4a7c15ULL
                + ((unsigned long long) i << 32));
        fp = (fp << 23) | (fp >> 41);
    }
    return gpuTlaMix64(fp);
}

__device__ unsigned long long gpuTlaStateFingerprint32(const long long* heap, const int* roots, int varCount) {
    unsigned long long fp = 0x6a09e667f3bcc909ULL ^ (unsigned long long) varCount;
    for (int i = 0; i < varCount; i++) {
        GpuTlaValueRef ref;
        ref.heap = heap;
        ref.offset = roots[i];
        fp ^= gpuTlaMix64(gpuTlaFingerprintDispatch(ref) + 0x9e3779b97f4a7c15ULL
                + ((unsigned long long) i << 32));
        fp = (fp << 23) | (fp >> 41);
    }
    return gpuTlaMix64(fp);
}

template<bool HasCalls = false>
__device__ int gpuTlaEvalExprRef(const long long* exprProgram, const long long* exprStarts, const long long* exprLens,
        int exprIndex, long long* heap, const long long* currentRoots, const long long* nextRoots,
        int varCount, long long* localRoots, int localCount, long long* outOffset, long long* outBool, int* heapTop, int heapWords,
        bool requireValue = false) {
    const int start = (int) exprStarts[exprIndex];
    const unsigned long long descriptor = exprLens[exprIndex];
    const int len = (int) descriptor;
    if constexpr (HasCalls) {
        if ((descriptor & GPU_TLA_EXPR_PLAIN) == 0) {
            const unsigned int encodedPrefix = (descriptor >> GPU_TLA_EXPR_LOCAL_PREFIX_SHIFT)
                    & GPU_TLA_EXPR_LOCAL_PREFIX_MASK;
            const int localPrefix = encodedPrefix >= 1 && encodedPrefix <= 65 ? encodedPrefix - 1 : 64;
            return gpuTlaEvalIrDevice<true>(exprProgram + start, len, heap, currentRoots, nextRoots,
                    varCount, localRoots, localCount, outBool, outOffset, NULL, heapTop, heapWords, localPrefix, requireValue);
        }
    }
    return gpuTlaEvalIrDevice<false>(exprProgram + start, len, heap, currentRoots, nextRoots, varCount,
            localRoots, localCount,
            outBool, outOffset, NULL, heapTop, heapWords, 64, requireValue);
}

struct GpuTlaNestedCursor {
    int choices[32];
    int limits[32];
    int levels;
    int started;
    int done;
};

static const long long GPU_TLA_RELATION_PACKAGE_MAGIC = 0x47505552454c3031LL;
static const int GPU_TLA_RELATION_PACKAGE_VERSION = 1;
static const int GPU_TLA_RELATION_HEADER_WORDS = 8;
static const int GPU_TLA_RELATION_MAX_STAGES = 8;

__device__ bool gpuTlaRelationPackageValid(const long long* table, int words) {
    if (table == NULL || words < GPU_TLA_RELATION_HEADER_WORDS
            || table[0] != GPU_TLA_RELATION_PACKAGE_MAGIC
            || table[1] != GPU_TLA_RELATION_PACKAGE_VERSION) return false;
    const int relationCount = (int) table[4];
    const int pathCount = (int) table[5];
    const int stageCount = (int) table[6];
    const int branchCount = (int) table[7];
    if (relationCount <= 0 || pathCount < 0 || stageCount < 0 || branchCount < 0) return false;
    const long long expected = (long long) GPU_TLA_RELATION_HEADER_WORDS
            + 2LL * relationCount + 2LL * pathCount + stageCount + 2LL * branchCount;
    return expected == words;
}

__device__ int gpuTlaRelationOffset() { return GPU_TLA_RELATION_HEADER_WORDS; }

__device__ int gpuTlaPathOffset(const long long* table) {
    return gpuTlaRelationOffset() + 2 * (int) table[4];
}

__device__ int gpuTlaStageOffset(const long long* table) {
    return gpuTlaPathOffset(table) + 2 * (int) table[5];
}

__device__ int gpuTlaBranchOffset(const long long* table) {
    return gpuTlaStageOffset(table) + (int) table[6];
}

__device__ bool gpuTlaGetRelationRange(const long long* table, int relation,
        int* firstPath, int* pathCount) {
    if (relation < 0 || relation >= (int) table[4]) return false;
    const int base = gpuTlaRelationOffset() + 2 * relation;
    *firstPath = (int) table[base];
    *pathCount = (int) table[base + 1];
    return *firstPath >= 0 && *pathCount >= 0 && *firstPath + *pathCount <= (int) table[5];
}

__device__ bool gpuTlaGetPathRange(const long long* table, int path,
        int* firstStage, int* stageCount) {
    if (path < 0 || path >= (int) table[5]) return false;
    const int base = gpuTlaPathOffset(table) + 2 * path;
    *firstStage = (int) table[base];
    *stageCount = (int) table[base + 1];
    return *firstStage >= 0 && *stageCount > 0
            && *stageCount <= GPU_TLA_RELATION_MAX_STAGES
            && *firstStage + *stageCount <= (int) table[6];
}

__device__ bool gpuTlaGetBranchRange(const long long* table, int branch,
        int opWords, int* opStart, int* opCount) {
    if (branch < 0 || branch >= (int) table[7]) return false;
    const int base = gpuTlaBranchOffset(table) + 2 * branch;
    *opStart = (int) table[base];
    *opCount = (int) table[base + 1];
    return *opStart >= 0 && *opCount >= 0 && (*opStart + *opCount) * 3 <= opWords;
}

template<bool HasCalls = false>
__device__ int gpuTlaRelationExistsNoNested(const long long* relationTable, int relationWords,
        int relationId, const long long* opTable, int opWords,
        const long long* exprProgram, const long long* exprStarts, const long long* exprLens,
        long long* heap, const long long* currentRoots, int varCount, int* heapTop, int heapWords,
        bool* exists);

__device__ void gpuTlaNestedCursorInit(GpuTlaNestedCursor* cursor) {
    cursor->levels = 0;
    cursor->started = 0;
    cursor->done = 0;
    for (int i = 0; i < 32; i++) {
        cursor->choices[i] = 0;
        cursor->limits[i] = 0;
    }
}

__device__ bool gpuTlaNestedCursorAdvance(GpuTlaNestedCursor* cursor, int outerStride = 1) {
    for (int level = cursor->levels - 1; level >= 0; level--) {
        // A task covers one outer option. Its worker takes every outerStride-th
        // option, and traverses dependent inner domains only after binding it.
        const int stride = level == 0 ? outerStride : 1;
        const long long next = (long long)cursor->choices[level] + stride;
        if (next < cursor->limits[level]) {
            cursor->choices[level] = next;
            cursor->levels = level + 1;
            return true;
        }
        cursor->choices[level] = 0;
    }
    cursor->done = 1;
    return false;
}

__device__ bool gpuTlaBranchHasNestedEnum(const long long* opTable, int opStart, int opCount) {
    for (int i = 0; i < opCount; i++) {
        const int op = (int) opTable[3 * (opStart + i)];
        if (op == GPU_TLA_SUCC_ENUM_LOCAL_NESTED || op == GPU_TLA_SUCC_ENUM_NESTED) return true;
    }
    return false;
}

template<bool HasCalls = false>
__device__ int gpuTlaNextBranchCandidate(const long long* relationTable, int relationWords,
        const long long* opTable, int opWords, int opStart, int opCount,
        const long long* exprProgram, const long long* exprStarts, const long long* exprLens,
        long long* heap, const long long* currentRoots, int varCount, int* heapTop, int heapWords,
        GpuTlaNestedCursor* cursor, long long* tempRoots, long long* localRoots,
        bool allowRelationExists, bool* produced, int part = 0, int parts = 1) {
    *produced = false;
    while (!cursor->done) {
        if (cursor->started) {
            if (!gpuTlaNestedCursorAdvance(cursor, parts)) return GPU_TLA_SUCC_STATUS_OK;
        } else {
            cursor->started = 1;
        }

        for (int i = 0; i < varCount; i++) tempRoots[i] = currentRoots[i];
        for (int i = 0; i < 64; i++) localRoots[i] = -1LL;

        int enumLevel = 0;
        bool keep = true;
        for (int i = 0; i < opCount && keep; i++) {
            const int rec = 3 * (opStart + i);
            const int op = (int) opTable[rec];
            const int var = (int) opTable[rec + 1];
            const int expr = (int) opTable[rec + 2];

            if (op == GPU_TLA_SUCC_RELATION_EXISTS) {
                if (!allowRelationExists || relationTable == NULL || expr < 0 || expr > 1) {
                    return GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
                }
                bool exists = false;
                const int relationStatus = gpuTlaRelationExistsNoNested<HasCalls>(relationTable, relationWords,
                        var, opTable, opWords, exprProgram, exprStarts, exprLens, heap,
                        currentRoots, varCount, heapTop, heapWords, &exists);
                if (relationStatus != GPU_TLA_SUCC_STATUS_OK) return relationStatus;
                keep = exists == (expr != 0);
                continue;
            }
            if (expr < 0) return GPU_TLA_SUCC_STATUS_BAD_PROGRAM;

            if (op == GPU_TLA_SUCC_ENUM || op == GPU_TLA_SUCC_ENUM_LOCAL
                    || op == GPU_TLA_SUCC_ENUM_LOCAL_NESTED || op == GPU_TLA_SUCC_ENUM_NESTED) {
                const bool local = op == GPU_TLA_SUCC_ENUM_LOCAL
                        || op == GPU_TLA_SUCC_ENUM_LOCAL_NESTED;
                if (enumLevel >= 32 || var < 0 || (local ? var >= 64 : var >= varCount)) {
                    return GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
                }
                long long setOffset = -1LL;
                long long boolOut = 0LL;
                const int evalStatus = gpuTlaEvalExprRef<HasCalls>(exprProgram, exprStarts, exprLens, expr, heap,
                        currentRoots, tempRoots, varCount, localRoots, 64,
                        &setOffset, &boolOut, heapTop, heapWords);
                if (evalStatus != GPU_TLA_IR_STATUS_OK || setOffset < 0) {
                    return gpuTlaSuccStatusForEval(evalStatus);
                }
                GpuTlaValueRef setRef;
                setRef.heap = heap;
                setRef.offset = (int) setOffset;
                int size = 0;
                if (!gpuTlaEnumSize(setRef, &size)) return GPU_TLA_SUCC_STATUS_UNSUPPORTED_ENUM;
                if (size <= 0) {
                    cursor->levels = enumLevel;
                    keep = false;
                    break;
                }
                if (enumLevel == 0 && part >= size) {
                    cursor->done = 1;
                    return GPU_TLA_SUCC_STATUS_OK;
                }
                if (enumLevel >= cursor->levels) {
                    cursor->choices[enumLevel] = enumLevel == 0 ? part : 0;
                    cursor->levels = enumLevel + 1;
                }
                cursor->limits[enumLevel] = size;
                if (cursor->choices[enumLevel] >= size) {
                    cursor->choices[enumLevel] = size - 1;
                    cursor->levels = enumLevel + 1;
                    keep = false;
                    break;
                }
                int choiceOffset = -1;
                if (!gpuTlaEnumChoiceOffset(heap, heapTop, heapWords, setRef,
                        cursor->choices[enumLevel], &choiceOffset)) {
                    return GPU_TLA_SUCC_STATUS_EVAL_FAILED;
                }
                if (local) localRoots[var] = choiceOffset;
                else tempRoots[var] = choiceOffset;
                enumLevel++;
                continue;
            }

            long long valueOffset = -1LL;
            long long boolOut = 0LL;
            const int evalStatus = gpuTlaEvalExprRef<HasCalls>(exprProgram, exprStarts, exprLens, expr, heap,
                    currentRoots, tempRoots, varCount, localRoots, 64,
                    &valueOffset, &boolOut, heapTop, heapWords,
                        op == GPU_TLA_SUCC_ASSIGN);
            if (evalStatus != GPU_TLA_IR_STATUS_OK) return gpuTlaSuccStatusForEval(evalStatus);
            if (op == GPU_TLA_SUCC_ASSIGN) {
                if (var < 0 || var >= varCount || valueOffset < 0) return GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
                tempRoots[var] = valueOffset;
            } else if (op == GPU_TLA_SUCC_FILTER) {
                keep = boolOut != 0LL;
            } else {
                return GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
            }
        }
        cursor->levels = enumLevel;
        if (keep) {
            *produced = true;
            return GPU_TLA_SUCC_STATUS_OK;
        }
    }
    return GPU_TLA_SUCC_STATUS_OK;
}

template<bool HasCalls = false>
__device__ int gpuTlaNextNestedCandidate(const long long* opTable, int opStart, int opCount,
        const long long* exprProgram, const long long* exprStarts, const long long* exprLens,
        long long* heap, const long long* currentRoots, int varCount, int* heapTop, int heapWords,
        GpuTlaNestedCursor* cursor, long long* tempRoots, long long* localRoots, bool* produced, int part = 0, int parts = 1) {
    return gpuTlaNextBranchCandidate<HasCalls>(NULL, 0, opTable, 0, opStart, opCount,
            exprProgram, exprStarts, exprLens, heap, currentRoots, varCount, heapTop, heapWords,
            cursor, tempRoots, localRoots, false, produced, part, parts);
}

struct GpuTlaRelationCursor {
    int relationId;
    int firstPath;
    int pathCount;
    int pathIndex;
    int activePath;
    int firstStage;
    int stageCount;
    int depth;
    int intermediateCount;
    int done;
    GpuTlaNestedCursor branchCursors[GPU_TLA_RELATION_MAX_STAGES];
    long long roots[GPU_TLA_RELATION_MAX_STAGES + 1][128];
    long long localRoots[64];
};

__device__ int gpuTlaRelationCursorInit(GpuTlaRelationCursor* cursor,
        const long long* relationTable, int relationWords, int relationId,
        const long long* currentRoots, int varCount) {
    if (!gpuTlaRelationPackageValid(relationTable, relationWords)
            || varCount <= 0 || varCount > 128) return GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
    int firstPath = 0;
    int pathCount = 0;
    if (!gpuTlaGetRelationRange(relationTable, relationId, &firstPath, &pathCount)) {
        return GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
    }
    cursor->relationId = relationId;
    cursor->firstPath = firstPath;
    cursor->pathCount = pathCount;
    cursor->pathIndex = 0;
    cursor->activePath = 0;
    cursor->firstStage = 0;
    cursor->stageCount = 0;
    cursor->depth = 0;
    cursor->intermediateCount = 0;
    cursor->done = pathCount == 0 ? 1 : 0;
    for (int i = 0; i < varCount; i++) cursor->roots[0][i] = currentRoots[i];
    return GPU_TLA_SUCC_STATUS_OK;
}

template<bool HasCalls = false>
__device__ int gpuTlaNextRelationCandidate(const long long* relationTable, int relationWords,
        const long long* opTable, int opWords,
        const long long* exprProgram, const long long* exprStarts, const long long* exprLens,
        long long* heap, int varCount, int* heapTop, int heapWords,
        GpuTlaRelationCursor* cursor, bool allowRelationExists,
        long long* outRoots, bool* produced) {
    *produced = false;
    if (cursor->done) return GPU_TLA_SUCC_STATUS_OK;
    const int capacity = (int) relationTable[3];
    while (!cursor->done) {
        if (!cursor->activePath) {
            if (cursor->pathIndex >= cursor->pathCount) {
                cursor->done = 1;
                return GPU_TLA_SUCC_STATUS_OK;
            }
            const int path = cursor->firstPath + cursor->pathIndex;
            if (!gpuTlaGetPathRange(relationTable, path, &cursor->firstStage, &cursor->stageCount)) {
                return GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
            }
            cursor->depth = 0;
            gpuTlaNestedCursorInit(&cursor->branchCursors[0]);
            cursor->activePath = 1;
        }

        const int stageRecord = gpuTlaStageOffset(relationTable) + cursor->firstStage + cursor->depth;
        const int branch = (int) relationTable[stageRecord];
        int opStart = 0;
        int opCount = 0;
        if (!gpuTlaGetBranchRange(relationTable, branch, opWords, &opStart, &opCount)) {
            return GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
        }
        bool branchProduced = false;
        const int status = gpuTlaNextBranchCandidate<HasCalls>(relationTable, relationWords,
                opTable, opWords, opStart, opCount, exprProgram, exprStarts, exprLens,
                heap, cursor->roots[cursor->depth], varCount, heapTop, heapWords,
                &cursor->branchCursors[cursor->depth], cursor->roots[cursor->depth + 1],
                cursor->localRoots, allowRelationExists, &branchProduced);
        if (status != GPU_TLA_SUCC_STATUS_OK) return status;
        if (branchProduced) {
            if (cursor->depth + 1 == cursor->stageCount) {
                for (int i = 0; i < varCount; i++) {
                    outRoots[i] = cursor->roots[cursor->depth + 1][i];
                }
                *produced = true;
                return GPU_TLA_SUCC_STATUS_OK;
            }
            cursor->intermediateCount++;
            if (cursor->intermediateCount > capacity) {
                return GPU_TLA_SUCC_STATUS_RELATION_CAPACITY_EXCEEDED;
            }
            cursor->depth++;
            gpuTlaNestedCursorInit(&cursor->branchCursors[cursor->depth]);
            continue;
        }

        if (cursor->depth > 0) {
            cursor->depth--;
            continue;
        }
        cursor->activePath = 0;
        cursor->pathIndex++;
    }
    return GPU_TLA_SUCC_STATUS_OK;
}

template<bool HasCalls>
__device__ int gpuTlaRelationExistsNoNested(const long long* relationTable, int relationWords,
        int relationId, const long long* opTable, int opWords,
        const long long* exprProgram, const long long* exprStarts, const long long* exprLens,
        long long* heap, const long long* currentRoots, int varCount, int* heapTop, int heapWords,
        bool* exists) {
    *exists = false;
    GpuTlaRelationCursor cursor;
    int status = gpuTlaRelationCursorInit(&cursor, relationTable, relationWords,
            relationId, currentRoots, varCount);
    if (status != GPU_TLA_SUCC_STATUS_OK) return status;
    long long candidate[128];
    bool produced = false;
    status = gpuTlaNextRelationCandidate<HasCalls>(relationTable, relationWords, opTable, opWords,
            exprProgram, exprStarts, exprLens, heap, varCount, heapTop, heapWords,
            &cursor, false, candidate, &produced);
    if (status == GPU_TLA_SUCC_STATUS_OK) *exists = produced;
    return status;
}

template<bool HasCalls = false>
__global__ void gpuTlaExpandSuccessorsKernel(const long long* branchTable, int branchWords,
        const long long* opTable, int opWords, const long long* exprProgram,
        const long long* exprStarts, const long long* exprLens, long long* heap,
        const long long* currentRoots, int varCount, int maxSuccessors, int* heapTop, int heapWords, long long* out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const bool relationProgram = gpuTlaRelationPackageValid(branchTable, branchWords);
    if (varCount <= 0 || varCount > 128 || (!relationProgram && branchWords % 2 != 0)
            || opWords % 3 != 0) {
        out[0] = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
        out[1] = varCount;
        out[2] = 0;
        out[3] = 0;
        return;
    }

    long long tempRoots[128];
    long long localRoots[64];
    long long enumSets[32];
    int enumVars[32];
    int enumLocals[32];
    int enumSizes[32];
    int emitted = 0;
    int overflow = 0;
    int status = GPU_TLA_SUCC_STATUS_OK;

    if (relationProgram) {
        GpuTlaRelationCursor cursor;
        status = gpuTlaRelationCursorInit(&cursor, branchTable, branchWords,
                (int) branchTable[2], currentRoots, varCount);
        while (status == GPU_TLA_SUCC_STATUS_OK) {
            bool produced = false;
            status = gpuTlaNextRelationCandidate<HasCalls>(branchTable, branchWords, opTable, opWords,
                    exprProgram, exprStarts, exprLens, heap, varCount, heapTop, heapWords,
                    &cursor, true, tempRoots, &produced);
            if (status != GPU_TLA_SUCC_STATUS_OK || !produced) break;
            if (emitted >= maxSuccessors) {
                overflow = 1;
                status = GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED;
                break;
            }
            const int fpBase = 4;
            const int rootsBase = 4 + maxSuccessors;
            out[fpBase + emitted] = (long long) gpuTlaStateFingerprint(heap, tempRoots, varCount);
            for (int v = 0; v < varCount; v++) {
                out[rootsBase + emitted * varCount + v] = tempRoots[v];
            }
            emitted++;
        }
        out[0] = status;
        out[1] = varCount;
        out[2] = emitted;
        out[3] = overflow;
        return;
    }

    const int branchCount = branchWords / 2;
    for (int b = 0; b < branchCount && status == GPU_TLA_SUCC_STATUS_OK; b++) {
        const int opStart = (int) branchTable[2 * b];
        const int opCount = (int) branchTable[2 * b + 1];
        if (opStart < 0 || opCount < 0 || (opStart + opCount) * 3 > opWords) {
            status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
            break;
        }

        if (gpuTlaBranchHasNestedEnum(opTable, opStart, opCount)) {
            GpuTlaNestedCursor cursor;
            gpuTlaNestedCursorInit(&cursor);
            while (status == GPU_TLA_SUCC_STATUS_OK) {
                bool produced = false;
                status = gpuTlaNextNestedCandidate<HasCalls>(opTable, opStart, opCount,
                        exprProgram, exprStarts, exprLens, heap, currentRoots, varCount,
                        heapTop, heapWords, &cursor, tempRoots, localRoots, &produced);
                if (status != GPU_TLA_SUCC_STATUS_OK || !produced) break;
                if (emitted >= maxSuccessors) {
                    overflow = 1;
                    status = GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED;
                    break;
                }
                const int fpBase = 4;
                const int rootsBase = 4 + maxSuccessors;
                out[fpBase + emitted] = (long long) gpuTlaStateFingerprint(heap, tempRoots, varCount);
                for (int v = 0; v < varCount; v++) {
                    out[rootsBase + emitted * varCount + v] = tempRoots[v];
                }
                emitted++;
            }
            if (status != GPU_TLA_SUCC_STATUS_OK) break;
            continue;
        }

        for (int i = 0; i < varCount; i++) tempRoots[i] = currentRoots[i];
        for (int i = 0; i < 64; i++) localRoots[i] = -1LL;
        int enumCount = 0;
        bool emptyBranch = false;

        for (int i = 0; i < opCount; i++) {
            const int rec = 3 * (opStart + i);
            const int op = (int) opTable[rec];
            const int var = (int) opTable[rec + 1];
            const int expr = (int) opTable[rec + 2];
            if (op != GPU_TLA_SUCC_ENUM && op != GPU_TLA_SUCC_ENUM_LOCAL) continue;
            if (enumCount >= 32 || var < 0 || (op == GPU_TLA_SUCC_ENUM ? var >= varCount : var >= 64)) {
                status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
                break;
            }
            long long setOffset = -1LL;
            long long boolOut = 0LL;
            const int evalStatus = gpuTlaEvalExprRef<HasCalls>(exprProgram, exprStarts, exprLens, expr, heap,
                    currentRoots, tempRoots, varCount, localRoots, 64, &setOffset, &boolOut, heapTop, heapWords);
            if (evalStatus != GPU_TLA_IR_STATUS_OK || setOffset < 0) {
                printf("generic expand eval failed: phase=enum branch=%d opIndex=%d succOp=%d var=%d expr=%d irStatus=%d offset=%lld bool=%lld\n",
                        b, i, op, var, expr, evalStatus, setOffset, boolOut);
                status = gpuTlaSuccStatusForEval(evalStatus);
                break;
            }
            GpuTlaValueRef setRef;
            setRef.heap = heap;
            setRef.offset = (int) setOffset;
            int size = 0;
            if (!gpuTlaEnumSize(setRef, &size)) {
                status = GPU_TLA_SUCC_STATUS_UNSUPPORTED_ENUM;
                break;
            }
            if (size == 0) {
                emptyBranch = true;
                break;
            }
            enumSets[enumCount] = setOffset;
            enumVars[enumCount] = var;
            enumLocals[enumCount] = op == GPU_TLA_SUCC_ENUM_LOCAL ? 1 : 0;
            enumSizes[enumCount] = size;
            enumCount++;
        }
        if (status != GPU_TLA_SUCC_STATUS_OK || emptyBranch) continue;

        long long combinations = 1LL;
        for (int i = 0; i < enumCount; i++) {
            combinations *= enumSizes[i];
            if (combinations < 0) {
                status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
                break;
            }
        }
        if (status != GPU_TLA_SUCC_STATUS_OK) break;

        for (long long combo = 0; combo < combinations; combo++) {
            for (int i = 0; i < varCount; i++) tempRoots[i] = currentRoots[i];
        for (int i = 0; i < 64; i++) localRoots[i] = -1LL;
            long long q = combo;
            for (int e = 0; e < enumCount; e++) {
                const int choice = (int) (q % enumSizes[e]);
                q /= enumSizes[e];
                GpuTlaValueRef setRef;
                setRef.heap = heap;
                setRef.offset = (int) enumSets[e];
                int choiceOffset = -1;
                if (!gpuTlaEnumChoiceOffset(heap, heapTop, heapWords, setRef, choice, &choiceOffset)) {
                    status = GPU_TLA_SUCC_STATUS_EVAL_FAILED;
                    break;
                }
                if (enumLocals[e]) localRoots[enumVars[e]] = choiceOffset;
                else tempRoots[enumVars[e]] = choiceOffset;
            }
            if (status != GPU_TLA_SUCC_STATUS_OK) break;

            bool keep = true;
            for (int i = 0; i < opCount && keep; i++) {
                const int rec = 3 * (opStart + i);
                const int op = (int) opTable[rec];
                const int var = (int) opTable[rec + 1];
                const int expr = (int) opTable[rec + 2];
                if (op == GPU_TLA_SUCC_ENUM || op == GPU_TLA_SUCC_ENUM_LOCAL) continue;
                long long valueOffset = -1LL;
                long long boolOut = 0LL;
                const int evalStatus = gpuTlaEvalExprRef<HasCalls>(exprProgram, exprStarts, exprLens, expr, heap,
                        currentRoots, tempRoots, varCount, localRoots, 64, &valueOffset, &boolOut, heapTop, heapWords,
                        op == GPU_TLA_SUCC_ASSIGN);
                if (evalStatus != GPU_TLA_IR_STATUS_OK) {
                    printf("generic expand eval failed: phase=apply branch=%d opIndex=%d succOp=%d var=%d expr=%d irStatus=%d offset=%lld bool=%lld\n",
                            b, i, op, var, expr, evalStatus, valueOffset, boolOut);
                    status = gpuTlaSuccStatusForEval(evalStatus);
                    keep = false;
                    break;
                }
                if (op == GPU_TLA_SUCC_ASSIGN) {
                    if (var < 0 || var >= varCount || valueOffset < 0) {
                        status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
                        keep = false;
                        break;
                    }
                    tempRoots[var] = valueOffset;
                } else if (op == GPU_TLA_SUCC_FILTER) {
                    keep = boolOut != 0LL;
                } else {
                    status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
                    keep = false;
                    break;
                }
            }
            if (!keep || status != GPU_TLA_SUCC_STATUS_OK) continue;
            if (emitted >= maxSuccessors) {
                overflow = 1;
                status = GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED;
                break;
            }
            const int fpBase = 4;
            const int rootsBase = 4 + maxSuccessors;
            out[fpBase + emitted] = (long long) gpuTlaStateFingerprint(heap, tempRoots, varCount);
            for (int v = 0; v < varCount; v++) {
                out[rootsBase + emitted * varCount + v] = tempRoots[v];
            }
            emitted++;
        }
    }

    out[0] = status;
    out[1] = varCount;
    out[2] = emitted;
    out[3] = overflow;
}


static long long* gGenericHeap = NULL;
static long long* gGenericCompactHeap = NULL;
static int* gGenericStateRoots = NULL;
static int* gGenericNextStateRoots = NULL;
static int* gGenericCompactSizes = NULL;
static int* gGenericCompactOffsets = NULL;
static int* gGenericCurrent = NULL;
static int* gGenericNext = NULL;
static unsigned long long* gGenericVisited = NULL;
static int* gGenericCurrentSize = NULL;
static int* gGenericNextSize = NULL;
static int* gGenericStateCount = NULL;
static int* gGenericOverflow = NULL;
static int* gGenericStatus = NULL;
static int* gGenericHeapTop = NULL;
static int* gGenericCompactHeapTop = NULL;
static unsigned long long* gGenericGenerated = NULL;
static int gGenericMaxStates = 0;
static int gGenericVarCount = 0;
static int gGenericHeapWords = 0;
static int gGenericBaseHeapWords = 0;
static int gGenericHashCapacity = 0;
static int gGenericHostCurrentSize = 0;
static int gGenericDepth = 0;
static int gGenericPeakHeapWords = 0;
struct GpuNextTask {
    int branch, firstOption, optionStride;
};
static GpuNextTask* gGenericNextTasks = nullptr;
static int gGenericNextTaskCount = 0;
static long long* gGenericResidentBranch = NULL;
static long long* gGenericResidentOp = NULL;
static long long* gGenericResidentExprProgram = NULL;
static long long* gGenericResidentExprStarts = NULL;
static long long* gGenericResidentExprLens = NULL;
static int gGenericResidentBranchWords = 0;
static int gGenericResidentOpWords = 0;
static int gGenericResidentExprProgramWords = 0;
static int gGenericResidentExprCount = 0;
static int gGenericResidentConstantWords = 0;
static bool gGenericResidentProgramReady = false;
static bool gGenericGcEnabled = false;
static int gGenericGcThresholdPercent = 70;
static int gGenericGcMaxSkippedLayers = 4;
static int gGenericLayersSinceGc = 0;
static int gGenericLastLayerAllocatedWords = 0;
static int gGenericBatchStates = 32768;
static unsigned long long gGenericGcCount = 0ULL;
static unsigned long long gGenericGcSkippedCount = 0ULL;
static bool gGenericSegmented = false;
static int gGenericHostFrontierSize = 0;
static bool gGenericGpuSegmented = false;
static int* gGpuAcceptedRoots = NULL;
static int* gGpuAcceptedIndices = NULL;
static int* gGpuAcceptedCount = NULL;
static const int GPU_CHECKED_EDGE_RECORD_WORDS = 6;

struct GpuCheckedEdgeControl {
    long long* records;
    const long long* cachedSourceFingerprints;
    const int* cachedSourceIds;
    int* roots;
    int* count;
    int* sourceSuccessorCounts;
    int* propertyViolationOrdinal;
    int* failureSource;
    unsigned long long* sourceActionEnabled;
    const int* stateLabelKinds;
    const int* stateLabelOperands;
    int capacity;
    int sourceCapacity;
    int varCount;
    int actionPropertyExprFirst;
    int actionPropertyExprCount;
    int livenessActionExprFirst;
    int livenessActionExprCount;
    int stateLabelCount;
    unsigned long long livenessWeakFairMask;
    int captureEdges;
    int compactEdges;
    int captureStuttering;
    int checkDeadlock;
};

static GpuCheckedEdgeControl* gGpuEdgeControl = NULL;
static GpuCheckedEdgeControl* gGpuEdgeControlAlt = NULL;
static long long* gGpuEdgeRecords = NULL;
static long long* gGpuEdgeRecordsAlt = NULL;
static int* gGpuEdgeRoots = NULL;
static int* gGpuEdgeCount = NULL;
static int* gGpuSourceSuccessorCounts = NULL;
static int* gGpuPropertyViolationOrdinal = NULL;
static int* gGpuFailureSource = NULL;
static unsigned long long* gGpuSourceActionEnabled = NULL;
static int* gGpuStateLabelKinds = NULL;
static int* gGpuStateLabelOperands = NULL;
static int gGpuStateLabelCount = 0;
static int gGpuEdgeCapacity = 0;
static int gGpuSourceCapacity = 0;
static bool gGpuCaptureEdges = false;
static bool gGpuCompactEdges = false;
static bool gGpuCaptureStuttering = false;
static bool gGpuCheckDeadlock = false;
static int gGpuActionPropertyExprFirst = -1;
static int gGpuActionPropertyExprCount = 0;
static int gGpuLivenessActionExprFirst = -1;
static int gGpuLivenessActionExprCount = 0;
static unsigned long long gGpuLivenessWeakFairMask = 0ULL;
static long long* gGpuOutputHeap[2] = { NULL, NULL };
static int* gGpuOutputRoots[2] = { NULL, NULL };
static long long* gGpuPinnedHeap[2] = { NULL, NULL };
static int* gGpuShareKeys = NULL;
static int* gGpuShareValues = NULL;
static int* gGpuShareSizes = NULL;
static int* gGpuShareOffsets = NULL;
static unsigned long long* gGpuShareHits = NULL;
static unsigned long long* gGpuShareMisses = NULL;
static unsigned long long* gGpuOutputShareHits[2] = { NULL, NULL };
static unsigned long long* gGpuOutputShareMisses[2] = { NULL, NULL };
static int* gGpuOutputControl[2] = { NULL, NULL };
static int* gGpuPinnedControl[2] = { NULL, NULL };
static cudaStream_t gGpuComputeStream = NULL;
static cudaStream_t gGpuCopyStream = NULL;
static cudaStream_t gGpuUploadStream = NULL;
static cudaEvent_t gGpuComputeDone[2] = { NULL, NULL };
static cudaEvent_t gGpuCopyDone[2] = { NULL, NULL };
static cudaEvent_t gGpuInputReady[2] = { NULL, NULL };
static cudaEvent_t gGpuInputConsumed[2] = { NULL, NULL };
static cudaEvent_t gGpuEdgeCopyDone[2] = { NULL, NULL };
static long long* gGpuInputHeap[2] = { NULL, NULL };
static int* gGpuInputRoots[2] = { NULL, NULL };
static long long* gGpuPinnedInputHeap[2] = { NULL, NULL };
static int* gGpuPinnedInputRoots[2] = { NULL, NULL };
static long long* gGpuPinnedEdgeRecords[2] = { NULL, NULL };
static unsigned char* gGpuCsrDevice[2] = { NULL, NULL };
static unsigned char* gGpuPinnedCsr[2] = { NULL, NULL };
static size_t gGpuCsrCapacityBytes = 0U;
static bool gGpuCsrInUse[2] = { false, false };
static std::mutex gGpuCsrMutex;
static std::condition_variable gGpuCsrAvailable;
static int gGpuInputHeapCapacity = 0;
static int gGpuInputRootsCapacity = 0;
static int gGpuOutputHeapWords = 0;
static int gGpuOutputMaxStates = 0;
static int gGpuShareCapacity = 0;
static int gGpuJavaBatchBytes = 64 * 1024 * 1024;
static unsigned long long gGpuSegmentedDistinctCount = 0ULL;
static unsigned long long gTransferH2DBytes = 0ULL;
static unsigned long long gTransferD2HPayloadBytes = 0ULL;
static unsigned long long gTransferD2HControlBytes = 0ULL;
static unsigned long long gTransferH2DCalls = 0ULL;
static unsigned long long gTransferD2HCalls = 0ULL;
static unsigned long long gTransferH2DWaitNanos = 0ULL;
static unsigned long long gTransferD2HWaitNanos = 0ULL;
static unsigned long long gTransferSegmentHeaders = 0ULL;
static unsigned long long gTransferAcceptedStates = 0ULL;
static unsigned long long gTransferDynamicHeapWords = 0ULL;
static unsigned long long gTransferRawEdges = 0ULL;
static unsigned long long gTransferCsrEdges = 0ULL;

static size_t gpuCsrPacketBytes(int sourceCount, int edgeCount);

static unsigned long long genericElapsedNanos(
        const std::chrono::steady_clock::time_point& begin) {
    return (unsigned long long) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - begin).count();
}

static void resetGenericTransferStats() {
    gTransferH2DBytes = 0ULL;
    gTransferD2HPayloadBytes = 0ULL;
    gTransferD2HControlBytes = 0ULL;
    gTransferH2DCalls = 0ULL;
    gTransferD2HCalls = 0ULL;
    gTransferH2DWaitNanos = 0ULL;
    gTransferD2HWaitNanos = 0ULL;
    gTransferSegmentHeaders = 0ULL;
    gTransferAcceptedStates = 0ULL;
    gTransferDynamicHeapWords = 0ULL;
    gTransferRawEdges = 0ULL;
    gTransferCsrEdges = 0ULL;
}
static int gGenericSegmentSourceTop = 0;


struct GenericResidentGraphControl {
    long long* heap;
    int* stateRoots;
    int* current;
    int* next;
    int* nextSize;
    int* stateCount;
    unsigned long long* visited;
    int* overflow;
    int* status;
    int* heapTop;
    unsigned long long* generated;
    int heapWords;
    int currentSize;
    int hashCapacity;
    int maxStates;
    int varCount;
    int depth;
    int maxDepth;
};

static bool gpuTlaConfigureRuntime(JNIEnv* env) {
    static bool configured = false;
    if (configured) return true;
    // Standalone IR validation may run after frontier initialization. Preserve
    // its explicitly configured stack instead of silently lowering it here.
    size_t stackBytes = 0;
    cudaError_t err = cudaDeviceGetLimit(&stackBytes, cudaLimitStackSize);
    if (err == cudaSuccess && stackBytes < GPU_TLA_DEFAULT_STACK_BYTES)
        err = cudaDeviceSetLimit(cudaLimitStackSize, GPU_TLA_DEFAULT_STACK_BYTES);
    if (err == cudaSuccess) {
        configured = true;
        return true;
    }
    char message[192];
    snprintf(message, sizeof(message), "failed to configure generic GPU thread stack: %s",
            cudaGetErrorString(err));
    jclass errorClass = env->FindClass("java/lang/RuntimeException");
    if (errorClass != NULL) env->ThrowNew(errorClass, message);
    return false;
}

static long long* gSuccBranch = NULL;
static long long* gSuccOp = NULL;
static long long* gSuccExprProgram = NULL;
static long long* gSuccExprStarts = NULL;
static long long* gSuccExprLens = NULL;
static long long* gSuccHeap = NULL;
static long long* gSuccRoots = NULL;
static long long* gSuccOut = NULL;
static int* gSuccHeapTop = NULL;
static int gSuccBranchWords = 0;
static int gSuccOpWords = 0;
static int gSuccExprProgramWords = 0;
static int gSuccExprCount = 0;
static int gSuccVarCount = 0;
static int gSuccMaxOut = 0;
static int gSuccHeapCapacity = 0;

static void freeGenericSuccessorCache() {
    if (gSuccBranch) cudaFree(gSuccBranch);
    if (gSuccOp) cudaFree(gSuccOp);
    if (gSuccExprProgram) cudaFree(gSuccExprProgram);
    if (gSuccExprStarts) cudaFree(gSuccExprStarts);
    if (gSuccExprLens) cudaFree(gSuccExprLens);
    if (gSuccHeap) cudaFree(gSuccHeap);
    if (gSuccRoots) cudaFree(gSuccRoots);
    if (gSuccOut) cudaFree(gSuccOut);
    if (gSuccHeapTop) cudaFree(gSuccHeapTop);
    gSuccBranch = NULL;
    gSuccOp = NULL;
    gSuccExprProgram = NULL;
    gSuccExprStarts = NULL;
    gSuccExprLens = NULL;
    gSuccHeap = NULL;
    gSuccRoots = NULL;
    gSuccOut = NULL;
    gSuccHeapTop = NULL;
    gSuccBranchWords = 0;
    gSuccOpWords = 0;
    gSuccExprProgramWords = 0;
    gSuccExprCount = 0;
    gSuccVarCount = 0;
    gSuccMaxOut = 0;
    gSuccHeapCapacity = 0;
}

static cudaError_t ensureGenericSuccessorCache(int branchWords, int opWords,
        int exprProgramWords, int exprCount, int varCount, int maxOut, int heapRequired) {
    const bool shapeChanged = gSuccBranch == NULL || gSuccBranchWords != branchWords
            || gSuccOpWords != opWords || gSuccExprProgramWords != exprProgramWords
            || gSuccExprCount != exprCount || gSuccVarCount != varCount || gSuccMaxOut != maxOut;
    if (shapeChanged) {
        freeGenericSuccessorCache();
        gSuccBranchWords = branchWords;
        gSuccOpWords = opWords;
        gSuccExprProgramWords = exprProgramWords;
        gSuccExprCount = exprCount;
        gSuccVarCount = varCount;
        gSuccMaxOut = maxOut;
        cudaError_t err = cudaMalloc(&gSuccBranch, (size_t) branchWords * sizeof(long long));
        if (err != cudaSuccess) return err;
        err = cudaMalloc(&gSuccOp, (size_t) (opWords == 0 ? 1 : opWords) * sizeof(long long));
        if (err != cudaSuccess) return err;
        err = cudaMalloc(&gSuccExprProgram, (size_t) exprProgramWords * sizeof(long long));
        if (err != cudaSuccess) return err;
        err = cudaMalloc(&gSuccExprStarts, (size_t) exprCount * sizeof(long long));
        if (err != cudaSuccess) return err;
        err = cudaMalloc(&gSuccExprLens, (size_t) exprCount * sizeof(long long));
        if (err != cudaSuccess) return err;
        err = cudaMalloc(&gSuccRoots, (size_t) varCount * sizeof(long long));
        if (err != cudaSuccess) return err;
        const int outWords = 4 + maxOut + maxOut * varCount;
        err = cudaMalloc(&gSuccOut, (size_t) outWords * sizeof(long long));
        if (err != cudaSuccess) return err;
        err = cudaMalloc(&gSuccHeapTop, sizeof(int));
        if (err != cudaSuccess) return err;
    }
    if (gSuccHeap == NULL || gSuccHeapCapacity < heapRequired) {
        int newCapacity = heapRequired;
        if (gSuccHeapCapacity > 0 && gSuccHeapCapacity <= 1073741823) {
            const int doubled = gSuccHeapCapacity * 2;
            if (doubled > newCapacity) newCapacity = doubled;
        }
        long long* newHeap = NULL;
        const cudaError_t err = cudaMalloc(&newHeap, (size_t) newCapacity * sizeof(long long));
        if (err != cudaSuccess) return err;
        if (gSuccHeap) cudaFree(gSuccHeap);
        gSuccHeap = newHeap;
        gSuccHeapCapacity = newCapacity;
    }
    return cudaSuccess;
}

static int nextPow2Int(int x) {
    int p = 1;
    while (p < x && p > 0) p <<= 1;
    return p > 0 ? p : x;
}

struct SemanticVisitedLayout {
    size_t pages, keyBytes, digestBytes, idBytes, pointerBytes, totalBytes;
};

static bool gLegacy64KeyOnly = false;

static bool checkedOptionEnabled(const char* name) {
    const char* value = getenv(name);
    return value != nullptr && strcmp(value, "1") == 0;
}

static bool semanticAddSize(size_t* total, size_t count, size_t width) {
    if (width != 0 && count > SIZE_MAX / width) return false;
    const size_t bytes = count * width;
    if (*total > SIZE_MAX - bytes) return false;
    *total += bytes;
    return true;
}

// Shared by preflight, allocation, and the versioned allocation query.
static bool semanticVisitedLayoutBytes(int capacity, int shift, int mode,
        SemanticVisitedLayout* out) {
    *out = {};
    if (capacity <= 0 || (capacity & (capacity - 1)) != 0
            || shift < 12 || shift > 24 || !semanticIdentitySupported(mode)) return false;
    const size_t pageSize = (size_t) 1U << shift;
    const bool hasDigest = !semanticIdentitySingleKey(mode) && !(mode == 1 && gLegacy64KeyOnly);
    out->pages = ((size_t) capacity - 1U) / pageSize + 1U;
    if (!semanticAddSize(&out->keyBytes, capacity, sizeof(unsigned long long))
            || !semanticAddSize(&out->digestBytes, hasDigest ? capacity : 0,
                    sizeof(unsigned long long))
            || !semanticAddSize(&out->idBytes, capacity, sizeof(int))
            || !semanticAddSize(&out->pointerBytes, out->pages,
                    sizeof(unsigned long long*) + sizeof(int*)
                            + (hasDigest ? sizeof(unsigned long long*) : 0))
            || !semanticAddSize(&out->totalBytes, 1, out->keyBytes)
            || !semanticAddSize(&out->totalBytes, 1, out->digestBytes)
            || !semanticAddSize(&out->totalBytes, 1, out->idBytes)
            || !semanticAddSize(&out->totalBytes, 1, out->pointerBytes)
            || !semanticAddSize(&out->totalBytes, 1, sizeof(int))) return false;
    return true;
}

template<typename T>
static cudaError_t semanticVisitedMalloc(T** target, size_t bytes) {
    if (gSemanticVisitedFailAfter >= 0
            && gSemanticVisitedAllocations == gSemanticVisitedFailAfter) return cudaErrorMemoryAllocation;
    if (gSemanticVisitedAllocatedBytes > SIZE_MAX - bytes) return cudaErrorInvalidValue;
    const cudaError_t error = cudaMalloc(target, bytes);
    if (error == cudaSuccess) {
        gSemanticVisitedAllocatedBytes += bytes;
        gSemanticVisitedAllocations++;
    }
    return error;
}

static size_t genericResidentAllocationBytes(size_t* heapBytes, size_t* rootsBytes,
        size_t* scanBytes, size_t* frontierBytes, size_t* visitedBytes) {
    const size_t maxStates = (size_t) gGenericMaxStates;
    const size_t varCount = (size_t) gGenericVarCount;
    *heapBytes = (size_t) gGenericHeapWords * sizeof(long long)
            * (gGenericGcEnabled ? 2U : 1U);
    *heapBytes += (size_t) gInvariantLanes * invariantSliceWords * sizeof(long long);
    *rootsBytes = maxStates * varCount * sizeof(int) * 2U;
    *scanBytes = maxStates * sizeof(int) * 2U;
    *frontierBytes = maxStates * sizeof(int) * 2U;
    if (gSemanticPendingEnabled) {
        SemanticVisitedLayout layout;
        if (!semanticVisitedLayoutBytes(gGenericHashCapacity, gSemanticPendingPageShift,
                gSemanticIdentityMode, &layout)) return SIZE_MAX;
        *visitedBytes = layout.totalBytes;
        if (!semanticAddSize(visitedBytes, 1, sizeof(unsigned long long))
                || !semanticAddSize(visitedBytes, gSemanticPendingSnapshotCacheCapacity,
                        2U * sizeof(unsigned long long) + sizeof(int))
                || !semanticAddSize(visitedBytes, gSemanticPendingPermutations.size(), sizeof(int))
                || !semanticAddSize(visitedBytes, gSemanticPendingModelStrings.size(), sizeof(unsigned long long))
                || !semanticAddSize(visitedBytes, gSemanticPendingModelTypes.size(), sizeof(int))
                || !semanticAddSize(visitedBytes, gSemanticPendingStringIds.size(), sizeof(unsigned long long))
                || !semanticAddSize(visitedBytes, gSemanticPendingStringTokens.size(), sizeof(int))
                || !semanticAddSize(visitedBytes, gSemanticPendingStringOffsets.size(), sizeof(int))
                || !semanticAddSize(visitedBytes, gSemanticPendingStringChars.size(), sizeof(unsigned short))
                || !semanticAddSize(visitedBytes, gSemanticPendingInvariantOrdinals.size(), sizeof(int))) return SIZE_MAX;
    } else {
        *visitedBytes = (size_t) gGenericHashCapacity
                * sizeof(unsigned long long);
    }
    size_t total = 0;
    if (!semanticAddSize(&total, 1, *heapBytes) || !semanticAddSize(&total, 1, *rootsBytes)
            || !semanticAddSize(&total, 1, *scanBytes) || !semanticAddSize(&total, 1, *frontierBytes)
            || !semanticAddSize(&total, 1, *visitedBytes)) return SIZE_MAX;
    return total;
}

static void genericResidentThrowPreflightError(JNIEnv* env, size_t requestedBytes,
        size_t freeBytes, size_t totalBytes, size_t heapBytes, size_t rootsBytes,
        size_t scanBytes, size_t frontierBytes, size_t visitedBytes) {
    char message[768];
    snprintf(message, sizeof(message),
            "generic GPU resident initialization requires at least %zuMiB but CUDA has "
            "%zuMiB free of %zuMiB (heap=%zuMiB%s, roots=%zuMiB, scan=%zuMiB, "
            "frontiers=%zuMiB, visited=%zuMiB; maxStates=%d, varCount=%d, "
            "heapWords=%d, hashCapacity=%d). Release GPU memory or lower "
            "-Dtlc.gpu.generic.heap.extra.words, -Dtlc.gpu.generic.max.states, and "
            "-Dtlc.gpu.generic.hash.capacity. This check excludes later IR/runtime "
            "allocations, so leave additional headroom.",
            requestedBytes / (1024 * 1024), freeBytes / (1024 * 1024),
            totalBytes / (1024 * 1024), heapBytes / (1024 * 1024),
            gGenericGcEnabled ? " (two heaps for GC)" : "", rootsBytes / (1024 * 1024),
            scanBytes / (1024 * 1024), frontierBytes / (1024 * 1024),
            visitedBytes / (1024 * 1024), gGenericMaxStates, gGenericVarCount,
            gGenericHeapWords, gGenericHashCapacity);
    jclass errorClass = env->FindClass("java/lang/RuntimeException");
    if (errorClass != NULL) env->ThrowNew(errorClass, message);
}

static void freeGenericResidentProgram() {
    const bool noProjection = false;
    cudaMemcpyToSymbol(dInvariantDependencyProjection, &noProjection, sizeof(noProjection));
    cudaMemcpyToSymbol(dPreviouslyCheckedInputs, &noProjection, sizeof(noProjection));
    if (gGenericNextTasks) cudaFree(gGenericNextTasks);
    gGenericNextTasks = nullptr;
    gGenericNextTaskCount = 0;
    if (gGenericResidentBranch) cudaFree(gGenericResidentBranch);
    if (gGenericResidentOp) cudaFree(gGenericResidentOp);
    if (gGenericResidentExprProgram) cudaFree(gGenericResidentExprProgram);
    if (gGenericResidentExprStarts) cudaFree(gGenericResidentExprStarts);
    if (gGenericResidentExprLens) cudaFree(gGenericResidentExprLens);
    gGenericResidentBranch = NULL;
    gGenericResidentOp = NULL;
    gGenericResidentExprProgram = NULL;
    gGenericResidentExprStarts = NULL;
    gGenericResidentExprLens = NULL;
    gGenericResidentBranchWords = 0;
    gGenericResidentOpWords = 0;
    gGenericResidentExprProgramWords = 0;
    gGenericResidentExprCount = 0;
    gGenericResidentConstantWords = 0;
    gGenericResidentProgramReady = false;
    gGenericHasCalls = false;
}

static void freeGpuSegmentedResources() {
    if (gGpuComputeStream) cudaStreamSynchronize(gGpuComputeStream);
    if (gGpuCopyStream) cudaStreamSynchronize(gGpuCopyStream);
    if (gGpuUploadStream) cudaStreamSynchronize(gGpuUploadStream);
    for (int i = 0; i < 2; i++) {
        if (gGpuComputeDone[i]) cudaEventDestroy(gGpuComputeDone[i]);
        if (gGpuCopyDone[i]) cudaEventDestroy(gGpuCopyDone[i]);
        if (gGpuOutputHeap[i]) cudaFree(gGpuOutputHeap[i]);
        if (gGpuOutputRoots[i]) cudaFree(gGpuOutputRoots[i]);
        if (gGpuOutputControl[i]) cudaFree(gGpuOutputControl[i]);
        if (gGpuPinnedHeap[i]) cudaFreeHost(gGpuPinnedHeap[i]);
        if (gGpuPinnedControl[i]) cudaFreeHost(gGpuPinnedControl[i]);
        if (gGpuOutputShareHits[i]) cudaFree(gGpuOutputShareHits[i]);
        if (gGpuOutputShareMisses[i]) cudaFree(gGpuOutputShareMisses[i]);
        if (gGpuInputReady[i]) cudaEventDestroy(gGpuInputReady[i]);
        if (gGpuInputConsumed[i]) cudaEventDestroy(gGpuInputConsumed[i]);
        if (gGpuEdgeCopyDone[i]) cudaEventDestroy(gGpuEdgeCopyDone[i]);
        if (gGpuInputHeap[i]) cudaFree(gGpuInputHeap[i]);
        if (gGpuInputRoots[i]) cudaFree(gGpuInputRoots[i]);
        if (gGpuPinnedInputHeap[i]) cudaFreeHost(gGpuPinnedInputHeap[i]);
        if (gGpuPinnedInputRoots[i]) cudaFreeHost(gGpuPinnedInputRoots[i]);
        if (gGpuPinnedEdgeRecords[i]) cudaFreeHost(gGpuPinnedEdgeRecords[i]);
        if (gGpuCsrDevice[i]) cudaFree(gGpuCsrDevice[i]);
        if (gGpuPinnedCsr[i]) cudaFreeHost(gGpuPinnedCsr[i]);
        gGpuComputeDone[i] = NULL;
        gGpuCopyDone[i] = NULL;
        gGpuOutputHeap[i] = NULL;
        gGpuOutputRoots[i] = NULL;
        gGpuOutputControl[i] = NULL;
        gGpuPinnedHeap[i] = NULL;
        gGpuPinnedControl[i] = NULL;
        gGpuOutputShareHits[i] = NULL;
        gGpuOutputShareMisses[i] = NULL;
        gGpuInputReady[i] = NULL;
        gGpuInputConsumed[i] = NULL;
        gGpuEdgeCopyDone[i] = NULL;
        gGpuInputHeap[i] = NULL;
        gGpuInputRoots[i] = NULL;
        gGpuPinnedInputHeap[i] = NULL;
        gGpuPinnedInputRoots[i] = NULL;
        gGpuPinnedEdgeRecords[i] = NULL;
        gGpuCsrDevice[i] = NULL;
        gGpuPinnedCsr[i] = NULL;
        gGpuCsrInUse[i] = false;
    }
    if (gGpuComputeStream) cudaStreamDestroy(gGpuComputeStream);
    if (gGpuCopyStream) cudaStreamDestroy(gGpuCopyStream);
    if (gGpuUploadStream) cudaStreamDestroy(gGpuUploadStream);
    if (gGpuAcceptedRoots) cudaFree(gGpuAcceptedRoots);
    if (gGpuAcceptedIndices) cudaFree(gGpuAcceptedIndices);
    if (gGpuAcceptedCount) cudaFree(gGpuAcceptedCount);
    if (gGpuEdgeControl) cudaFree(gGpuEdgeControl);
    if (gGpuEdgeControlAlt) cudaFree(gGpuEdgeControlAlt);
    if (gGpuEdgeRecords) cudaFree(gGpuEdgeRecords);
    if (gGpuEdgeRecordsAlt) cudaFree(gGpuEdgeRecordsAlt);
    if (gGpuEdgeRoots) cudaFree(gGpuEdgeRoots);
    if (gGpuEdgeCount) cudaFree(gGpuEdgeCount);
    if (gGpuSourceSuccessorCounts) cudaFree(gGpuSourceSuccessorCounts);
    if (gGpuPropertyViolationOrdinal) cudaFree(gGpuPropertyViolationOrdinal);
    if (gGpuFailureSource) cudaFree(gGpuFailureSource);
    if (gGpuSourceActionEnabled) cudaFree(gGpuSourceActionEnabled);
    if (gGpuStateLabelKinds) cudaFree(gGpuStateLabelKinds);
    if (gGpuStateLabelOperands) cudaFree(gGpuStateLabelOperands);
    if (gGpuShareKeys) cudaFree(gGpuShareKeys);
    if (gGpuShareValues) cudaFree(gGpuShareValues);
    if (gGpuShareSizes) cudaFree(gGpuShareSizes);
    if (gGpuShareOffsets) cudaFree(gGpuShareOffsets);
    if (gGpuShareHits) cudaFree(gGpuShareHits);
    if (gGpuShareMisses) cudaFree(gGpuShareMisses);
    gGpuComputeStream = NULL;
    gGpuCopyStream = NULL;
    gGpuUploadStream = NULL;
    gGpuInputHeapCapacity = 0;
    gGpuInputRootsCapacity = 0;
    gGpuAcceptedRoots = NULL;
    gGpuAcceptedIndices = NULL;
    gGpuAcceptedCount = NULL;
    gGpuEdgeControl = NULL;
    gGpuEdgeControlAlt = NULL;
    gGpuEdgeRecords = NULL;
    gGpuEdgeRecordsAlt = NULL;
    gGpuEdgeRoots = NULL;
    gGpuEdgeCount = NULL;
    gGpuSourceSuccessorCounts = NULL;
    gGpuPropertyViolationOrdinal = NULL;
    gGpuFailureSource = NULL;
    gGpuSourceActionEnabled = NULL;
    gGpuStateLabelKinds = NULL;
    gGpuStateLabelOperands = NULL;
    gGpuStateLabelCount = 0;
    gGpuCsrCapacityBytes = 0U;
    gGpuEdgeCapacity = 0;
    gGpuSourceCapacity = 0;
    gGpuCaptureEdges = false;
    gGpuCompactEdges = false;
    gGpuCaptureStuttering = false;
    gGpuCheckDeadlock = false;
    gGpuActionPropertyExprFirst = -1;
    gGpuActionPropertyExprCount = 0;
    gGpuLivenessActionExprFirst = -1;
    gGpuLivenessActionExprCount = 0;
    gGpuLivenessWeakFairMask = 0ULL;
    gGpuShareKeys = NULL;
    gGpuShareValues = NULL;
    gGpuShareSizes = NULL;
    gGpuShareOffsets = NULL;
    gGpuShareHits = NULL;
    gGpuShareMisses = NULL;
    gGpuOutputHeapWords = 0;
    gGpuOutputMaxStates = 0;
    gGpuShareCapacity = 0;
    gGpuJavaBatchBytes = 64 * 1024 * 1024;
    gGpuSegmentedDistinctCount = 0ULL;
}

static bool fingerprintTraversalFailed(JNIEnv* env) {
    if (!gFingerprintSortStride) return false;
    int reason = 0;
    const auto error = cudaMemcpyFromSymbol(&reason, dFingerprintTraversalError, sizeof(reason));
    if (error == cudaSuccess && !reason) return false;
    const char* description;
    switch (reason) {
    case 1: description = "kernel lane exceeds the workspace slot count"; break;
    case 2: description = "nested sorting workspace exhausted (tlc.gpu.checked.fingerprint.presort.words)"; break;
    case 3: description = "semantic comparison failed"; break;
    case 4: description = "duplicate function key or record field token"; break;
    case 5: description = "missing record field token"; break;
    default: description = "unsupported value, invalid encoding or fingerprint depth exceeded"; break;
    }
    char message[256];
    snprintf(message, sizeof(message), "GPU fingerprint presort failed: %s",
            error == cudaSuccess ? description : cudaGetErrorString(error));
    jclass type = env->FindClass("java/lang/IllegalStateException");
    if (type) env->ThrowNew(type, message);
    return true;
}

static cudaError_t initializeFingerprintTraversal(int stride, int slots, bool trace, size_t bytes) {
    if (!stride && !trace) return cudaSuccess;
    gFingerprintSortStride = stride;
    gFingerprintSortSlots = slots;
    gPendingFingerprintTraversalTrace = trace;
    cudaError_t error = bytes ? cudaMalloc(&gFingerprintSortWords, bytes) : cudaSuccess;
    // A cache allocation is optional. The original sorting workspace remains usable.
    if (error == cudaSuccess && bytes && gGenericGpuSegmented
            && cudaMalloc(&gFingerprintOrderCache,
                    fingerprintOrderCacheSlots * sizeof(FingerprintOrderCacheEntry)) != cudaSuccess) {
        gFingerprintOrderCache = nullptr;
    }
    if (error == cudaSuccess) error = cudaMemcpyToSymbol(dFingerprintOrderCache,
            &gFingerprintOrderCache, sizeof(gFingerprintOrderCache));
    const long long* noHeap = nullptr;
    if (error == cudaSuccess) error = cudaMemcpyToSymbol(dFingerprintOrderHeap, &noHeap, sizeof(noHeap));
    const int zero = 0;
    const unsigned long long hits[2] = {};
    if (error == cudaSuccess) error = cudaMemcpyToSymbol(dFingerprintSortWords, &gFingerprintSortWords, sizeof(gFingerprintSortWords));
    if (error == cudaSuccess) error = cudaMemcpyToSymbol(dFingerprintSortStride, &stride, sizeof(stride));
    if (error == cudaSuccess) error = cudaMemcpyToSymbol(dFingerprintSortSlots, &slots, sizeof(slots));
    if (error == cudaSuccess) error = cudaMemcpyToSymbol(dFingerprintTraversalError, &zero, sizeof(zero));
    if (error == cudaSuccess) error = cudaMemcpyToSymbol(dFingerprintTraversalHits, hits, sizeof(hits));
    if (error == cudaSuccess) error = cudaMemcpyToSymbol(dFingerprintTraversalTrace, &trace, sizeof(trace));
    return error;
}

static NewLegacyExpansionPool* gNewLegacyExpansion = nullptr;

#ifdef TLC_NEW_LEGACY_DIAGNOSTICS
static void reportNewLegacyTableCounters() {
    if (gSemanticIdentityMode == GPU_IDENTITY_NEW_LEGACY64) {
        NewLegacyTableCounters counters{};
        if (cudaMemcpyFromSymbol(&counters, dNewLegacyTableCounters, sizeof(counters)) == cudaSuccess) {
            fprintf(stderr, "NEW_LEGACY_TABLE tables=%llu grows=%llu growFailures=%llu nestedFailures=%llu"
                    " fallbacks=%llu comparisons=%llu probes=%llu searches=%llu maxProbe=%llu"
                    " maxDistinct=%llu activeLeases=%llu peakLeases=%llu peakScratchBytes=%llu\n",
                    counters.tables, counters.grows, counters.growFailures, counters.nestedFailures,
                    counters.fallbacks, counters.comparisons, counters.probes, counters.searches,
                    counters.maxProbe, counters.maxDistinct, counters.activeLeases, counters.maxLeases,
                    counters.maxBytes);
            for (int i = 0; i < 12; ++i) {
                fprintf(stderr, "NEW_LEGACY_SIZE bucket=%d physical=%llu distinct=%llu\n",
                        i, counters.physical[i], counters.distinct[i]);
            }
        }
    }
}
#endif

static void freeFiniteStateDictionary() {
    const FiniteStateDictionary empty{};
    cudaMemcpyToSymbol(dFiniteStateDictionary, &empty, sizeof(empty));
    if (gFiniteStateHeap) cudaFree(gFiniteStateHeap);
    if (gFiniteStateRoots) cudaFree(gFiniteStateRoots);
    if (gFiniteStateStarts) cudaFree(gFiniteStateStarts);
    gFiniteStateHeap = NULL;
    gFiniteStateRoots = NULL;
    gFiniteStateStarts = NULL;
}

static void freeSemanticRuntime() {
    if (gFiniteStateHeap) freeFiniteStateDictionary();

    if (gNewLegacyExpansion) {
        cudaFree(gNewLegacyExpansion);
        gNewLegacyExpansion = nullptr;
        cudaMemcpyToSymbol(dNewLegacyExpansion, &gNewLegacyExpansion, sizeof(gNewLegacyExpansion));
    }

    if (gFingerprintSortWords || gPendingFingerprintTraversalTrace || gFingerprintSortStride) {
        int* empty = NULL;
        const int zero = 0;
        const bool disabled = false;
        cudaMemcpyToSymbol(dFingerprintSortStride, &zero, sizeof(zero));
        cudaMemcpyToSymbol(dFingerprintSortSlots, &zero, sizeof(zero));
        cudaMemcpyToSymbol(dFingerprintSortWords, &empty, sizeof(empty));
        cudaMemcpyToSymbol(dFingerprintTraversalTrace, &disabled, sizeof(disabled));
        if (gFingerprintSortWords) cudaFree(gFingerprintSortWords);
    }
    if (gFingerprintOrderCache) {
        cudaFree(gFingerprintOrderCache);
        gFingerprintOrderCache = nullptr;
        cudaMemcpyToSymbol(dFingerprintOrderCache, &gFingerprintOrderCache, sizeof(gFingerprintOrderCache));
    }
    gFingerprintSortWords = NULL;
    gFingerprintSortStride = gFingerprintSortSlots = gPendingFingerprintSortStride = 0;
    gPendingFingerprintTraversalTrace = false;
    if (gCallScratch) {
        cudaFree(gCallScratch);
        gCallScratch = NULL; gCallScratchCount = 0;
        GpuTlaCallData* noScratch = NULL; int noLanes = 0;
        cudaMemcpyToSymbol(dCallScratch, &noScratch, sizeof(noScratch));
        cudaMemcpyToSymbol(dCallScratchCount, &noLanes, sizeof(noLanes));
    }
    gSemanticPendingIdentityMode = 0;
    gSemanticIdentityPrepared = false;
    gSemanticIdentityMode = 0;
    gSemanticIdentityConfigured = false;
    gSemanticIdentityStarted = false;
    const int defaultIdentity = 0;
    cudaMemcpyToSymbol(dSemanticIdentityMode, &defaultIdentity, sizeof(defaultIdentity));
    const bool disableResumableProbe = false;
    cudaMemcpyToSymbol(dResumableVisitedProbe, &disableResumableProbe, sizeof(disableResumableProbe));
    if (gSemanticViewVariables) cudaFree(gSemanticViewVariables);
    if (gSemanticViewProgram) cudaFree(gSemanticViewProgram);
    gSemanticViewVariables = NULL;
    gSemanticViewProgram = NULL;
    gSemanticViewConstants.clear();
    gSemanticViewMode = 0;
    const int noView = 0;
    cudaMemcpyToSymbol(dSemanticViewMode, &noView, sizeof(noView));
    if (gSemanticVisitedSlabs.empty()) {
        for (auto* page : gSemanticVisitedKeyPageHost) if (page) cudaFree(page);
        for (auto* page : gSemanticVisitedIdPageHost) if (page) cudaFree(page);
        for (auto* page : gSemanticVisitedDigestPageHost) if (page) cudaFree(page);
    } else {
        for (void* slab : gSemanticVisitedSlabs) cudaFree(slab);
    }
    gSemanticVisitedSlabs.clear();
    gSemanticVisitedKeyPageHost.clear();
    gSemanticVisitedDigestPageHost.clear();
    gSemanticVisitedIdPageHost.clear();
    if (gSemanticVisitedKeyPages) cudaFree(gSemanticVisitedKeyPages);
    if (gSemanticVisitedDigestPages) cudaFree(gSemanticVisitedDigestPages);
    if (gSemanticVisitedIdPages) cudaFree(gSemanticVisitedIdPages);
    if (gSemanticNextStableId) cudaFree(gSemanticNextStableId);
    if (gSemanticSnapshotCacheKeys) cudaFree(gSemanticSnapshotCacheKeys);
    if (gSemanticSnapshotCacheDigests) cudaFree(gSemanticSnapshotCacheDigests);
    if (gSemanticSnapshotCacheValues) cudaFree(gSemanticSnapshotCacheValues);
    if (gSemanticPermutationMap) cudaFree(gSemanticPermutationMap);
    if (gSemanticModelStrings) cudaFree(gSemanticModelStrings);
    if (gSemanticModelTypes) cudaFree(gSemanticModelTypes);
    if (gSemanticStringIds) cudaFree(gSemanticStringIds);
    if (gSemanticStringTokens) cudaFree(gSemanticStringTokens);
    if (gSemanticStringOffsets) cudaFree(gSemanticStringOffsets);
    if (gSemanticStringChars) cudaFree(gSemanticStringChars);
    if (gSemanticInvariantOrdinals) cudaFree(gSemanticInvariantOrdinals);
    gSemanticVisitedKeyPages = NULL;
    gSemanticVisitedDigestPages = NULL;
    gSemanticVisitedIdPages = NULL;
    gSemanticVisitedAllocatedBytes = 0;
    gSemanticVisitedAllocations = 0;
    gSemanticVisitedFailAfter = -1;
    cudaMemcpyToSymbol(dSemanticVisitedDigestPages, &gSemanticVisitedDigestPages,
            sizeof(gSemanticVisitedDigestPages));
    cudaMemcpyToSymbol(dSemanticVisitedKeyPages, &gSemanticVisitedKeyPages,
            sizeof(gSemanticVisitedKeyPages));
    cudaMemcpyToSymbol(dSemanticVisitedIdPages, &gSemanticVisitedIdPages,
            sizeof(gSemanticVisitedIdPages));
    gSemanticNextStableId = NULL;
    gSemanticSnapshotCacheKeys = NULL;
    gSemanticSnapshotCacheDigests = NULL;
    gSemanticSnapshotCacheValues = NULL;
    gSemanticPermutationMap = NULL;
    gSemanticModelStrings = NULL;
    gSemanticModelTypes = NULL;
    gSemanticStringIds = NULL;
    gSemanticStringTokens = NULL;
    gSemanticStringOffsets = NULL;
    gSemanticStringChars = NULL;
    gSemanticInvariantOrdinals = NULL;
    const int disabled = 0;
    cudaMemcpyToSymbol(dSemanticEnabled, &disabled, sizeof(disabled));
}

template<typename T>
static cudaError_t semanticCopyVector(T** target,
        const std::vector<T>& source) {
    *target = NULL;
    if (source.empty()) return cudaSuccess;
    cudaError_t error = cudaMalloc(target, source.size() * sizeof(T));
    if (error == cudaSuccess) {
        error = cudaMemcpy(*target, source.data(),
                source.size() * sizeof(T), cudaMemcpyHostToDevice);
    }
    return error;
}

static void semanticBuildFpTable(unsigned long long polynomial,
        unsigned long long table[256]) {
    unsigned long long powers[72];
    unsigned long long value = 0x8000000000000000ULL;
    for (int i = 0; i < 72; i++) {
        powers[i] = value;
        const unsigned long long mask = (value & 1ULL) != 0ULL
                ? polynomial : 0ULL;
        value = (value >> 1) ^ mask;
    }
    for (int byte = 0; byte < 256; byte++) {
        unsigned long long entry = 0ULL;
        for (int bit = 0; bit < 8; bit++) {
            if ((byte & (1 << bit)) != 0) entry ^= powers[71 - bit];
        }
        table[byte] = entry;
    }
}

template<typename T>
static cudaError_t semanticAllocateVisitedSlab(std::vector<T*>& pages, size_t firstPage,
        size_t endPage, size_t pageSize) {
    const size_t first = firstPage * pageSize;
    const size_t entries = std::min(endPage * pageSize, (size_t) gGenericHashCapacity) - first;
    T* slab = NULL;
    cudaError_t error = semanticVisitedMalloc(&slab, entries * sizeof(T));
    if (error != cudaSuccess) return error;
    gSemanticVisitedSlabs.push_back(slab);
    for (size_t page = firstPage; page < endPage; page++)
        pages[page] = slab + (page - firstPage) * pageSize;
    return cudaMemset(slab, 0, entries * sizeof(T));
}

static void semanticReleaseVisitedSlabs() {
    for (void* slab : gSemanticVisitedSlabs) cudaFree(slab);
    gSemanticVisitedSlabs.clear();
    std::fill(gSemanticVisitedKeyPageHost.begin(), gSemanticVisitedKeyPageHost.end(), nullptr);
    std::fill(gSemanticVisitedDigestPageHost.begin(), gSemanticVisitedDigestPageHost.end(), nullptr);
    std::fill(gSemanticVisitedIdPageHost.begin(), gSemanticVisitedIdPageHost.end(), nullptr);
    // Called before allocating the directory tables and the stable ID.
    gSemanticVisitedAllocatedBytes = 0;
    gSemanticVisitedAllocations = 0;
}

static cudaError_t initializeSemanticRuntime() {
    if (!gSemanticPendingEnabled) return cudaSuccess;
    SemanticVisitedLayout layout;
    if (!gSemanticIdentityConfigured || !semanticVisitedLayoutBytes(gGenericHashCapacity,
            gSemanticPendingPageShift, gSemanticIdentityMode, &layout)) return cudaErrorInvalidValue;
    if (gSemanticIdentityMode == GPU_IDENTITY_NEW_LEGACY64) {
        const size_t bytes = sizeof(NewLegacyExpansionPool);
        auto status = cudaMalloc(&gNewLegacyExpansion, bytes);
        if (status == cudaErrorMemoryAllocation) {
            cudaGetLastError();
        } else {
            if (status != cudaSuccess) return status;
            status = cudaMemset(gNewLegacyExpansion, 0, bytes);
            if (status != cudaSuccess) return status;
            status = cudaMemcpyToSymbol(dNewLegacyExpansion, &gNewLegacyExpansion, sizeof(gNewLegacyExpansion));
            if (status != cudaSuccess) return status;
        }
    }
#ifdef TLC_NEW_LEGACY_DIAGNOSTICS
    const NewLegacyTableCounters tableCounters{};
    auto diagnosticsError = cudaMemcpyToSymbol(dNewLegacyTableCounters, &tableCounters, sizeof(tableCounters));
    if (diagnosticsError != cudaSuccess) return diagnosticsError;
#endif
#ifdef TLC_VISITED_DIAGNOSTICS
    const VisitedProbeCounters visitedCounters{};
    auto visitedDiagnosticsError = cudaMemcpyToSymbol(dVisitedProbeCounters, &visitedCounters, sizeof(visitedCounters));
    if (visitedDiagnosticsError != cudaSuccess) return visitedDiagnosticsError;
#endif
    const bool hasDigest = layout.digestBytes != 0;
    const char* hooks = getenv("TLC_GPU_CHECKED_TEST_HOOKS");
    const char* fail = getenv("TLC_GPU_CHECKED_TEST_VISITED_ALLOC_FAIL_AFTER");
    if (hooks && strcmp(hooks, "1") == 0 && fail) {
        char* end = NULL;
        const long value = strtol(fail, &end, 10);
        if (!end || *end || value < 0 || value > INT_MAX) return cudaErrorInvalidValue;
        gSemanticVisitedFailAfter = (int) value;
    }
    cudaError_t error = semanticCopyVector(&gSemanticPermutationMap,
            gSemanticPendingPermutations);
    if (error == cudaSuccess) error = semanticCopyVector(
            &gSemanticModelStrings, gSemanticPendingModelStrings);
    if (error == cudaSuccess) error = semanticCopyVector(
            &gSemanticModelTypes, gSemanticPendingModelTypes);
    if (error == cudaSuccess) error = semanticCopyVector(
            &gSemanticStringIds, gSemanticPendingStringIds);
    if (error == cudaSuccess) error = semanticCopyVector(
            &gSemanticStringTokens, gSemanticPendingStringTokens);
    if (error == cudaSuccess) error = semanticCopyVector(
            &gSemanticStringOffsets, gSemanticPendingStringOffsets);
    if (error == cudaSuccess) error = semanticCopyVector(
            &gSemanticStringChars, gSemanticPendingStringChars);
    if (error == cudaSuccess) error = semanticCopyVector(
            &gSemanticInvariantOrdinals,
            gSemanticPendingInvariantOrdinals);
    if (error != cudaSuccess) return error;

    const int pageShift = gSemanticPendingPageShift;
    const int pageSize = 1 << pageShift;
    const int pageCount = (int) layout.pages;
    gSemanticVisitedKeyPageHost.assign(pageCount, NULL);
    gSemanticVisitedDigestPageHost.assign(hasDigest ? pageCount : 0, NULL);
    gSemanticVisitedIdPageHost.assign(pageCount, NULL);
    // Bound the allocation granularity: do not require a table-sized contiguous block.
    // The fault-injection ABI exercises the reference allocator's individual requests.
    const char* coalesce = getenv("TLC_GPU_VISITED_COALESCE");
    bool coalesced = coalesce && strcmp(coalesce, "1") == 0
            && pageCount >= 4 && gSemanticVisitedFailAfter < 0;
    if (coalesced) {
        const size_t chunkPages = std::max((size_t) 1,
                std::min((size_t) 32, (size_t) (256U << 20) / (pageSize * sizeof(unsigned long long))));
        gSemanticVisitedSlabs.reserve(((pageCount + chunkPages - 1) / chunkPages)
                * (hasDigest ? 3 : 2));
        for (size_t page = 0; page < (size_t) pageCount && error == cudaSuccess; page += chunkPages) {
            const size_t end = std::min(page + chunkPages, (size_t) pageCount);
            error = semanticAllocateVisitedSlab(gSemanticVisitedKeyPageHost, page, end, pageSize);
            if (error == cudaSuccess && hasDigest)
                error = semanticAllocateVisitedSlab(gSemanticVisitedDigestPageHost, page, end, pageSize);
            if (error == cudaSuccess)
                error = semanticAllocateVisitedSlab(gSemanticVisitedIdPageHost, page, end, pageSize);
        }
        if (error != cudaSuccess) {
            semanticReleaseVisitedSlabs();
            if (error == cudaErrorMemoryAllocation) {
                coalesced = false;
                error = cudaSuccess;
                fprintf(stderr, "GPU visited allocation: falling back to pages after slab allocation failure\n");
            }
        }
    }
    for (int page = 0; !coalesced && page < pageCount && error == cudaSuccess; page++) {
        const int first = page * pageSize;
        const int entries = std::min(pageSize,
                gGenericHashCapacity - first);
        error = semanticVisitedMalloc(&gSemanticVisitedKeyPageHost[page],
                (size_t) entries * sizeof(unsigned long long));
        if (error == cudaSuccess) {
            error = cudaMemset(gSemanticVisitedKeyPageHost[page], 0,
                    (size_t) entries * sizeof(unsigned long long));
        }
        if (error == cudaSuccess && hasDigest) {
            error = semanticVisitedMalloc(&gSemanticVisitedDigestPageHost[page],
                    (size_t) entries * sizeof(unsigned long long));
        }
        if (error == cudaSuccess && hasDigest) {
            error = cudaMemset(gSemanticVisitedDigestPageHost[page], 0,
                    (size_t) entries * sizeof(unsigned long long));
        }
        if (error == cudaSuccess) {
            error = semanticVisitedMalloc(&gSemanticVisitedIdPageHost[page],
                    (size_t) entries * sizeof(int));
        }
        if (error == cudaSuccess) {
            error = cudaMemset(gSemanticVisitedIdPageHost[page], 0,
                    (size_t) entries * sizeof(int));
        }
    }
    if (error == cudaSuccess) error = semanticVisitedMalloc(&gSemanticVisitedKeyPages,
            (size_t) pageCount * sizeof(unsigned long long*));
    if (error == cudaSuccess && hasDigest) error = semanticVisitedMalloc(&gSemanticVisitedDigestPages,
            (size_t) pageCount * sizeof(unsigned long long*));
    if (error == cudaSuccess) error = semanticVisitedMalloc(&gSemanticVisitedIdPages,
            (size_t) pageCount * sizeof(int*));
    if (error == cudaSuccess) error = cudaMemcpy(gSemanticVisitedKeyPages,
            gSemanticVisitedKeyPageHost.data(),
            (size_t) pageCount * sizeof(unsigned long long*),
            cudaMemcpyHostToDevice);
    if (error == cudaSuccess && hasDigest) error = cudaMemcpy(gSemanticVisitedDigestPages,
            gSemanticVisitedDigestPageHost.data(),
            (size_t) pageCount * sizeof(unsigned long long*), cudaMemcpyHostToDevice);
    if (error == cudaSuccess) error = cudaMemcpy(gSemanticVisitedIdPages,
            gSemanticVisitedIdPageHost.data(),
            (size_t) pageCount * sizeof(int*), cudaMemcpyHostToDevice);
    if (error == cudaSuccess) error = semanticVisitedMalloc(&gSemanticNextStableId,
            sizeof(int));
    if (error == cudaSuccess) error = cudaMemset(gSemanticNextStableId, 0,
            sizeof(int));
    if (error == cudaSuccess && gSemanticPendingSnapshotCacheCapacity > 0) {
        error = cudaMalloc(&gSemanticSnapshotCacheKeys,
                (size_t) gSemanticPendingSnapshotCacheCapacity
                        * sizeof(unsigned long long));
    }
    if (error == cudaSuccess && gSemanticPendingSnapshotCacheCapacity > 0) {
        error = cudaMalloc(&gSemanticSnapshotCacheDigests,
                (size_t) gSemanticPendingSnapshotCacheCapacity * sizeof(unsigned long long));
    }
    if (error == cudaSuccess && gSemanticPendingSnapshotCacheCapacity > 0) {
        error = cudaMalloc(&gSemanticSnapshotCacheValues,
                (size_t) gSemanticPendingSnapshotCacheCapacity * sizeof(int));
    }
    if (error == cudaSuccess && gSemanticPendingSnapshotCacheCapacity > 0) {
        error = cudaMemset(gSemanticSnapshotCacheKeys, 0,
                (size_t) gSemanticPendingSnapshotCacheCapacity
                        * sizeof(unsigned long long));
    }
    if (error == cudaSuccess && gSemanticPendingSnapshotCacheCapacity > 0) {
        error = cudaMemset(gSemanticSnapshotCacheValues, 0,
                (size_t) gSemanticPendingSnapshotCacheCapacity * sizeof(int));
    }
    if (error != cudaSuccess) return error;
    if (gSemanticVisitedAllocatedBytes != layout.totalBytes) return cudaErrorInvalidValue;
    if (coalesce && strcmp(coalesce, "1") == 0)
        fprintf(stderr, "GPU visited allocation: strategy=%s pages=%d allocations=%d bytes=%zu\n",
                coalesced ? "coalesced" : "pages", pageCount, gSemanticVisitedAllocations,
                gSemanticVisitedAllocatedBytes);

    unsigned long long fpTable[256];
    semanticBuildFpTable(gSemanticPendingFpPolynomial, fpTable);
    error = cudaMemcpyToSymbol(cSemanticFpTable, fpTable,
            sizeof(fpTable));
    const int enabled = 1;
    const int stringCount = (int) gSemanticPendingStringIds.size();
    const int pageMask = pageSize - 1;
    const int invariantCount = (int)
            gSemanticPendingInvariantOrdinals.size();
#define SEMANTIC_SYMBOL_COPY(symbol, value) \
    if (error == cudaSuccess) error = cudaMemcpyToSymbol(symbol, &(value), sizeof(value))
    SEMANTIC_SYMBOL_COPY(dSemanticModelCount, gSemanticPendingModelCount);
    SEMANTIC_SYMBOL_COPY(dSemanticIdentityMode, gSemanticIdentityMode);
    SEMANTIC_SYMBOL_COPY(dLegacy64KeyOnly, gLegacy64KeyOnly);
    SEMANTIC_SYMBOL_COPY(dSemanticPermutationCount,
            gSemanticPendingPermutationCount);
    SEMANTIC_SYMBOL_COPY(dSemanticStringCount, stringCount);
    SEMANTIC_SYMBOL_COPY(dSemanticPageShift, pageShift);
    SEMANTIC_SYMBOL_COPY(dSemanticPageMask, pageMask);
    SEMANTIC_SYMBOL_COPY(dSemanticVisitedCapacity, gGenericHashCapacity);
    SEMANTIC_SYMBOL_COPY(dSemanticInvariantExprFirst,
            gSemanticPendingInvariantExprFirst);
    SEMANTIC_SYMBOL_COPY(dSemanticInvariantCount, invariantCount);
    SEMANTIC_SYMBOL_COPY(dSemanticSnapshotOrdinal,
            gSemanticPendingSnapshotOrdinal);
    SEMANTIC_SYMBOL_COPY(dSemanticOpsVariable,
            gSemanticPendingOpsVariable);
    SEMANTIC_SYMBOL_COPY(dSemanticNoValModel,
            gSemanticPendingNoValModel);
    SEMANTIC_SYMBOL_COPY(dSemanticSnapshotCacheCapacity,
            gSemanticPendingSnapshotCacheCapacity);
    SEMANTIC_SYMBOL_COPY(dSemanticFpPolynomial,
            gSemanticPendingFpPolynomial);
    SEMANTIC_SYMBOL_COPY(dSemanticOperationField,
            gSemanticPendingOperationField);
    SEMANTIC_SYMBOL_COPY(dSemanticKeyField, gSemanticPendingKeyField);
    SEMANTIC_SYMBOL_COPY(dSemanticValueField, gSemanticPendingValueField);
    SEMANTIC_SYMBOL_COPY(dSemanticReadString, gSemanticPendingReadString);
    SEMANTIC_SYMBOL_COPY(dSemanticWriteString, gSemanticPendingWriteString);
    SEMANTIC_SYMBOL_COPY(dSemanticPermutationMap, gSemanticPermutationMap);
    SEMANTIC_SYMBOL_COPY(dSemanticModelStrings, gSemanticModelStrings);
    SEMANTIC_SYMBOL_COPY(dSemanticModelTypes, gSemanticModelTypes);
    SEMANTIC_SYMBOL_COPY(dSemanticStringIds, gSemanticStringIds);
    SEMANTIC_SYMBOL_COPY(dSemanticStringTokens, gSemanticStringTokens);
    SEMANTIC_SYMBOL_COPY(dSemanticStringOffsets, gSemanticStringOffsets);
    SEMANTIC_SYMBOL_COPY(dSemanticStringChars, gSemanticStringChars);
    SEMANTIC_SYMBOL_COPY(dSemanticInvariantOrdinals,
            gSemanticInvariantOrdinals);
    SEMANTIC_SYMBOL_COPY(dSemanticVisitedKeyPages,
            gSemanticVisitedKeyPages);
    SEMANTIC_SYMBOL_COPY(dSemanticVisitedDigestPages,
            gSemanticVisitedDigestPages);
    SEMANTIC_SYMBOL_COPY(dSemanticVisitedIdPages,
            gSemanticVisitedIdPages);
    SEMANTIC_SYMBOL_COPY(dSemanticNextStableId, gSemanticNextStableId);
    SEMANTIC_SYMBOL_COPY(dSemanticSnapshotCacheKeys,
            gSemanticSnapshotCacheKeys);
    SEMANTIC_SYMBOL_COPY(dSemanticSnapshotCacheDigests,
            gSemanticSnapshotCacheDigests);
    SEMANTIC_SYMBOL_COPY(dSemanticSnapshotCacheValues,
            gSemanticSnapshotCacheValues);
    SEMANTIC_SYMBOL_COPY(dSemanticEnabled, enabled);
#undef SEMANTIC_SYMBOL_COPY
    return error;
}

static void freeGenericResidentGpu() {
    gGenerationLayout = 0;
    gGenerationAdjacentSources = false;
    gSizeGenerationByCapacity = false;
    gPeakWordsPerSource = 0;
    gPeakAcceptedPerSource = 0;
    freeSemanticRuntime();
    freeGpuSegmentedResources();
    freeGenericResidentProgram();
    if (gGenericHeap) cudaFree(gGenericHeap);
    if (gGenericCompactHeap) cudaFree(gGenericCompactHeap);
    if (gGenericStateRoots) cudaFree(gGenericStateRoots);
    if (gGenericNextStateRoots) cudaFree(gGenericNextStateRoots);
    if (gGenericCompactSizes) cudaFree(gGenericCompactSizes);
    if (gGenericCompactOffsets) cudaFree(gGenericCompactOffsets);
    if (gGenericCurrent) cudaFree(gGenericCurrent);
    if (gGenericNext) cudaFree(gGenericNext);
    if (gGenericVisited) cudaFree(gGenericVisited);
    if (gGenericCurrentSize) cudaFree(gGenericCurrentSize);
    if (gGenericNextSize) cudaFree(gGenericNextSize);
    if (gGenericStateCount) cudaFree(gGenericStateCount);
    if (gGenericOverflow) cudaFree(gGenericOverflow);
    if (gGenericStatus) cudaFree(gGenericStatus);
    if (gGenericHeapTop) cudaFree(gGenericHeapTop);
    if (gGenericCompactHeapTop) cudaFree(gGenericCompactHeapTop);
    if (gGenericGenerated) cudaFree(gGenericGenerated);
    gGenericHeap = NULL;
    gGenericCompactHeap = NULL;
    gGenericStateRoots = NULL;
    gGenericNextStateRoots = NULL;
    gGenericCompactSizes = NULL;
    gGenericCompactOffsets = NULL;
    gGenericCurrent = NULL;
    gGenericNext = NULL;
    gGenericVisited = NULL;
    gGenericCurrentSize = NULL;
    gGenericNextSize = NULL;
    gGenericStateCount = NULL;
    gGenericOverflow = NULL;
    gGenericStatus = NULL;
    gGenericHeapTop = NULL;
    gGenericCompactHeapTop = NULL;
    gGenericGenerated = NULL;
    gGenericMaxStates = 0;
    gGenericVarCount = 0;
    gGenericHeapWords = 0;
    gGenericBaseHeapWords = 0;
    gGenericHashCapacity = 0;
    gGenericHostCurrentSize = 0;
    gGenericDepth = 0;
    gGenericPeakHeapWords = 0;
    gGenericLayersSinceGc = 0;
    gGenericLastLayerAllocatedWords = 0;
    gGenericBatchStates = 32768;
    gGenericGcCount = 0ULL;
    gGenericGcSkippedCount = 0ULL;
    gGenericSegmented = false;
    gGenericHostFrontierSize = 0;
    gGenericSegmentSourceTop = 0;
    gGenericGpuSegmented = false;
    resetGenericTransferStats();
}


static bool genericResidentEnsureProgram(JNIEnv* env,
        jlongArray branchArray, jlongArray opArray, jlongArray exprProgramArray,
        jlongArray exprStartsArray, jlongArray exprLensArray, jlongArray constantHeapArray,
        int branchLen, int opLen, int exprProgramLen, int exprCount, int constantLen) {
    if (gGenericResidentProgramReady) {
        const bool sameShape = branchLen == gGenericResidentBranchWords
                && opLen == gGenericResidentOpWords
                && exprProgramLen == gGenericResidentExprProgramWords
                && exprCount == gGenericResidentExprCount
                && constantLen == gGenericResidentConstantWords;
        if (!sameShape && gGenericStatus) {
            const int status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
            cudaMemcpy(gGenericStatus, &status, sizeof(int), cudaMemcpyHostToDevice);
        }
        return sameShape;
    }

    jlong* hBranch = env->GetLongArrayElements(branchArray, NULL);
    jlong* hOp = env->GetLongArrayElements(opArray, NULL);
    jlong* hExprProgram = env->GetLongArrayElements(exprProgramArray, NULL);
    jlong* hExprStarts = env->GetLongArrayElements(exprStartsArray, NULL);
    jlong* hExprLens = env->GetLongArrayElements(exprLensArray, NULL);
    jlong* hConstant = env->GetLongArrayElements(constantHeapArray, NULL);
    cudaError_t err = cudaSuccess;
    if (hBranch == NULL || (opLen > 0 && hOp == NULL) || hExprProgram == NULL || hExprStarts == NULL
            || hExprLens == NULL || (constantLen > 0 && hConstant == NULL)) {
        err = cudaErrorMemoryAllocation;
    }
    if (err == cudaSuccess) err = cudaMalloc(&gGenericResidentBranch, (size_t) branchLen * sizeof(long long));
    if (err == cudaSuccess) err = cudaMalloc(&gGenericResidentOp, (size_t) (opLen == 0 ? 1 : opLen) * sizeof(long long));
    if (err == cudaSuccess) err = cudaMalloc(&gGenericResidentExprProgram, (size_t) exprProgramLen * sizeof(long long));
    if (err == cudaSuccess) err = cudaMalloc(&gGenericResidentExprStarts, (size_t) exprCount * sizeof(long long));
    if (err == cudaSuccess) err = cudaMalloc(&gGenericResidentExprLens, (size_t) exprCount * sizeof(long long));
    if (err == cudaSuccess) err = cudaMemcpy(gGenericResidentBranch, hBranch,
            (size_t) branchLen * sizeof(long long), cudaMemcpyHostToDevice);
    if (err == cudaSuccess && opLen > 0) err = cudaMemcpy(gGenericResidentOp, hOp,
            (size_t) opLen * sizeof(long long), cudaMemcpyHostToDevice);
    const void* uploadProgram = hExprProgram;
#ifdef TLC_RUST_IR
    std::vector<long long> plannedProgram;
    if (err == cudaSuccess && checkedOptionEnabled("TLC_GPU_RUST_IR") && gSemanticPendingEnabled) {
        plannedProgram.assign(hExprProgram, hExprProgram + exprProgramLen);
        size_t sites = 0;
        for (size_t i = 0; i < gSemanticPendingInvariantOrdinals.size(); ++i) {
            const int index = gSemanticPendingInvariantExprFirst + (int)i;
            if (index < 0 || index >= exprCount) continue;
            const long long start = hExprStarts[index];
            const unsigned len = (unsigned)hExprLens[index];
            if (start >= 0 && start <= exprProgramLen && len <= exprProgramLen - start) {
                sites += tlc_plan_pair_members(plannedProgram.data() + start, len);
            }
        }
        uploadProgram = plannedProgram.data();
        fprintf(stderr, "GPU Rust IR: %zu cached pair-membership sites\n", sites);
    }
#endif
    if (err == cudaSuccess) err = cudaMemcpy(gGenericResidentExprProgram, uploadProgram,
            (size_t) exprProgramLen * sizeof(long long), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(gGenericResidentExprStarts, hExprStarts,
            (size_t) exprCount * sizeof(long long), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(gGenericResidentExprLens, hExprLens,
            (size_t) exprCount * sizeof(long long), cudaMemcpyHostToDevice);
    if (err == cudaSuccess && constantLen > 0) err = cudaMemcpy(
            gGenericHeap + gGenericBaseHeapWords, hConstant,
            (size_t) constantLen * sizeof(long long), cudaMemcpyHostToDevice);

    const bool sourceScheduling = gSemanticPendingEnabled && !gGpuCaptureEdges
            && gSemanticViewMode == 0 && gSemanticPendingPermutationCount == 1
            && checkedOptionEnabled("TLC_GPU_CHECKED_SOURCE_SCHEDULING");
    if (gSemanticPendingEnabled && getenv("TLC_GPU_CHECKED_SOURCE_SCHEDULING") != nullptr) {
        fprintf(stderr, "GPU source scheduling: %s\n", sourceScheduling ? "enabled" : "disabled");
    }
    gGenericEnumParts = 1;
    int splitExpressions = 0;
    if (err == cudaSuccess && gGenericGpuSegmented) {
        const int firstInvariant = gSemanticPendingInvariantExprFirst;
        const int endInvariant = firstInvariant + (int) gSemanticPendingInvariantOrdinals.size();
        for (int i = 0; i < exprCount; ++i) {
            if ((i < firstInvariant || i >= endInvariant)
                    && (hExprLens[i] & GPU_TLA_ENUM_PARTITION)) ++splitExpressions;
        }
        if (splitExpressions && !sourceScheduling) gGenericEnumParts = 4;
        int projectedInvariants = 0;
        for (int i = 0; i < exprCount; ++i) {
            if (hExprLens[i] & GPU_TLA_INVARIANT_DEPENDENCIES) ++projectedInvariants;
        }
        const bool projection = projectedInvariants != 0;
        err = cudaMemcpyToSymbol(dInvariantDependencyProjection, &projection, sizeof(projection));
        if (getenv("TLC_GPU_NORMALIZED64_EVENTS") != NULL)
            fprintf(stderr, "INVARIANT_PLAN projected=%d\n", projectedInvariants);
        if (getenv("TLC_GPU_NORMALIZED64_EVENTS") != NULL)
            fprintf(stderr, "NEXT_PLAN splitDomains=%d partitions=%d\n", splitExpressions, gGenericEnumParts);
    }
    // Every flat branch starts with the same source roots and a fresh local
    // environment. The fixed work list describes disjoint branch and option
    // ranges. Option cursors remain private, including for dependent domains.
    if (err == cudaSuccess && gGenericGpuSegmented && !sourceScheduling && branchLen % 2 == 0
            && branchLen >= 4 && hBranch[0] != GPU_TLA_RELATION_PACKAGE_MAGIC) {
        constexpr int maxTasksPerSource = 32;
        GpuNextTask tasks[maxTasksPerSource];
        int taskCount = 0;
        int splitBranches = 0;
        bool tableFits = true;
        for (int branch = 0; branch < branchLen / 2; ++branch) {
            const auto opStart = hBranch[2 * branch];
            const auto opCount = hBranch[2 * branch + 1];
            if (opStart < 0 || opStart > opLen / 3 || opCount < 0
                    || opCount > opLen / 3 - opStart) {
                taskCount = 0;
                break;
            }
            int stride = 1;
            if (opCount > 0) {
                const auto op = hOp[3 * opStart];
                const auto expr = hOp[3 * opStart + 2];
                if ((op == GPU_TLA_SUCC_ENUM || op == GPU_TLA_SUCC_ENUM_LOCAL
                        || op == GPU_TLA_SUCC_ENUM_NESTED || op == GPU_TLA_SUCC_ENUM_LOCAL_NESTED)
                        && expr >= 0 && expr < exprCount
                        && (hExprLens[expr] & GPU_TLA_ENUM_PARTITION)) {
                    stride = gGenericEnumParts;
                }
            }
            if (stride > 1) ++splitBranches;
            if (taskCount + stride > maxTasksPerSource) tableFits = false;
            if (!tableFits) continue;
            for (int option = 0; option < stride; ++option) {
                tasks[taskCount++] = {branch, option, stride};
            }
        }
        if (!tableFits) taskCount = 0;
        const int branches = branchLen / 2;
        gGenerationAdjacentSources = !taskCount && gGenericEnumParts > 1
                && (gGenerationLayout == 1 || (gGenerationLayout == 2
                        && splitBranches > 0 && splitBranches < branches - splitBranches));
        if (getenv("TLC_GPU_NORMALIZED64_EVENTS") != nullptr)
            fprintf(stderr, "NEXT_LAYOUT branches=%d split=%d taskTable=%d adjacentSources=%d\n",
                    branches, splitBranches, taskCount, gGenerationAdjacentSources);
        if (taskCount > 0) {
            err = cudaMalloc(&gGenericNextTasks, taskCount * sizeof(GpuNextTask));
            if (err == cudaSuccess) err = cudaMemcpy(gGenericNextTasks, tasks,
                    taskCount * sizeof(GpuNextTask), cudaMemcpyHostToDevice);
            if (err == cudaSuccess) gGenericNextTaskCount = taskCount;
        }
        if (getenv("TLC_GPU_NORMALIZED64_EVENTS") != nullptr)
            fprintf(stderr, "NEXT_TASK_PLAN branches=%d tasksPerSource=%d\n",
                    branchLen / 2, gGenericNextTaskCount);
    }
    if (hBranch) env->ReleaseLongArrayElements(branchArray, hBranch, JNI_ABORT);
    if (hOp) env->ReleaseLongArrayElements(opArray, hOp, JNI_ABORT);
    if (hExprProgram) gGenericHasCalls = gpuTlaProgramHasCalls(reinterpret_cast<const long long*>(hExprProgram), exprProgramLen);
    if (hExprProgram) env->ReleaseLongArrayElements(exprProgramArray, hExprProgram, JNI_ABORT);
    if (hExprStarts) env->ReleaseLongArrayElements(exprStartsArray, hExprStarts, JNI_ABORT);
    if (hExprLens) env->ReleaseLongArrayElements(exprLensArray, hExprLens, JNI_ABORT);
    if (hConstant) env->ReleaseLongArrayElements(constantHeapArray, hConstant, JNI_ABORT);

    if (err != cudaSuccess) {
        freeGenericResidentProgram();
        if (gGenericStatus) {
            const int status = 1000 + (int) err;
            cudaMemcpy(gGenericStatus, &status, sizeof(int), cudaMemcpyHostToDevice);
        }
        char message[256];
        snprintf(message, sizeof(message), "generic GPU resident IR upload failed: %s",
                cudaGetErrorString(err));
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, message);
        return false;
    }

    gGenericResidentBranchWords = branchLen;
    gGenericResidentOpWords = opLen;
    gGenericResidentExprProgramWords = exprProgramLen;
    gGenericResidentExprCount = exprCount;
    gGenericResidentConstantWords = constantLen;
    // Segmented recursive launches own one frame slice per lane. Keep the
    // smaller arena for other execution paths and pair this bound with the
    // generation launch limit below (128 threads x 128 blocks).
    if (gGenericHasCalls && !gpuTlaEnsureCallScratch(env,
            gGenericGpuSegmented ? 16384U : 1024U)) return false;
    gGenericResidentProgramReady = true;
    const int fixedPrefixWords = gGenericBaseHeapWords + constantLen;
    cudaMemcpy(gGenericHeapTop, &fixedPrefixWords, sizeof(int), cudaMemcpyHostToDevice);
    return true;
}

__device__ __forceinline__ unsigned long long genericFingerprintKey(long fp) {
    unsigned long long key = ((unsigned long long) fp) ^ 0x9e3779b97f4a7c15ULL;
    return key == 0ULL ? 1ULL : key;
}

__device__ int genericFindFingerprint(const unsigned long long* table,
        int capacity, long fp) {
    const unsigned long long key = genericFingerprintKey(fp);
    const unsigned long long slotHash = gpuTlaMix64(key);
    for (int probe = 0; probe < capacity; probe++) {
        const int slot = (int) ((slotHash + (unsigned long long) probe)
                & (unsigned long long) (capacity - 1));
        const unsigned long long old = table[slot];
        if (old == key) return slot;
        if (old == 0ULL) return -1;
    }
    return -1;
}

__device__ int genericFindOrInsertFingerprint(unsigned long long* table,
        int capacity, long fp, int* overflow, bool* inserted) {
    const unsigned long long key = genericFingerprintKey(fp);
    unsigned long long slotHash = gpuTlaMix64(key);
    *inserted = false;
    for (int probe = 0; probe < capacity; probe++) {
        const int slot = (int) ((slotHash + (unsigned long long) probe) & (unsigned long long) (capacity - 1));
        const unsigned long long old = atomicCAS(table + slot, 0ULL, key);
        if (old == 0ULL) {
            *inserted = true;
            return slot;
        }
        if (old == key) return slot;
    }
    atomicExch(overflow, 1);
    return -1;
}

__device__ bool genericInsertFingerprint(unsigned long long* table,
        int capacity, long fp, int* overflow) {
    bool inserted = false;
    return genericFindOrInsertFingerprint(table, capacity, fp, overflow,
            &inserted) >= 0 && inserted;
}

__device__ __forceinline__ unsigned long long* semanticVisitedKeySlot(
        int slot) {
    return dSemanticVisitedKeyPages[slot >> dSemanticPageShift]
            + (slot & dSemanticPageMask);
}

__device__ __forceinline__ int* semanticVisitedIdSlot(int slot) {
    return dSemanticVisitedIdPages[slot >> dSemanticPageShift]
            + (slot & dSemanticPageMask);
}

__device__ __forceinline__ unsigned long long* semanticVisitedDigestSlot(int slot) {
    return dSemanticVisitedDigestPages[slot >> dSemanticPageShift]
            + (slot & dSemanticPageMask);
}

// ID 0 is empty, -1 is reserved, and a positive ID publishes both keys.
// A reserved slot is retried at the outer loop so the publishing lane can
// finish its branch before any contender retries, including on pre-Volta GPUs.
template<bool HasDigest>
__device__ int semanticFindFingerprintLayout(long fp, unsigned long long digest) {
    const unsigned long long key = (unsigned long long) fp;
    const unsigned long long hash = gpuTlaMix64(key);
    int probe = 0;
    int result = -1;
    bool done = false;
    while (!done && probe < dSemanticVisitedCapacity) {
        const int slot = (int) ((hash + (unsigned long long) probe)
                & (unsigned long long) (dSemanticVisitedCapacity - 1));
        int* idSlot = semanticVisitedIdSlot(slot);
        const int id = dResumableVisitedProbe
                ? cuda::atomic_ref<int, cuda::thread_scope_device>(*idSlot).load(cuda::memory_order_acquire)
                : atomicAdd(idSlot, 0);
        if (id == 0) done = true;
        else if (id > 0) {
            if (atomicAdd(semanticVisitedKeySlot(slot), 0ULL) == key
                    && (!HasDigest || atomicAdd(semanticVisitedDigestSlot(slot), 0ULL) == digest)) {
                result = id;
                done = true;
            } else probe++;
        }
    }
    return result;
}

template<bool HasDigest>
__device__ int semanticFindOrInsertFingerprintLayout(long fp, unsigned long long digest,
        int* overflow, bool* inserted) {
    const unsigned long long key = (unsigned long long) fp;
    const unsigned long long hash = gpuTlaMix64(key);
    *inserted = false;
    int probe = 0;
    int result = -1;
    bool done = false;
    while (!done && probe < dSemanticVisitedCapacity) {
        const int slot = (int) ((hash + (unsigned long long) probe)
                & (unsigned long long) (dSemanticVisitedCapacity - 1));
        int* idSlot = semanticVisitedIdSlot(slot);
#ifdef TLC_VISITED_DIAGNOSTICS
        atomicAdd(&dVisitedProbeCounters.probes, 1ULL);
        atomicAdd(&dVisitedProbeCounters.cas, 1ULL);
#endif
        const int id = atomicCAS(idSlot, 0, -1);
        if (id == 0) {
            result = atomicAdd(dSemanticNextStableId, 1) + 1;
            atomicExch(semanticVisitedKeySlot(slot), key);
            if (HasDigest) atomicExch(semanticVisitedDigestSlot(slot), digest);
            if (dResumableVisitedProbe) {
                cuda::atomic_ref<int, cuda::thread_scope_device>(*idSlot)
                        .store(result, cuda::memory_order_release);
            } else {
                __threadfence();
                atomicExch(idSlot, result);
            }
            *inserted = true;
            done = true;
        } else if (id > 0) {
            if (atomicAdd(semanticVisitedKeySlot(slot), 0ULL) == key
                    && (!HasDigest || atomicAdd(semanticVisitedDigestSlot(slot), 0ULL) == digest)) {
                result = id;
                done = true;
            } else probe++;
        }
    }
    if (result < 0) atomicExch(overflow, 1);
    return result;
}

// These identities have a zero digest. The slot ID publishes the immutable key.
template<bool Insert>
__device__ int semanticResumeSingleFingerprintProbe(unsigned long long key, unsigned long long hash,
        int& probe, int* overflow, bool* inserted) {
    int result = -1;
    bool done = false;
    bool tryRememberedSlot = Insert;
#ifdef TLC_VISITED_DIAGNOSTICS
    bool contended = false;
    const int firstProbe = probe;
    unsigned long long probes = 0, cas = 0;
#endif
    while (!done && probe < dSemanticVisitedCapacity) {
        const int slot = (int)((hash + (unsigned long long)probe)
                & (unsigned long long)(dSemanticVisitedCapacity - 1));
        cuda::atomic_ref<int, cuda::thread_scope_device> idSlot(*semanticVisitedIdSlot(slot));
#ifdef TLC_VISITED_DIAGNOSTICS
        ++probes;
#endif
        int id = tryRememberedSlot ? 0 : idSlot.load(cuda::memory_order_acquire);
        tryRememberedSlot = false;
        if (id > 0) {
            cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> keySlot(
                    *semanticVisitedKeySlot(slot));
            if (keySlot.load(cuda::memory_order_relaxed) == key) {
                result = id;
                done = true;
            } else {
                ++probe;
            }
        } else if (id == 0) {
            if constexpr (!Insert) {
                // Keep the empty slot available while the invariant runs.
                done = true;
            } else {
#ifdef TLC_VISITED_DIAGNOSTICS
                ++cas;
#endif
                if (idSlot.compare_exchange_strong(id, -1,
                        cuda::memory_order_relaxed, cuda::memory_order_relaxed)) {
                    result = atomicAdd(dSemanticNextStableId, 1) + 1;
                    atomicExch(semanticVisitedKeySlot(slot), key);
                    if (dSemanticIdentityMode == 1 && !dLegacy64KeyOnly) {
                        atomicExch(semanticVisitedDigestSlot(slot), 0ULL);
                    }
                    idSlot.store(result, cuda::memory_order_release);
                    *inserted = true;
                    done = true;
                } else {
#ifdef TLC_VISITED_DIAGNOSTICS
                    contended = true;
#endif
                    // Re-read with acquire before comparing a winner's key.
                }
            }
        }
        // The reserving lane publishes before contenders retry the loop.
    }
#ifdef TLC_VISITED_DIAGNOSTICS
    atomicAdd(&dVisitedProbeCounters.probes, probes);
    atomicAdd(&dVisitedProbeCounters.searches, 1ULL);
    atomicMax(&dVisitedProbeCounters.maxProbe, (unsigned long long)firstProbe + probes);
    if (cas) atomicAdd(&dVisitedProbeCounters.cas, cas);
#endif
    if constexpr (Insert) {
        if (result < 0) atomicExch(overflow, 1);
#ifdef TLC_VISITED_DIAGNOSTICS
        if (contended) atomicAdd(&dVisitedProbeCounters.resumed, 1ULL);
        if (probe != firstProbe) atomicAdd(&dVisitedProbeCounters.resumedPastSlot, 1ULL);
#endif
    }
    return result;
}

__device__ int semanticFindFingerprint(long fp, unsigned long long digest) {
    if (semanticIdentitySingleKey(dSemanticIdentityMode) || dLegacy64KeyOnly) {
        if (digest != 0ULL) return -1;
        return semanticFindFingerprintLayout<false>(fp, digest);
    }
    return semanticFindFingerprintLayout<true>(fp, digest);
}

__device__ int semanticFindOrInsertFingerprint(long fp, unsigned long long digest,
        int* overflow, bool* inserted) {
    if (semanticIdentitySingleKey(dSemanticIdentityMode) || dLegacy64KeyOnly) {
        if (digest != 0ULL) {
            *inserted = false;
            atomicExch(overflow, 1);
            return -1;
        }
        return semanticFindOrInsertFingerprintLayout<false>(fp, digest, overflow, inserted);
    }
    return semanticFindOrInsertFingerprintLayout<true>(fp, digest, overflow, inserted);
}

// Keep VIEW evaluation out of the full-state evaluator's stack frame. A
// projection streams the exact TupleValue/function encoding, without a tuple
// allocation. Symmetry is selected on all variables before applying the view.
__device__ __noinline__ bool semanticViewFingerprint(const long long* heap,
        const long long* roots, int varCount, unsigned long long* fp,
        unsigned long long* digest) {
    if (varCount <= 0 || varCount > 128) return false;
    int best = 0;
    for (int p = 1; p < dSemanticPermutationCount; p++) {
        int cmp = 0;
        for (int v = 0; v < varCount; v++) {
            if (!semanticCompare(semanticHeapRef(heap, (int) roots[v], p),
                    semanticHeapRef(heap, (int) roots[v], best), 0, &cmp)) return false;
            if (cmp != 0) break;
        }
        if (cmp < 0) best = p;
    }
    GpuSemanticFingerprintPair pair = {dSemanticFpPolynomial, 0xcbf29ce484222325ULL};
    if (dSemanticViewMode == 1 || dSemanticViewMode == 2) {
        if (dSemanticViewMode == 2) {
            pair.byte(9U); // TupleValue is fingerprinted as a function.
            pair.integer(dSemanticViewCount);
        }
        for (int i = 0; i < dSemanticViewCount; i++) {
            const int v = dSemanticViewVariables[i];
            if (v < 0 || v >= varCount) return false;
            if (dSemanticViewMode == 2) {
                pair.byte(1U);
                pair.integer(i + 1);
            }
            if (!fingerprintPair(semanticHeapRef(heap, (int) roots[v], best), &pair)) return false;
        }
    } else if (dSemanticViewMode == 3) {
        // General expressions are currently admitted only without symmetry;
        // applying a permutation after evaluation would be incorrect in general.
        if (dSemanticPermutationCount != 1) return false;
        long long locals[64];
        for (int i = 0; i < 64; i++) locals[i] = -1LL;
        long long offset = -1LL, boolean = 0LL;
        // The VIEW loader only admits ordinary state opcodes.
        const int status = gpuTlaEvalIrDevice<false>(dSemanticViewProgram,
                dSemanticViewProgramWords, const_cast<long long*>(heap), roots,
                roots, varCount, locals, 64, &boolean, &offset, NULL,
                dSemanticViewHeapTop, dSemanticViewHeapWords);
        if (status != GPU_TLA_IR_STATUS_OK) return false;
        if (offset >= 0) {
            if (!fingerprintPair(semanticHeapRef(heap, (int) offset, 0), &pair)) return false;
        } else {
            pair.byte(0U);
            pair.byte(boolean ? 't' : 'f');
        }
    } else return false;
    *fp = pair.fp;
    if (digest != NULL) *digest = pair.digest;
    return true;
}

__device__ __noinline__ bool semanticViewFingerprint32(const long long* heap,
        const int* roots, int varCount, unsigned long long* fp,
        unsigned long long* digest) {
    if (varCount <= 0 || varCount > 128) return false;
    long long expanded[128];
    for (int i = 0; i < varCount; i++) expanded[i] = roots[i];
    return semanticViewFingerprint(heap, expanded, varCount, fp, digest);
}

// normalized64 v1: typed, length-delimited 64-bit words (wire order little endian).
// Sorting/deduplication uses semantic values, never child hashes or storage addresses.
struct GpuNormalized64 {
    unsigned long long hash = 0x6a09e667f3bcc909ULL;
    unsigned long long words = 0;
    __device__ static unsigned long long mix(unsigned long long x) {
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }
    __device__ bool word(unsigned long long value) {
        if (words == ~0ULL) return false;
        unsigned long long x = hash ^ mix(value + 0x9e3779b97f4a7c15ULL);
        hash = ((x << 27) | (x >> 37)) * 0x3c79ac492ba7b653ULL
                + 0x1c69b3f74ac4ae35ULL;
        ++words;
        return true;
    }
    __device__ bool string(unsigned long long id) {
        const int index = semanticStringIndex(id);
        if (index < 0) return false;
        const int begin = dSemanticStringOffsets[index];
        const int end = dSemanticStringOffsets[index + 1];
        if (begin < 0 || end < begin || !word(3) || !word((unsigned int)(end - begin))) return false;
        for (int i = begin; i < end; ++i)
            if (!word(dSemanticStringChars[i])) return false;
        return true;
    }
    __device__ unsigned long long finish() const { return mix(hash ^ mix(words)); }
};

__device__ bool normalizedValue64(const GpuSemanticRef& value,
        GpuNormalized64* stream, int depth) {
    if (depth > 128 || !normalizedShape64(value)) return false;
    const int tag = semanticTag(value);
    switch (tag) {
    case GPU_TLA_TAG_BOOL: {
        const unsigned int boolean = gpuTlaAux(value.heap[value.offset]);
        return boolean <= 1 && stream->word(1) && stream->word(boolean);
    }
    case GPU_TLA_TAG_INT:
        return stream->word(2) && stream->word((unsigned int)semanticIntValue(value));
    case GPU_TLA_TAG_STRING:
        return stream->string(semanticStringId(value));
    case GPU_TLA_TAG_MODEL: {
        int index, type, token;
        unsigned long long id;
        return semanticModel(value, &index, &type, &id, &token)
                && stream->word(4) && stream->word((unsigned int)type) && stream->string(id);
    }
    case GPU_TLA_TAG_SET_ENUM:
    case GPU_TLA_TAG_INTERVAL: {
        int size;
        if (!semanticSetCardinality(value, depth + 1, &size)
                || !stream->word(5) || !stream->word((unsigned int)size)) return false;
        bool havePrevious = false;
        GpuSemanticRef previous = semanticIntRef(0);
        for (int i = 0; i < size; ++i) {
            GpuSemanticRef next;
            if (!semanticSetNext(value, havePrevious, previous, depth + 1, &next)
                    || !normalizedValue64(next, stream, depth + 1)) return false;
            previous = next;
            havePrevious = true;
        }
        return true;
    }
    case GPU_TLA_TAG_TUPLE:
    case GPU_TLA_TAG_RECORD:
    case GPU_TLA_TAG_FCN_RCD: {
        const int size = semanticArity(value);
        if (!stream->word(6) || !stream->word((unsigned int)size)) return false;
        bool havePrevious = false;
        GpuSemanticRef previous = semanticIntRef(0);
        int previousToken = 0;
        for (int i = 0; i < size; ++i) {
            GpuSemanticRef domain, child;
            // Validated interval endpoints make the helper's low + ordinal safe.
            // Duplicate domains still exhaust the strictly increasing cursor and fail.
            const bool selected = tag == GPU_TLA_TAG_RECORD
                    ? semanticRecordNext(value, havePrevious, previousToken, &previousToken, &domain, &child)
                    : semanticFunctionNext(value, i, havePrevious, previous, depth + 1, &domain, &child);
            if (!selected
                    || !normalizedValue64(domain, stream, depth + 1)
                    || !normalizedValue64(child, stream, depth + 1)) return false;
            previous = domain;
            havePrevious = true;
        }
        return true;
    }
    default: return false;
    }
}

#define TLC_SEGMENT_FINGERPRINT_ORDER_CACHE
#include "GPUCheckedFingerprintPresort.cuh"
#undef TLC_SEGMENT_FINGERPRINT_ORDER_CACHE

__device__ __forceinline__ bool fingerprintUsesPresort() {
    const bool presort = dFingerprintSortStride != 0;
    if (dFingerprintTraversalTrace) atomicAdd(&dFingerprintTraversalHits[presort], 1ULL);
    return presort;
}

template<typename Encoding>
__device__ __noinline__ bool fingerprintPresort(const GpuSemanticRef& value, Encoding encoding) {
    const size_t slot = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const auto failure = slot < (size_t) dFingerprintSortSlots
            ? presortFingerprintValue(value, encoding,
                    {dFingerprintSortWords + slot * dFingerprintSortStride, dFingerprintSortStride}, 0)
            : FP_TRAVERSAL_SLOT;
    if (failure != FP_TRAVERSAL_OK) atomicCAS(&dFingerprintTraversalError, 0, (int) failure);
    return failure == FP_TRAVERSAL_OK;
}

__device__ bool fingerprintSingle(const GpuSemanticRef& value, unsigned long long fp,
        unsigned long long* out, bool digest) {
    if (!fingerprintUsesPresort()) return semanticValueFingerprint(value, fp, 0, out, digest);
    if (!fingerprintPresort(value, PresortSingleEncoding{&fp, digest})) return false;
    *out = fp;
    return true;
}

__device__ bool fingerprintPair(const GpuSemanticRef& value, GpuSemanticFingerprintPair* pair) {
    return fingerprintUsesPresort() ? fingerprintPresort(value, PresortPairEncoding{pair})
            : semanticValueFingerprintPair(value, pair, 0);
}

__device__ bool fingerprintNormalized(const GpuSemanticRef& value, GpuNormalized64* stream) {
    return fingerprintUsesPresort() ? fingerprintPresort(value, PresortNormalizedEncoding{stream})
            : normalizedValue64(value, stream, 0);
}

template<typename Root>
__device__ bool normalizedState64(const long long* heap, const Root* roots,
        int varCount, unsigned long long* result) {
    if (!dSemanticEnabled || dSemanticPermutationCount != 1 || varCount <= 0 || varCount > 128) return false;
    GpuNormalized64 stream;
    if (!stream.word(0x4e4f524d36345354ULL) || !stream.word(1)
            || !stream.word((unsigned int)varCount)) return false;
    for (int i = 0; i < varCount; ++i) {
        if ((long long)roots[i] < 0 || (long long)roots[i] > 2147483647LL
                || !stream.word(0xf0) || !stream.word((unsigned int)i)
                || !fingerprintNormalized(semanticHeapRef(heap, (int)roots[i], 0), &stream)) return false;
    }
    *result = stream.finish();
    return true;
}

template<typename Root>
__device__ __noinline__ bool gpuTlaFiniteStateKey(const long long* heap, const Root* roots,
        int variables, unsigned long long* result) {
    const auto plan = dFiniteStateDictionary;
    if (plan.variables != variables) return false;
    unsigned long long code = 0;
    for (int v = 0; v < variables; ++v) {
        const int first = plan.starts[v], end = plan.starts[v + 1];
        const GpuTlaValueRef value{heap, (int) roots[v]};
        int entry = first;
        while (entry < end && !newLegacyEqual(value, {plan.heap, plan.roots[entry]})) ++entry;
        if (entry == end) {
            if (atomicCAS(&dFiniteStateDomainFailure.variable, -1, v) == -1) {
                for (int i = 0; i < variables; ++i) dFiniteStateDomainFailure.roots[i] = (int) roots[i];
                printf("GPU finite state domain violation variable=%d root=%lld header=%016llx\n",
                        v, (long long) roots[v], (unsigned long long) gpuTlaHeader(value));
            }
            return false;
        }
        code = code * (end - first) + (entry - first);
    }
    *result = gpuTlaMix64(code);
    return true;
}

template<typename Root>
__device__ __forceinline__ bool gpuTlaNewLegacyIdentityKey(const long long* heap, const Root* roots,
        int variables, unsigned long long* result) {
    if (dFiniteStateDictionary.heap != NULL) return gpuTlaFiniteStateKey(heap, roots, variables, result);
    *result = gpuTlaNewLegacyStateFingerprint(heap, roots, variables);
    return true;
}

template<bool HasView, bool HasCalls = false>
__device__ bool checkedStateFingerprint(const long long* heap,
        const long long* roots, int varCount, unsigned long long* fp,
        unsigned long long* digest) {
    *digest = 0ULL;
    if (dSemanticIdentityMode == 2) {
        if constexpr (HasView) return false;
        return normalizedState64(heap, roots, varCount, fp);
    }
    if (dSemanticIdentityMode == GPU_IDENTITY_NEW_LEGACY64) {
        if constexpr (HasView) return false;
        return gpuTlaNewLegacyIdentityKey(heap, roots, varCount, fp);
    }
    if (dSemanticIdentityMode == 1) {
        if constexpr (HasView) return false;
        *fp = gpuTlaStateFingerprint(heap, roots, varCount);
        return true;
    }
    if constexpr (HasView) return semanticViewFingerprint(heap, roots, varCount, fp, digest);
    if (dSemanticEnabled) {
        return semanticCanonicalFingerprint(heap, roots, varCount, fp, digest);
    }
    *fp = gpuTlaStateFingerprint(heap, roots, varCount);
    return true;
}

template<bool HasView, bool HasCalls = false>
__device__ bool checkedStateFingerprint32(const long long* heap,
        const int* roots, int varCount, unsigned long long* fp,
        unsigned long long* digest) {
    *digest = 0ULL;
    if (dSemanticIdentityMode == 2) {
        if constexpr (HasView) return false;
        return normalizedState64(heap, roots, varCount, fp);
    }
    if (dSemanticIdentityMode == GPU_IDENTITY_NEW_LEGACY64) {
        if constexpr (HasView) return false;
        return gpuTlaNewLegacyIdentityKey(heap, roots, varCount, fp);
    }
    if (dSemanticIdentityMode == 1) {
        if constexpr (HasView) return false;
        *fp = gpuTlaStateFingerprint32(heap, roots, varCount);
        return true;
    }
    if constexpr (HasView) return semanticViewFingerprint32(heap, roots, varCount, fp, digest);
    if (dSemanticEnabled) {
        return semanticCanonicalFingerprint32(heap, roots, varCount, fp, digest);
    }
    *fp = gpuTlaStateFingerprint32(heap, roots, varCount);
    return true;
}

__device__ int checkedFindFingerprint(
        const unsigned long long* table, int capacity, long fp, unsigned long long digest) {
    if (dSemanticEnabled) return semanticFindFingerprint(fp, digest);
    const int slot = genericFindFingerprint(table, capacity, fp);
    return slot < 0 ? -1 : slot + 1;
}

__device__ int checkedFindOrInsertFingerprint(unsigned long long* table,
        int capacity, long fp, unsigned long long digest, int* overflow, bool* inserted) {
    if (dSemanticEnabled) {
        return semanticFindOrInsertFingerprint(fp, digest, overflow, inserted);
    }
    const int slot = genericFindOrInsertFingerprint(table, capacity, fp,
            overflow, inserted);
    return slot < 0 ? -1 : slot + 1;
}
__global__ void gpuTlaFingerprintStateKernel(const long long* heap, const long long* roots,
        int varCount, unsigned long long* out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[0] = gpuTlaStateFingerprint(heap, roots, varCount);
    }
}

__global__ void gpuSemanticValidationFingerprintsKernel(const long long* heap,
        const long long* roots, int states, int vars,
        unsigned long long* output, int* status) {
    const int state = blockIdx.x * blockDim.x + threadIdx.x;
    if (state >= states) return;
    if (!semanticCanonicalFingerprint(heap, roots + (size_t) state * vars,
            vars, output + state)) atomicExch(status, 1);
}

__global__ void gpuSemanticValidationVisitedKernel(const unsigned long long* fingerprints,
        const unsigned long long* digests, int count, int* ids, int* overflow) {
    const int state = blockIdx.x * blockDim.x + threadIdx.x;
    if (state >= count) return;
    bool inserted = false;
    ids[state] = semanticFindOrInsertFingerprint((long) fingerprints[state],
            digests[state], overflow, &inserted);
}

template<bool HasCalls = false>
__global__ void gpuSemanticValidationIdentityKernel(const long long* heap,
        const long long* roots, int states, int vars, bool narrow,
        unsigned long long* output, int* status) {
    const int state = blockIdx.x * blockDim.x + threadIdx.x;
    if (state >= states) return;
    unsigned long long fp = 0, digest = 0;
    bool ok;
    if (narrow) {
        int roots32[128];
        for (int i = 0; i < vars; i++) roots32[i] = (int) roots[(size_t) state * vars + i];
        ok = checkedStateFingerprint32<false>(heap, roots32, vars, &fp, &digest);
    } else {
        ok = checkedStateFingerprint<false>(heap, roots + (size_t) state * vars,
                vars, &fp, &digest);
    }
    if (!ok) atomicExch(status, 1);
    output[2 * state] = fp;
    output[2 * state + 1] = digest;
}

template<bool HasCalls = false>
__global__ void gpuSemanticValidationViewKernel(const long long* heap,
        const long long* roots, int vars, unsigned long long* pair, int* status) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (!checkedStateFingerprint<true>(heap, roots, vars, pair, pair + 1)) *status = 1;
}

__global__ void gpuTlaDeduplicateFingerprintsKernel(const long long* fingerprints, int count,
        unsigned long long* table, int capacity, unsigned char* keep) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    unsigned long long key = ((unsigned long long) fingerprints[idx]) ^ 0x9e3779b97f4a7c15ULL;
    if (key == 0ULL) key = 1ULL;
    const unsigned long long start = gpuTlaMix64(key);
    keep[idx] = 0;
    for (int probe = 0; probe < capacity; probe++) {
        const int slot = (int) ((start + (unsigned long long) probe) & (unsigned long long) (capacity - 1));
        const unsigned long long old = atomicCAS(table + slot, 0ULL, key);
        if (old == 0ULL) {
            keep[idx] = 1;
            return;
        }
        if (old == key) return;
    }
}


template<bool HasView, bool HasCalls = false>
__global__ void genericResidentLoadInitialKernel(const long long* heap, const long long* roots, int varCount,
        int* stateRoots, int* current, unsigned long long* visited, int* currentSize,
        int* stateCount, int* overflow, int hashCapacity, int maxStates) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (varCount <= 0 || varCount > 128 || maxStates <= 0) {
        atomicExch(overflow, 1);
        return;
    }
    unsigned long long fp = 0ULL;
    unsigned long long digest = 0ULL;
    if (!checkedStateFingerprint<HasView, HasCalls>(heap, roots, varCount, &fp, &digest)) {
        atomicExch(overflow, 1);
        return;
    }
    bool inserted = false;
    if (checkedFindOrInsertFingerprint(visited, hashCapacity, (long) fp, digest,
            overflow, &inserted) < 0 || !inserted) return;
    for (int i = 0; i < varCount; i++) stateRoots[i] = (int) roots[i];
    current[0] = 0;
    *currentSize = 1;
    *stateCount = 1;
}

template<bool HasView, bool HasCalls = false>
__global__ void genericGpuAppendInitialKernel(const long long* heap, const int* roots,
        int stateCount, int varCount, unsigned long long* visited, int hashCapacity,
        int* acceptedIndices, int* acceptedCount, int* overflow) {
    const int state = blockIdx.x * blockDim.x + threadIdx.x;
    if (state >= stateCount) return;
    unsigned long long fp = 0ULL;
    unsigned long long digest = 0ULL;
    if (!checkedStateFingerprint32<HasView, HasCalls>(heap,
            roots + (size_t) state * varCount, varCount, &fp, &digest)) {
        atomicExch(overflow, 1);
        return;
    }
    bool inserted = false;
    if (checkedFindOrInsertFingerprint(visited, hashCapacity, (long) fp, digest,
            overflow, &inserted) < 0 || !inserted) return;
    const int accepted = atomicAdd(acceptedCount, 1);
    acceptedIndices[accepted] = state;
}

__global__ void genericResidentSnapshotRootsKernel(const int* stateRoots, const int* current,
        int count, int varCount, int* snapshotRoots) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = count * varCount;
    if (index >= total) return;
    const int state = index / varCount;
    const int var = index % varCount;
    const int stateIndex = current[state];
    snapshotRoots[index] = stateRoots[(size_t) stateIndex * varCount + var];
}

// Only the winner of the status CAS owns this witness. Host reads it after
// the whole compute stream completes and before the segment heap is reused.
struct CheckedPropertyWitness {
    int property, source, roots[128];
};
__device__ CheckedPropertyWitness dCheckedPropertyWitness;

__device__ __noinline__ void genericCheckedFailProperty(int* status, int kind,
        int property, int source, const long long* roots, int vars) {
    if (atomicCAS(status, GPU_TLA_SUCC_STATUS_OK, kind) != GPU_TLA_SUCC_STATUS_OK) return;
    dCheckedPropertyWitness.property = property;
    dCheckedPropertyWitness.source = source;
    for (int v = 0; v < vars; ++v) dCheckedPropertyWitness.roots[v] = (int)roots[v];
}

template<bool HasCalls = false>
__device__ bool genericCheckedEvaluateActionProperties(
        const long long* exprProgram, const long long* exprStarts,
        const long long* exprLens, long long* heap,
        const long long* currentRoots, const long long* nextRoots,
        int varCount, int* heapTop, int heapWords,
        GpuCheckedEdgeControl* edgeControl, int sourceOrdinal,
        int* statusOut) {
    if (edgeControl == NULL || edgeControl->actionPropertyExprCount <= 0) {
        return true;
    }
    long long localRoots[64];
    for (int i = 0; i < 64; i++) localRoots[i] = -1LL;
    for (int property = 0;
            property < edgeControl->actionPropertyExprCount; property++) {
        long long valueOffset = -1LL;
        long long boolOut = 0LL;
        const int expr = edgeControl->actionPropertyExprFirst + property;
        const int evalStatus = gpuTlaEvalExprRef<HasCalls>(exprProgram, exprStarts,
                exprLens, expr, heap, currentRoots, nextRoots, varCount,
                localRoots, 64, &valueOffset, &boolOut, heapTop, heapWords);
        if (evalStatus != GPU_TLA_IR_STATUS_OK) {
            gpuTlaPublishEvalStatus(statusOut, evalStatus);
            return false;
        }
        if (boolOut == 0LL) {
            genericCheckedFailProperty(statusOut, GPU_TLA_SUCC_STATUS_ACTION_PROPERTY_VIOLATED,
                    property, sourceOrdinal, nextRoots, varCount);
            return false;
        }
    }
    return true;
}

template<bool HasCalls = false>
__device__ bool genericCheckedEvaluateLivenessActions(
        const long long* exprProgram, const long long* exprStarts,
        const long long* exprLens, long long* heap,
        const long long* currentRoots, const long long* nextRoots,
        int varCount, int* heapTop, int heapWords,
        GpuCheckedEdgeControl* edgeControl, unsigned long long* labels,
        int* statusOut) {
    *labels = 0ULL;
    if (edgeControl == NULL || edgeControl->livenessActionExprCount <= 0) {
        return true;
    }
    if (edgeControl->livenessActionExprCount > 64) {
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK,
                GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
        return false;
    }
    long long localRoots[64];
    for (int i = 0; i < 64; i++) localRoots[i] = -1LL;
    for (int label = 0; label < edgeControl->livenessActionExprCount;
            label++) {
        long long valueOffset = -1LL;
        long long boolOut = 0LL;
        const int expr = edgeControl->livenessActionExprFirst + label;
        const int evalStatus = gpuTlaEvalExprRef<HasCalls>(exprProgram, exprStarts,
                exprLens, expr, heap, currentRoots, nextRoots, varCount,
                localRoots, 64, &valueOffset, &boolOut, heapTop, heapWords);
        if (evalStatus != GPU_TLA_IR_STATUS_OK) {
            gpuTlaPublishEvalStatus(statusOut, evalStatus);
            return false;
        }
        if (boolOut != 0LL) *labels |= 1ULL << label;
    }
    return true;
}

template<bool HasCalls = false>
__device__ bool genericCheckedEvaluateStateLabels(
        const long long* relationTable, int relationWords,
        const long long* opTable, int opWords,
        const long long* exprProgram, const long long* exprStarts,
        const long long* exprLens, long long* heap,
        const long long* roots, int varCount, int* heapTop, int heapWords,
        GpuCheckedEdgeControl* edgeControl, unsigned long long* labels,
        int* statusOut) {
    *labels = 0ULL;
    if (edgeControl == NULL || edgeControl->stateLabelCount <= 0) {
        return true;
    }
    if (edgeControl->stateLabelCount > 64
            || edgeControl->stateLabelKinds == NULL
            || edgeControl->stateLabelOperands == NULL) {
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK,
                GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
        return false;
    }
    long long localRoots[64];
    for (int i = 0; i < 64; i++) localRoots[i] = -1LL;
    for (int label = 0; label < edgeControl->stateLabelCount; label++) {
        const int kind = edgeControl->stateLabelKinds[label];
        const int operand = edgeControl->stateLabelOperands[label];
        bool value = false;
        if (kind == 0) {
            long long valueOffset = -1LL;
            long long boolOut = 0LL;
            const int evalStatus = gpuTlaEvalExprRef<HasCalls>(exprProgram,
                    exprStarts, exprLens, operand, heap, roots, roots,
                    varCount, localRoots, 64, &valueOffset, &boolOut,
                    heapTop, heapWords);
            if (evalStatus != GPU_TLA_IR_STATUS_OK) {
                gpuTlaPublishEvalStatus(statusOut, evalStatus);
                return false;
            }
            value = boolOut != 0LL;
        } else if (kind == 1 || kind == 2) {
            bool exists = false;
            const int relationStatus = gpuTlaRelationExistsNoNested<HasCalls>(
                    relationTable, relationWords, operand, opTable, opWords,
                    exprProgram, exprStarts, exprLens, heap, roots, varCount,
                    heapTop, heapWords, &exists);
            if (relationStatus != GPU_TLA_SUCC_STATUS_OK) {
                atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK,
                        relationStatus);
                return false;
            }
            value = kind == 1 ? exists : !exists;
        } else {
            atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK,
                    GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
            return false;
        }
        if (value) *labels |= 1ULL << label;
    }
    return true;
}

static const int GPU_SEMANTIC_SNAPSHOT_MAX_TRANSACTIONS = 8;
static const int GPU_SEMANTIC_SNAPSHOT_MAX_KEYS = 32;
static const int GPU_SEMANTIC_SNAPSHOT_MAX_OPERATIONS = 64;

__device__ __forceinline__ GpuSemanticRef semanticSnapshotValueRef(
        const long long* heap, int encoded) {
    return encoded < 0
            ? semanticModelRef(-encoded - 2, 0)
            : semanticHeapRef(heap, encoded, 0);
}

__device__ bool semanticSnapshotEqual(const GpuSemanticRef& left,
        const GpuSemanticRef& right) {
    int comparison = 0;
    return semanticCompare(left, right, 0, &comparison) && comparison == 0;
}

__device__ bool semanticSnapshotRecord(const long long* heap,
        int operationOffset, int* kind, int* keyOffset, int* valueOffset) {
    GpuTlaValueRef operation;
    operation.heap = heap;
    operation.offset = operationOffset;
    GpuTlaValueRef op, key, value;
    if (!gpuTlaRecordSelectByField(operation,
                (long long) dSemanticOperationField, &op)
            || !gpuTlaRecordSelectByField(operation,
                (long long) dSemanticKeyField, &key)
            || !gpuTlaRecordSelectByField(operation,
                (long long) dSemanticValueField, &value)
            || gpuTlaTag(gpuTlaHeader(op)) != GPU_TLA_TAG_STRING) {
        return false;
    }
    const unsigned long long name = (unsigned long long) op.heap[op.offset + 1];
    if (name == dSemanticReadString) *kind = 0;
    else if (name == dSemanticWriteString) *kind = 1;
    else return false;
    *keyOffset = key.offset;
    *valueOffset = value.offset;
    return true;
}

__device__ int semanticSnapshotKeyIndex(const long long* heap,
        const int* keys, int keyCount, int keyOffset) {
    const GpuSemanticRef candidate = semanticHeapRef(heap, keyOffset, 0);
    for (int key = 0; key < keyCount; key++) {
        if (semanticSnapshotEqual(candidate,
                semanticHeapRef(heap, keys[key], 0))) return key;
    }
    return -1;
}

__device__ bool semanticSnapshotStateEquals(const long long* heap,
        const int* left, const int* right, int keyCount) {
    for (int key = 0; key < keyCount; key++) {
        if (!semanticSnapshotEqual(
                semanticSnapshotValueRef(heap, left[key]),
                semanticSnapshotValueRef(heap, right[key]))) return false;
    }
    return true;
}

__device__ bool semanticSnapshotNextPermutation(int* order, int count) {
    int pivot = count - 2;
    while (pivot >= 0 && order[pivot] >= order[pivot + 1]) pivot--;
    if (pivot < 0) return false;
    int successor = count - 1;
    while (order[successor] <= order[pivot]) successor--;
    const int tmp = order[pivot];
    order[pivot] = order[successor];
    order[successor] = tmp;
    for (int left = pivot + 1, right = count - 1; left < right;
            left++, right--) {
        const int swap = order[left];
        order[left] = order[right];
        order[right] = swap;
    }
    return true;
}

// Returns 1 when SnapshotIsolation holds, 0 for an invariant violation,
// -1 for a malformed specialization input, and -2 when a documented bound
// is exceeded.  No function-set or execution value is materialized.
__device__ int semanticSnapshotIsolation(const long long* heap,
        const long long* roots, int varCount) {
    if (dSemanticOpsVariable < 0 || dSemanticOpsVariable >= varCount
            || dSemanticNoValModel < 0
            || dSemanticNoValModel >= dSemanticModelCount) return -1;
    const GpuSemanticRef ops = semanticHeapRef(heap,
            (int) roots[dSemanticOpsVariable], 0);
    if (semanticTag(ops) != GPU_TLA_TAG_FCN_RCD
            && semanticTag(ops) != GPU_TLA_TAG_TUPLE) return -1;
    const int rangeCount = semanticArity(ops);
    if (rangeCount > GPU_SEMANTIC_SNAPSHOT_MAX_TRANSACTIONS) return -2;

    int transactions[GPU_SEMANTIC_SNAPSHOT_MAX_TRANSACTIONS];
    int transactionCount = 0;
    for (int entry = 0; entry < rangeCount; entry++) {
        GpuSemanticRef domain, transaction;
        if (!semanticFunctionPair(ops, entry, 0, &domain, &transaction)
                || semanticTag(transaction) != GPU_TLA_TAG_TUPLE) return -1;
        bool duplicate = false;
        for (int prior = 0; prior < transactionCount; prior++) {
            if (semanticSnapshotEqual(transaction,
                    semanticHeapRef(heap, transactions[prior], 0))) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) transactions[transactionCount++] = transaction.offset;
    }

    int keys[GPU_SEMANTIC_SNAPSHOT_MAX_KEYS];
    int keyCount = 0;
    for (int transaction = 0; transaction < transactionCount; transaction++) {
        const GpuSemanticRef sequence = semanticHeapRef(heap,
                transactions[transaction], 0);
        const int operationCount = semanticArity(sequence);
        if (operationCount > GPU_SEMANTIC_SNAPSHOT_MAX_OPERATIONS) return -2;
        for (int operation = 0; operation < operationCount; operation++) {
            GpuSemanticRef domain, record;
            int kind = 0, key = -1, value = -1;
            if (!semanticFunctionPair(sequence, operation, 0, &domain, &record)
                    || !semanticSnapshotRecord(heap, record.offset,
                            &kind, &key, &value)) return -1;
            if (semanticSnapshotKeyIndex(heap, keys, keyCount, key) >= 0) continue;
            if (keyCount >= GPU_SEMANTIC_SNAPSHOT_MAX_KEYS) return -2;
            keys[keyCount++] = key;
        }
    }

    // Range(ops) is never empty for the specialized KVsnap state shape, but
    // preserving the mathematical empty-set case makes the kernel total.
    if (transactionCount == 0) return 1;
    int order[GPU_SEMANTIC_SNAPSHOT_MAX_TRANSACTIONS];
    for (int transaction = 0; transaction < transactionCount; transaction++) {
        order[transaction] = transaction;
    }
    const int noVal = -dSemanticNoValModel - 2;
    do {
        int current[GPU_SEMANTIC_SNAPSHOT_MAX_KEYS];
        int parents[GPU_SEMANTIC_SNAPSHOT_MAX_TRANSACTIONS
                * GPU_SEMANTIC_SNAPSHOT_MAX_KEYS];
        for (int key = 0; key < keyCount; key++) current[key] = noVal;
        for (int position = 0; position < transactionCount; position++) {
            const int transaction = order[position];
            int* parent = parents + transaction
                    * GPU_SEMANTIC_SNAPSHOT_MAX_KEYS;
            for (int key = 0; key < keyCount; key++) parent[key] = current[key];
            const GpuSemanticRef sequence = semanticHeapRef(heap,
                    transactions[transaction], 0);
            const int operationCount = semanticArity(sequence);
            for (int operation = 0; operation < operationCount; operation++) {
                GpuSemanticRef domain, record;
                int kind = 0, keyOffset = -1, valueOffset = -1;
                if (!semanticFunctionPair(sequence, operation, 0,
                            &domain, &record)
                        || !semanticSnapshotRecord(heap, record.offset,
                            &kind, &keyOffset, &valueOffset)) return -1;
                if (kind == 1) {
                    const int key = semanticSnapshotKeyIndex(heap, keys,
                            keyCount, keyOffset);
                    if (key < 0) return -1;
                    current[key] = valueOffset;
                }
            }
        }

        bool executionValid = true;
        for (int transaction = 0; transaction < transactionCount
                && executionValid; transaction++) {
            const int* parent = parents + transaction
                    * GPU_SEMANTIC_SNAPSHOT_MAX_KEYS;
            int parentFirst = transactionCount;
            for (int position = 0; position < transactionCount; position++) {
                const int candidateTransaction = order[position];
                if (semanticSnapshotStateEquals(heap, parent,
                        parents + candidateTransaction
                                * GPU_SEMANTIC_SNAPSHOT_MAX_KEYS,
                        keyCount)) {
                    parentFirst = position;
                    break;
                }
            }
            const GpuSemanticRef sequence = semanticHeapRef(heap,
                    transactions[transaction], 0);
            const int operationCount = semanticArity(sequence);
            bool transactionValid = false;
            for (int candidatePosition = 0;
                    candidatePosition < transactionCount
                            && !transactionValid; candidatePosition++) {
                const int candidateTransaction = order[candidatePosition];
                const int* candidate = parents + candidateTransaction
                        * GPU_SEMANTIC_SNAPSHOT_MAX_KEYS;
                int candidateFirst = candidatePosition;
                for (int earlier = 0; earlier < candidatePosition; earlier++) {
                    if (semanticSnapshotStateEquals(heap, candidate,
                            parents + order[earlier]
                                    * GPU_SEMANTIC_SNAPSHOT_MAX_KEYS,
                            keyCount)) {
                        candidateFirst = earlier;
                        break;
                    }
                }
                if (candidateFirst > parentFirst) continue;
                bool complete = true;
                bool noConflict = true;
                for (int operation = 0; operation < operationCount
                        && (complete || noConflict); operation++) {
                    GpuSemanticRef domain, record;
                    int kind = 0, keyOffset = -1, valueOffset = -1;
                    if (!semanticFunctionPair(sequence, operation, 0,
                                &domain, &record)
                            || !semanticSnapshotRecord(heap, record.offset,
                                &kind, &keyOffset, &valueOffset)) return -1;
                    const int key = semanticSnapshotKeyIndex(heap, keys,
                            keyCount, keyOffset);
                    if (key < 0) return -1;
                    if (kind == 0 && complete) {
                        bool readable = semanticSnapshotEqual(
                                semanticSnapshotValueRef(heap, candidate[key]),
                                semanticHeapRef(heap, valueOffset, 0));
                        for (int earlier = 0; earlier < operation && !readable;
                                earlier++) {
                            GpuSemanticRef earlierDomain, earlierRecord;
                            int earlierKind = 0, earlierKey = -1,
                                    earlierValue = -1;
                            if (!semanticFunctionPair(sequence, earlier, 0,
                                        &earlierDomain, &earlierRecord)
                                    || !semanticSnapshotRecord(heap,
                                        earlierRecord.offset, &earlierKind,
                                        &earlierKey, &earlierValue)) return -1;
                            readable = earlierKind == 1
                                    && semanticSnapshotEqual(
                                        semanticHeapRef(heap, earlierKey, 0),
                                        semanticHeapRef(heap, keyOffset, 0))
                                    && semanticSnapshotEqual(
                                        semanticHeapRef(heap, earlierValue, 0),
                                        semanticHeapRef(heap, valueOffset, 0));
                        }
                        complete = readable;
                    }
                    if (kind == 1 && noConflict) {
                        noConflict = semanticSnapshotEqual(
                                semanticSnapshotValueRef(heap, candidate[key]),
                                semanticSnapshotValueRef(heap, parent[key]));
                    }
                }
                transactionValid = complete && noConflict;
            }
            executionValid = transactionValid;
        }
        if (executionValid) return 1;
    } while (semanticSnapshotNextPermutation(order, transactionCount));
    return 0;
}

__device__ int semanticSnapshotIsolationCached(const long long* heap,
        const long long* roots, int varCount) {
    if (dSemanticSnapshotCacheCapacity <= 0
            || dSemanticSnapshotCacheKeys == NULL
            || dSemanticSnapshotCacheDigests == NULL
            || dSemanticSnapshotCacheValues == NULL) {
        return semanticSnapshotIsolation(heap, roots, varCount);
    }
    const GpuSemanticRef ops = semanticHeapRef(heap,
            (int) roots[dSemanticOpsVariable], 0);
    unsigned long long fp = dSemanticFpPolynomial;
    unsigned long long digest = 0xcbf29ce484222325ULL;
    if (!fingerprintSingle(ops, fp, &fp)
            || !fingerprintSingle(ops, digest, &digest, true)) return -1;
    const unsigned long long key = fp;
    const unsigned long long hash = gpuTlaMix64(key);
    for (int probe = 0; probe < dSemanticSnapshotCacheCapacity; probe++) {
        const int slot = (int) ((hash + (unsigned long long) probe)
                & (unsigned long long) (dSemanticSnapshotCacheCapacity - 1));
        // -3 reserves a cache entry. Contenders evaluate independently rather
        // than waiting for a publishing lane; only complete entries are read.
        const int old = atomicCAS(dSemanticSnapshotCacheValues + slot, 0, -3);
        if (old == 0) {
            atomicExch(dSemanticSnapshotCacheKeys + slot, key);
            atomicExch(dSemanticSnapshotCacheDigests + slot, digest);
            const int result = semanticSnapshotIsolation(heap, roots, varCount);
            __threadfence();
            atomicExch(dSemanticSnapshotCacheValues + slot,
                    result >= 0 ? (result == 0 ? 2 : 1) : result);
            return result;
        }
        if (old == -3) return semanticSnapshotIsolation(heap, roots, varCount);
        if (atomicAdd(dSemanticSnapshotCacheKeys + slot, 0ULL) == key
                && atomicAdd(dSemanticSnapshotCacheDigests + slot, 0ULL) == digest) {
            if (old < 0) return old;
            return old == 1 ? 1 : 0;
        }
    }
    return semanticSnapshotIsolation(heap, roots, varCount);
}

__device__ bool gpuTlaCooperativeSubset(const long long* program, const long long* heap,
        const long long* roots, unsigned int peers, long long* locals, long long* result,
        bool powersetMember) {
    const GpuTlaValueRef left{heap, (int) (program[0] == GPU_TLA_IR_LOAD_VAR
            ? roots[program[1]] : program[1])};
    const int rhs = powersetMember ? 2 : 6;
    const GpuTlaValueRef right{heap, (int) (program[rhs] == GPU_TLA_IR_LOAD_VAR
            ? roots[program[rhs + 1]] : program[rhs + 1])};
    if (powersetMember && gpuTlaPowersetBaseStatus(right) != GPU_TLA_IR_STATUS_OK) return false;
    const auto header = gpuTlaHeader(left);
    if (gpuTlaTag(header) != GPU_TLA_TAG_SET_ENUM) return false;
    const int lane = threadIdx.x % warpSize;
    const int rank = __popc(peers & ((1U << lane) - 1U));
    const int width = __popc(peers);
    const int arity = gpuTlaArity(header);
    bool subset = true;
    for (int i = rank; i < arity && subset; i += width)
        subset = gpuTlaMember(gpuTlaChild(left, i), right);
    *result = __all_sync(peers, subset);
#ifdef TLC_INVARIANT_DIAGNOSTICS
    if (powersetMember && rank == 0) {
        atomicAdd(&powersetLanes, (unsigned long long) width);
        atomicAdd(&powersetElements, (unsigned long long) arity);
    }
#endif
    if (!powersetMember && *result && arity > 0) {
        const int local = static_cast<unsigned long long>(program[3]) >> 32;
        locals[local] = gpuTlaChild(left, arity - 1).offset;
    }
    return true;
}

// Use the previously checked function when its domain and all other values
// are reference-identical. Offset comparisons are local to one immutable heap.
__device__ bool gpuTlaCheckFunctionUpdate(const long long* program, const long long* heap,
        const long long* currentRoots, const long long* nextRoots, long long* result) {
    for (int pc = 2; pc <= 4; pc += 2) {
        if (program[pc] == GPU_TLA_IR_LOAD_VAR
                && currentRoots[program[pc + 1]] != nextRoots[program[pc + 1]]) return false;
    }
    const GpuTlaValueRef before{heap, (int) currentRoots[program[1]]};
    const GpuTlaValueRef after{heap, (int) nextRoots[program[1]]};
    const long long header = gpuTlaHeader(before);
    if (header != gpuTlaHeader(after)) return false;
    const int count = gpuTlaArity(header);
    int firstValue = 0;
    if (gpuTlaTag(header) == GPU_TLA_TAG_FCN_RCD) {
        if (gpuTlaAux(header) == GPU_TLA_FCN_DOMAIN_INTERVAL) {
            if (gpuTlaPayload(before, 0) != gpuTlaPayload(after, 0)
                    || gpuTlaPayload(before, 1) != gpuTlaPayload(after, 1)) return false;
            firstValue = 2;
        } else if (gpuTlaAux(header) == GPU_TLA_FCN_DOMAIN_EXPLICIT) {
            for (int i = 0; i < count; ++i) {
                if (gpuTlaPayload(before, i) != gpuTlaPayload(after, i)) return false;
            }
            firstValue = count;
        } else {
            return false;
        }
    } else if (gpuTlaTag(header) != GPU_TLA_TAG_TUPLE) {
        return false;
    }
    int changed = -1;
    for (int i = firstValue; i < firstValue + count; ++i) {
        if (gpuTlaPayload(before, i) == gpuTlaPayload(after, i)) continue;
        if (changed >= 0) return false;
        changed = i;
    }
    if (changed < 0) {
        *result = 1;
        return true;
    }
    const GpuTlaValueRef range{heap, (int) (program[4] == GPU_TLA_IR_LOAD_VAR
            ? nextRoots[program[5]] : program[5])};
    const GpuTlaValueRef value{heap, (int) gpuTlaPayload(after, changed)};
    *result = program[6] == GPU_TLA_IR_FCN_POWERSET_MEMBER
            ? gpuTlaPowersetMember(value, range) : gpuTlaMember(value, range);
    return true;
}

template<bool HasCalls = false>
__device__ bool genericCheckedEvaluateSemanticInvariants(
        const long long* exprProgram, const long long* exprStarts,
        const long long* exprLens, long long* heap,
        const long long* currentRoots, const long long* nextRoots, int varCount, int sourceOrdinal,
        int* heapTop, int heapWords, GpuCheckedEdgeControl* edgeControl,
        int* statusOut, InvariantSourceMemo* sourceMemo) {
    if (!dSemanticEnabled) return true;
    long long localRoots[64];
    for (int i = 0; i < 64; i++) localRoots[i] = -1LL;
    for (int invariant = 0; invariant < dSemanticInvariantCount; ++invariant) {
        const int expression = dSemanticInvariantExprFirst + invariant;
        const auto descriptor = static_cast<unsigned long long>(exprLens[expression]);
        // The input frontier was published after successful GPU checks.
        // The compiler proves that these expressions read only the indicated
        // state roots and constants. Equal offsets here refer to the same
        // immutable objects in the current segment's heap.
        const bool powersetMember = (descriptor & GPU_TLA_INVARIANT_SUBSET) != 0
                && (descriptor & GPU_TLA_INVARIANT_NO_ALLOC) != 0;
        if (currentRoots != NULL && (descriptor & GPU_TLA_INVARIANT_DEPENDENCIES)
                && (powersetMember || !(descriptor & GPU_TLA_INVARIANT_SUBSET))) {
            unsigned int reads = (descriptor >> 42) & ((1U << 19) - 1U);
            while (reads != 0) {
                const int root = __ffs(reads) - 1;
                if (currentRoots[root] != nextRoots[root]) break;
                reads &= reads - 1;
            }
#ifdef TLC_INVARIANT_DIAGNOSTICS
            atomicAdd(&invariantReuseChecks, 1ULL);
            if (reads == 0) atomicAdd(&invariantReused, 1ULL);
#endif
            if (reads == 0) continue;
        }
        if (currentRoots != NULL && (descriptor & GPU_TLA_INVARIANT_FUNCTION_UPDATE)) {
            long long result;
            const bool checked = gpuTlaCheckFunctionUpdate(exprProgram + exprStarts[expression],
                    heap, currentRoots, nextRoots, &result);
#ifdef TLC_INVARIANT_DIAGNOSTICS
            atomicAdd(&invariantReuseChecks, 1ULL);
            if (checked) atomicAdd(&invariantReused, 1ULL);
#endif
            if (checked) {
                if (result) continue;
                genericCheckedFailProperty(statusOut, GPU_TLA_SUCC_STATUS_INVARIANT_VIOLATED,
                        dSemanticInvariantOrdinals[invariant], sourceOrdinal, nextRoots, varCount);
                return false;
            }
        }
#if __CUDA_ARCH__ >= 700
        const bool projected = (descriptor & GPU_TLA_INVARIANT_DEPENDENCIES) != 0;
        unsigned int peers = __activemask();
        if (projected) {
            peers = __match_any_sync(peers, invariant);
            unsigned int reads = (descriptor >> 42) & ((1U << 19) - 1U);
            while (reads && (peers & (peers - 1))) {
                const int root = __ffs(reads) - 1;
                reads &= reads - 1;
                peers = __match_any_sync(peers, static_cast<int>(nextRoots[root]));
            }
        }
        const int leader = __ffs(peers) - 1;
        bool evaluate = !projected || leader == threadIdx.x % warpSize;
#else
        const bool evaluate = true;
#endif
        long long valueOffset = -1LL;
        long long boolOut = 0LL;
        int evalStatus = GPU_TLA_IR_STATUS_OK;
        bool cooperative = false;
#if __CUDA_ARCH__ >= 700
        if (projected && (descriptor & GPU_TLA_INVARIANT_SUBSET)) {
            cooperative = gpuTlaCooperativeSubset(exprProgram + exprStarts[expression],
                    heap, nextRoots, peers, localRoots, &boolOut, powersetMember);
            // The original quantifier materializes interval members and
            // updates a local slot. Keep that behavior for each participant.
            if (!cooperative) evaluate = true;
        }
#endif
        if (evaluate && !cooperative) {
            const int lane = blockDim.x * blockIdx.x + threadIdx.x;
            const bool privateSlice = lane < dInvariantLanes
                    && !(descriptor & GPU_TLA_INVARIANT_NO_ALLOC);
            const int slice = privateSlice ? heapWords + lane * invariantSliceWords : 0;
            InvariantArena arena = {slice, privateSlice ? slice + invariantSliceWords : 0, heapTop};
            arena.sourceMemo = sourceMemo;
#ifdef TLC_INVARIANT_DIAGNOSTICS
            arena.ordinal = invariant;
            if (invariant < diagnosticOrdinals) atomicAdd(&invariantInvocations[invariant], 1ULL);
#endif
            evalStatus = gpuTlaEvalExprRef<HasCalls>(exprProgram, exprStarts,
                    exprLens, expression, heap, nextRoots, nextRoots, varCount,
                    localRoots, 64, &valueOffset, &boolOut,
                    privateSlice ? &arena.next : heapTop, privateSlice ? ~heapWords : heapWords);
        }
        if (evaluate) {
            if (evalStatus != GPU_TLA_IR_STATUS_OK) {
                gpuTlaPublishEvalStatus(statusOut, evalStatus);
            } else if (!boolOut) {
                genericCheckedFailProperty(statusOut, GPU_TLA_SUCC_STATUS_INVARIANT_VIOLATED,
                        dSemanticInvariantOrdinals[invariant], sourceOrdinal, nextRoots, varCount);
            }
        }
#if defined(TLC_INVARIANT_DIAGNOSTICS) && __CUDA_ARCH__ >= 700
        if (projected && leader == threadIdx.x % warpSize) {
            atomicAdd(&projectedCandidates, (unsigned long long) __popc(peers));
            atomicAdd(&projectedWaves, 1ULL);
            if (cooperative) atomicAdd(&cooperativeWaves, 1ULL);
        }
#endif
        const bool passed = evalStatus == GPU_TLA_IR_STATUS_OK && boolOut;
#if __CUDA_ARCH__ >= 700
        // The leader performs the check on its real candidate. On failure
        // it publishes that candidate before its peers leave this invariant.
        if (projected && (cooperative || !(descriptor & GPU_TLA_INVARIANT_SUBSET))) {
            if (!__shfl_sync(peers, static_cast<int>(passed), leader)) return false;
        } else
#endif
        if (!passed) return false;
    }
    if (dSemanticSnapshotOrdinal >= 0) {
        const int valid = semanticSnapshotIsolationCached(heap, nextRoots,
                varCount);
        if (valid < 0) {
            atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK,
                    valid == -2 ? GPU_TLA_SUCC_STATUS_VALUE_CAPACITY_EXCEEDED
                            : GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
            return false;
        }
        if (valid == 0) {
            genericCheckedFailProperty(statusOut, GPU_TLA_SUCC_STATUS_INVARIANT_VIOLATED,
                    dSemanticSnapshotOrdinal, sourceOrdinal, nextRoots, varCount);
            return false;
        }
    }
    return true;
}

// Only identical immutable roots in this invocation share a successful check.
// Includes variables omitted by VIEW. The current lane's edge is still staged.
template<bool HasCalls>
__device__ bool genericCheckedBatchInvariants(
        const long long* program, const long long* starts, const long long* lens,
        long long* heap, const long long* currentRoots, const long long* roots, int vars, int source,
        int* top, int words, GpuCheckedEdgeControl* edges, int* status,
        InvariantSourceMemo* sourceMemo) {
    if (!dSemanticInvariantCount && dSemanticSnapshotOrdinal < 0) return true;
    if (dInvariantDependencyProjection)
        return genericCheckedEvaluateSemanticInvariants<HasCalls>(program, starts, lens,
                heap, currentRoots, roots, vars, source, top, words, edges, status, sourceMemo);
#if __CUDA_ARCH__ >= 700
    unsigned peers = __activemask();
    // Each refinement keeps exactly the lanes which agree on all roots so far.
    for (int v = 0; v < vars && (peers & (peers - 1)); ++v)
        peers = __match_any_sync(peers, (int)roots[v]);
    const int leader = __ffs(peers) - 1;
    const int lane = threadIdx.x % warpSize;
    bool ok = true;
#ifdef TLC_INVARIANT_DIAGNOSTICS
    if (lane == leader) {
        atomicAdd(&checkedCandidateLanes, (unsigned long long)__popc(peers));
        atomicAdd(&checkedLeaders, 1ULL);
    }
#endif
    if (lane == leader)
        ok = genericCheckedEvaluateSemanticInvariants<HasCalls>(program, starts, lens,
                heap, NULL, roots, vars, source, top, words, edges, status, sourceMemo);
    return __shfl_sync(peers, (int)ok, leader) != 0;
#else
    return genericCheckedEvaluateSemanticInvariants<HasCalls>(program, starts, lens,
            heap, NULL, roots, vars, source, top, words, edges, status, sourceMemo);
#endif
}

template<bool HasView, bool HasCalls = false>
__device__ int genericCheckedStageExplicitEdge(
        const long long* relationTable, int relationWords,
        const long long* opTable, int opWords,
        const long long* exprProgram, const long long* exprStarts,
        const long long* exprLens, long long* heap,
        const long long* currentRoots, const long long* nextRoots,
        int varCount, int sourceOrdinal, int* heapTop, int heapWords,
        unsigned long long* visited, int hashCapacity, int* overflow,
        int* statusOut, GpuCheckedEdgeControl* edgeControl,
        bool* inserted, InvariantSourceMemo* sourceMemo) {
#ifdef TLC_VISITED_DIAGNOSTICS
    atomicAdd(&dVisitedProbeCounters.stagedEdges, 1ULL);
#endif
    if (edgeControl != NULL
            && sourceOrdinal < edgeControl->sourceCapacity) {
        atomicAdd(edgeControl->sourceSuccessorCounts + sourceOrdinal, 1);
    }
    if (!genericCheckedEvaluateActionProperties<HasCalls>(exprProgram, exprStarts,
            exprLens, heap, currentRoots, nextRoots, varCount, heapTop,
            heapWords, edgeControl, sourceOrdinal, statusOut)) {
        *inserted = false;
        return -1;
    }
    const bool resumeProbe = !HasView && dResumableVisitedProbe;
    unsigned long long targetFp = 0ULL;
    unsigned long long targetDigest = 0ULL;
    unsigned long long targetHash = 0ULL;
    int targetProbe = 0;
    int targetId = -1;
    if (resumeProbe) {
#ifdef TLC_VISITED_DIAGNOSTICS
        atomicAdd(&dVisitedProbeCounters.targetFingerprints, 1ULL);
#endif
        if (dSemanticIdentityMode == GPU_IDENTITY_NEW_LEGACY64) {
            if (!gpuTlaNewLegacyIdentityKey(heap, nextRoots, varCount, &targetFp)) {
                atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
                *inserted = false;
                return -1;
            }
        } else {
            targetFp = gpuTlaStateFingerprint(heap, nextRoots, varCount);
        }
        targetHash = gpuTlaMix64(targetFp);
        targetId = semanticResumeSingleFingerprintProbe<false>(targetFp, targetHash, targetProbe, overflow, inserted);
#ifdef TLC_VISITED_DIAGNOSTICS
        if (targetId > 0) atomicAdd(&dVisitedProbeCounters.earlyHits, 1ULL);
#endif
    }
    if (targetId < 0 && !genericCheckedBatchInvariants<HasCalls>(exprProgram, exprStarts, exprLens, heap,
            dPreviouslyCheckedInputs ? currentRoots : NULL,
            nextRoots, varCount, sourceOrdinal, heapTop, heapWords, edgeControl, statusOut, sourceMemo)) {
        *inserted = false;
        return -1;
    }

#ifdef TLC_VISITED_DIAGNOSTICS
    if (!resumeProbe) atomicAdd(&dVisitedProbeCounters.targetFingerprints, 1ULL);
#endif
    if (!resumeProbe && !checkedStateFingerprint<HasView, HasCalls>(
            heap, nextRoots, varCount, &targetFp, &targetDigest)) {
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK,
                GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
        *inserted = false;
        return -1;
    }
    unsigned long long actionLabels = 0ULL;
    if (!genericCheckedEvaluateLivenessActions<HasCalls>(exprProgram, exprStarts,
            exprLens, heap, currentRoots, nextRoots, varCount, heapTop,
            heapWords, edgeControl, &actionLabels, statusOut)) {
        *inserted = false;
        return -1;
    }
    if (edgeControl != NULL && edgeControl->sourceActionEnabled != NULL
            && edgeControl->livenessWeakFairMask != 0ULL
            && sourceOrdinal < edgeControl->sourceCapacity) {
        atomicOr(edgeControl->sourceActionEnabled + sourceOrdinal,
                actionLabels & edgeControl->livenessWeakFairMask);
    }
    int edge = -1;
    int sourceId = -1;
    if (edgeControl != NULL && edgeControl->captureEdges) {
        if (edgeControl->cachedSourceIds != NULL) {
            sourceId = edgeControl->cachedSourceIds[sourceOrdinal];
        } else {
#ifdef TLC_VISITED_DIAGNOSTICS
            atomicAdd(&dVisitedProbeCounters.sourceFingerprints, 1ULL);
#endif
            unsigned long long sourceFp = 0ULL;
            unsigned long long sourceDigest = 0ULL;
            if (!checkedStateFingerprint<HasView, HasCalls>(heap, currentRoots, varCount,
                    &sourceFp, &sourceDigest)) {
                atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK,
                        GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
                *inserted = false;
                return -1;
            }
            sourceId = checkedFindFingerprint(visited, hashCapacity,
                    (long) sourceFp, sourceDigest);
        }
        if (sourceId < 0) {
            atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK,
                    GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
            *inserted = false;
            return -1;
        }
        edge = atomicAdd(edgeControl->count, 1);
        if (edge >= edgeControl->capacity) {
            atomicCAS(edgeControl->failureSource, -1, sourceOrdinal);
            atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK,
                    GPU_TLA_SUCC_STATUS_EDGE_CAPACITY_EXCEEDED);
            *inserted = false;
            return -1;
        }
        if (!edgeControl->compactEdges) {
            for (int var = 0; var < varCount; var++) {
                edgeControl->roots[(size_t) edge * varCount + var]
                        = (int) nextRoots[var];
            }
        }
        long long* record = edgeControl->records
                + (size_t) edge * GPU_CHECKED_EDGE_RECORD_WORDS;
        record[0] = sourceOrdinal;
        record[1] = sourceId;
        record[2] = 0LL;
        record[3] = (long long) targetFp;
        // Compact targets obtain state labels from their source row by stable ID.
        record[4] = 0LL;
        record[5] = (long long) actionLabels;
    }

    if (resumeProbe) {
        *inserted = false;
        if (targetId < 0) {
            targetId = semanticResumeSingleFingerprintProbe<true>(
                    targetFp, targetHash, targetProbe, overflow, inserted);
        }
    } else {
        targetId = checkedFindOrInsertFingerprint(visited,
                hashCapacity, (long) targetFp, targetDigest, overflow, inserted);
    }
    if (targetId < 0) return -1;
    if (edge >= 0) {
        edgeControl->records[(size_t) edge * GPU_CHECKED_EDGE_RECORD_WORDS + 2]
                = targetId;
    }
    return targetId;
}

template<bool HasView, bool HasCalls = false>
__global__ void genericCheckedStageStutteringEdgesKernel(
        const long long* exprProgram, const long long* exprStarts,
        const long long* exprLens, long long* heap,
        const int* stateRoots, const int* current,
        int currentSize, unsigned long long* visited, int hashCapacity,
        int* heapTop, int heapWords, int* statusOut,
        GpuCheckedEdgeControl* edgeControl,
        const unsigned long long* sourceStateLabels,
        unsigned long long* sourceSelfActionMask,
        unsigned char* sourceSelfLoopPresence) {
    const int sourceOrdinal = blockIdx.x * blockDim.x + threadIdx.x;
    if (edgeControl == NULL || !edgeControl->captureStuttering
            || sourceOrdinal >= currentSize) return;
    const int stateIndex = current[sourceOrdinal];
    const int varCount = edgeControl->varCount;
    const int* roots = stateRoots + (size_t) stateIndex * varCount;
    long long currentRoots[128];
    for (int var = 0; var < varCount; var++) currentRoots[var] = roots[var];
    unsigned long long fp = 0ULL;
    unsigned long long digest = 0ULL;
    int stateId;
    if (edgeControl->cachedSourceIds != NULL) {
        fp = (unsigned long long) edgeControl->cachedSourceFingerprints[sourceOrdinal];
        stateId = edgeControl->cachedSourceIds[sourceOrdinal];
    } else {
        if (!checkedStateFingerprint32<HasView, HasCalls>(heap, roots, varCount, &fp, &digest)) {
            atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK,
                    GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
            return;
        }
        stateId = checkedFindFingerprint(visited, hashCapacity, (long) fp, digest);
    }
    if (stateId < 0) {
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK,
                GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
        return;
    }
    if (dSemanticEnabled && !genericCheckedEvaluateActionProperties<HasCalls>(exprProgram,
            exprStarts, exprLens, heap, currentRoots, currentRoots, varCount,
            heapTop, heapWords, edgeControl, sourceOrdinal, statusOut)) return;
    unsigned long long actionLabels = 0ULL;
    if (!genericCheckedEvaluateLivenessActions<HasCalls>(exprProgram, exprStarts,
            exprLens, heap, currentRoots, currentRoots, varCount, heapTop,
            heapWords, edgeControl, &actionLabels, statusOut)) return;
    if (edgeControl->compactEdges) {
        sourceSelfActionMask[sourceOrdinal] = actionLabels;
        sourceSelfLoopPresence[sourceOrdinal] = 1U;
        return;
    }
    const int edge = atomicAdd(edgeControl->count, 1);
    if (edge >= edgeControl->capacity) {
        atomicCAS(edgeControl->failureSource, -1, sourceOrdinal);
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK,
                GPU_TLA_SUCC_STATUS_EDGE_CAPACITY_EXCEEDED);
        return;
    }
    if (!edgeControl->compactEdges) {
        for (int var = 0; var < varCount; var++) {
            edgeControl->roots[(size_t) edge * varCount + var] = roots[var];
        }
    }
    long long* record = edgeControl->records
            + (size_t) edge * GPU_CHECKED_EDGE_RECORD_WORDS;
    record[0] = sourceOrdinal;
    record[1] = stateId;
    record[2] = stateId;
    record[3] = (long long) fp;
    record[4] = edgeControl->compactEdges
            ? (long long) sourceStateLabels[sourceOrdinal] : 1LL;
    record[5] = (long long) actionLabels;
}

template<bool HasView, bool HasCalls = false>
__global__ void genericCheckedCollectSourceMetadataKernel(
        const long long* relationTable, int relationWords,
        const long long* opTable, int opWords,
        const long long* exprProgram, const long long* exprStarts,
        const long long* exprLens, long long* heap,
        const int* stateRoots, const int* current, int currentSize,
        unsigned long long* visited, int hashCapacity, int* heapTop,
        int heapWords, int* statusOut, GpuCheckedEdgeControl* edgeControl,
        long long* sourceFingerprints, int* sourceIds,
        unsigned long long* sourceStateLabels,
        unsigned long long* sourceSelfActionMask,
        unsigned char* sourceSelfLoopPresence) {
    const int sourceOrdinal = blockIdx.x * blockDim.x + threadIdx.x;
    if (sourceOrdinal >= currentSize) return;
    // Later kernels in this stream reuse one canonical identity per source.
    if (sourceOrdinal == 0) {
        edgeControl->cachedSourceFingerprints = sourceFingerprints;
        edgeControl->cachedSourceIds = sourceIds;
    }
    sourceIds[sourceOrdinal] = -1;
    const int stateIndex = current[sourceOrdinal];
    const int* roots = stateRoots
            + (size_t) stateIndex * edgeControl->varCount;
    long long currentRoots[128];
    for (int var = 0; var < edgeControl->varCount; var++) {
        currentRoots[var] = roots[var];
    }
    unsigned long long fingerprint = 0ULL;
    unsigned long long digest = 0ULL;
    if (!checkedStateFingerprint32<HasView, HasCalls>(heap, roots, edgeControl->varCount,
            &fingerprint, &digest)) {
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK,
                GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
        return;
    }
    const int id = checkedFindFingerprint(visited, hashCapacity,
            (long) fingerprint, digest);
    if (id < 0) {
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK,
                GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
        return;
    }
    unsigned long long labels = 0ULL;
    if (!genericCheckedEvaluateStateLabels<HasCalls>(relationTable, relationWords,
            opTable, opWords, exprProgram, exprStarts, exprLens, heap,
            currentRoots, edgeControl->varCount, heapTop, heapWords,
            edgeControl, &labels, statusOut)) return;
    sourceFingerprints[sourceOrdinal] = (long long) fingerprint;
    sourceIds[sourceOrdinal] = id;
    sourceStateLabels[sourceOrdinal] = labels;
    sourceSelfActionMask[sourceOrdinal] = 0ULL;
    sourceSelfLoopPresence[sourceOrdinal] = 0U;
}

__global__ void genericCheckedDetectDeadlockKernel(int currentSize,
        int* statusOut, GpuCheckedEdgeControl* edgeControl) {
    const int sourceOrdinal = blockIdx.x * blockDim.x + threadIdx.x;
    if (edgeControl == NULL || !edgeControl->checkDeadlock
            || sourceOrdinal >= currentSize) return;
    if (edgeControl->sourceSuccessorCounts[sourceOrdinal] == 0) {
        atomicCAS(edgeControl->failureSource, -1, sourceOrdinal);
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK,
                GPU_TLA_SUCC_STATUS_DEADLOCK);
    }
}

__global__ void genericCheckedFinalizeLivenessLabelsKernel(
        GpuCheckedEdgeControl* edgeControl) {
    if (edgeControl == NULL || !edgeControl->captureEdges
            || edgeControl->livenessWeakFairMask == 0ULL) return;
    int count = *(edgeControl->count);
    if (count > edgeControl->capacity) count = edgeControl->capacity;
    const unsigned long long weakFair = edgeControl->livenessWeakFairMask;
    const int stride = blockDim.x * gridDim.x;
    for (int edge = blockIdx.x * blockDim.x + threadIdx.x;
            edge < count; edge += stride) {
        long long* record = edgeControl->records
                + (size_t) edge * GPU_CHECKED_EDGE_RECORD_WORDS;
        const int sourceOrdinal = (int) record[0];
        if (sourceOrdinal < 0
                || sourceOrdinal >= edgeControl->sourceCapacity) continue;
        const unsigned long long raw = (unsigned long long) record[5];
        const unsigned long long enabled =
                edgeControl->sourceActionEnabled[sourceOrdinal];
        record[5] = (long long) ((raw & ~weakFair)
                | ((raw | ~enabled) & weakFair));
    }
}

__global__ void genericCheckedFinalizeImplicitSelfLabelsKernel(
        int sourceCount, GpuCheckedEdgeControl* edgeControl,
        unsigned long long* selfLabels) {
    const int source = blockIdx.x * blockDim.x + threadIdx.x;
    if (source >= sourceCount) return;
    const unsigned long long weakFair = edgeControl->livenessWeakFairMask;
    const unsigned long long raw = selfLabels[source];
    const unsigned long long enabled = edgeControl->sourceActionEnabled[source];
    selfLabels[source] = (raw & ~weakFair) | ((raw | ~enabled) & weakFair);
}

template<bool HasView, bool HasCalls = false>
__device__ __noinline__ void genericResidentStepRelation(
        const long long* relationTable, int relationWords,
        const long long* opTable, int opWords, const long long* exprProgram,
        const long long* exprStarts, const long long* exprLens, long long* heap,
        const int* stateRoots, int* allStateRoots, int stateIndex,
        int sourceOrdinal,
        int* next, int* nextSize, int* stateCount, unsigned long long* visited,
        int* overflow, int* statusOut, int* heapTop, int heapWords,
        unsigned long long* generated, int hashCapacity, int maxStates,
        int varCount, GpuCheckedEdgeControl* edgeControl) {
    long long currentRoots[128];
    long long tempRoots[128];
    for (int i = 0; i < varCount; i++) {
        currentRoots[i] = stateRoots[(size_t) stateIndex * varCount + i];
    }

    InvariantSourceMemo sourceMemo;
    GpuTlaRelationCursor cursor;
    int status = gpuTlaRelationCursorInit(&cursor, relationTable, relationWords,
            (int) relationTable[2], currentRoots, varCount);
    while (status == GPU_TLA_SUCC_STATUS_OK) {
        bool produced = false;
        status = gpuTlaNextRelationCandidate<HasCalls>(relationTable, relationWords, opTable, opWords,
                exprProgram, exprStarts, exprLens, heap, varCount, heapTop, heapWords,
                &cursor, true, tempRoots, &produced);
        if (status != GPU_TLA_SUCC_STATUS_OK || !produced) break;
        atomicAdd(generated, 1ULL);
        bool inserted = false;
        if (genericCheckedStageExplicitEdge<HasView, HasCalls>(relationTable, relationWords,
                opTable, opWords, exprProgram, exprStarts, exprLens,
                heap, currentRoots, tempRoots, varCount, sourceOrdinal,
                heapTop, heapWords, visited, hashCapacity, overflow,
                statusOut, edgeControl, &inserted, &sourceMemo) < 0) {
            status = *statusOut;
            break;
        }
        if (!inserted) continue;
        const int nextPos = atomicAdd(nextSize, 1);
        if (nextPos >= maxStates) {
            atomicExch(overflow, 1);
            status = GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED;
            break;
        }
        for (int v = 0; v < varCount; v++) {
            allStateRoots[(size_t) nextPos * varCount + v] = (int) tempRoots[v];
        }
        next[nextPos] = nextPos;
        atomicAdd(stateCount, 1);
    }
    if (status == GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW) atomicExch(statusOut, status);
    else if (status != GPU_TLA_SUCC_STATUS_OK) {
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, status);
    }
}

template<bool HasView, bool HasCalls = false>
__global__ void genericResidentStepKernel(const long long* branchTable, int branchWords,
        const long long* opTable, int opWords, const long long* exprProgram,
        const long long* exprStarts, const long long* exprLens, long long* heap,
        const int* stateRoots, int* allStateRoots, const int* current,
        int currentSize, int* next, int* nextSize, int* stateCount,
        unsigned long long* visited, int* overflow, int* statusOut, int* heapTop, int heapWords,
        unsigned long long* generated, int hashCapacity, int maxStates,
        int varCount, int sourceOrdinalBase,
        GpuCheckedEdgeControl* edgeControl, int partitions = 1,
        const GpuNextTask* tasks = nullptr, int taskCount = 0, bool adjacentSources = false) {
    const int task = blockIdx.x * blockDim.x + threadIdx.x;
    if (task >= currentSize * (tasks ? taskCount : partitions)) return;
    // Arrange neighboring lanes on the same branch for different source states.
    const bool sourcesFirst = tasks != nullptr || adjacentSources;
    const int idx = sourcesFirst ? task % currentSize : task / partitions;
    const int group = sourcesFirst ? task / currentSize : task % partitions;
    const int part = tasks ? tasks[group].firstOption : group;
    const bool relationProgram = gpuTlaRelationPackageValid(branchTable, branchWords);
    if (varCount <= 0 || varCount > 128 || (!relationProgram && branchWords % 2 != 0)
            || opWords % 3 != 0) {
        atomicExch(statusOut, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
        return;
    }

    const int stateIndex = current[idx];
    if (stateIndex < 0 || stateIndex >= maxStates) {
        atomicExch(statusOut, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
        return;
    }

    if (relationProgram) {
        genericResidentStepRelation<HasView, HasCalls>(branchTable, branchWords, opTable, opWords,
                exprProgram, exprStarts, exprLens, heap, stateRoots, allStateRoots,
                stateIndex, sourceOrdinalBase + idx, next, nextSize, stateCount,
                visited, overflow,
                statusOut, heapTop, heapWords, generated, hashCapacity,
                maxStates, varCount, edgeControl);
        return;
    }

    long long currentRoots[128];
    long long tempRoots[128];
    long long localRoots[64];
    long long enumSets[32];
    int enumVars[32];
    int enumLocals[32];
    int enumSizes[32];
    for (int i = 0; i < varCount; i++) currentRoots[i] = stateRoots[(size_t) stateIndex * varCount + i];

    int status = GPU_TLA_SUCC_STATUS_OK;
    InvariantSourceMemo sourceMemo;
    const int firstBranch = tasks ? tasks[group].branch : 0;
    const int branchLimit = tasks ? firstBranch + 1 : branchWords / 2;
    for (int b = firstBranch; b < branchLimit && status == GPU_TLA_SUCC_STATUS_OK; b++) {
        const int opStart = (int) branchTable[2 * b];
        const int opCount = (int) branchTable[2 * b + 1];
        if (opStart < 0 || opCount < 0 || (opStart + opCount) * 3 > opWords) {
            status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
            break;
        }

        int parts = tasks ? tasks[group].optionStride : 1;
        if (!tasks && partitions > 1 && opCount > 0) {
            const int first = (int)opTable[3 * opStart];
            if (first == GPU_TLA_SUCC_ENUM || first == GPU_TLA_SUCC_ENUM_LOCAL
                    || first == GPU_TLA_SUCC_ENUM_LOCAL_NESTED || first == GPU_TLA_SUCC_ENUM_NESTED) {
                const int expr = (int)opTable[3 * opStart + 2];
                if (expr >= 0 && (exprLens[expr] & GPU_TLA_ENUM_PARTITION)) parts = partitions;
            }
        }
        if (part >= parts) continue;
        if (gpuTlaBranchHasNestedEnum(opTable, opStart, opCount)) {
            GpuTlaNestedCursor cursor;
            gpuTlaNestedCursorInit(&cursor);
            while (status == GPU_TLA_SUCC_STATUS_OK) {
                bool produced = false;
                status = gpuTlaNextNestedCandidate<HasCalls>(opTable, opStart, opCount,
                        exprProgram, exprStarts, exprLens, heap, currentRoots, varCount,
                        heapTop, heapWords, &cursor, tempRoots, localRoots, &produced, part, parts);
                if (status != GPU_TLA_SUCC_STATUS_OK || !produced) break;
#ifdef TLC_INVARIANT_DIAGNOSTICS
                if (tasks) atomicAdd(&plannedNextCandidates, 1ULL);
#endif
                atomicAdd(generated, 1ULL);
                bool inserted = false;
                if (genericCheckedStageExplicitEdge<HasView, HasCalls>(NULL, 0, opTable,
                        opWords, exprProgram, exprStarts,
                        exprLens, heap, currentRoots, tempRoots, varCount,
                        sourceOrdinalBase + idx,
                        heapTop, heapWords, visited, hashCapacity, overflow,
                        statusOut, edgeControl, &inserted, &sourceMemo) < 0) {
                    status = *statusOut;
                    break;
                }
                if (!inserted) continue;
                const int nextPos = atomicAdd(nextSize, 1);
                if (nextPos >= maxStates) {
                    atomicExch(overflow, 1);
                    atomicExch(statusOut, GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED);
                    status = GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED;
                    break;
                }
                for (int v = 0; v < varCount; v++) {
                    allStateRoots[(size_t) nextPos * varCount + v] = (int) tempRoots[v];
                }
                next[nextPos] = nextPos;
                atomicAdd(stateCount, 1);
            }
            if (status != GPU_TLA_SUCC_STATUS_OK) {
                if (status == GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW) atomicExch(statusOut, status);
                else atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, status);
                break;
            }
            continue;
        }

        for (int i = 0; i < varCount; i++) tempRoots[i] = currentRoots[i];
        for (int i = 0; i < 64; i++) localRoots[i] = -1LL;
        int enumCount = 0;
        bool emptyBranch = false;

        for (int i = 0; i < opCount; i++) {
            const int rec = 3 * (opStart + i);
            const int op = (int) opTable[rec];
            const int var = (int) opTable[rec + 1];
            const int expr = (int) opTable[rec + 2];
            if (op != GPU_TLA_SUCC_ENUM && op != GPU_TLA_SUCC_ENUM_LOCAL) continue;
            if (enumCount >= 32 || var < 0 || (op == GPU_TLA_SUCC_ENUM ? var >= varCount : var >= 64) || expr < 0) {
                status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
                break;
            }
            long long setOffset = -1LL;
            long long boolOut = 0LL;
            const int evalStatus = gpuTlaEvalExprRef<HasCalls>(exprProgram, exprStarts, exprLens, expr, heap,
                    currentRoots, tempRoots, varCount, localRoots, 64, &setOffset, &boolOut, heapTop, heapWords);
            if (evalStatus != GPU_TLA_IR_STATUS_OK || setOffset < 0) {
                if (gpuTlaPublishEvalStatus(statusOut, evalStatus) == GPU_TLA_SUCC_STATUS_OK) {
                    printf("generic resident eval failed: phase=enum state=%d branch=%d opIndex=%d succOp=%d var=%d expr=%d irStatus=%d offset=%lld bool=%lld\n",
                            stateIndex, b, i, op, var, expr, evalStatus, setOffset, boolOut);
                }
                status = gpuTlaSuccStatusForEval(evalStatus);
                break;
            }
            GpuTlaValueRef setRef;
            setRef.heap = heap;
            setRef.offset = (int) setOffset;
            int size = 0;
            if (!gpuTlaEnumSize(setRef, &size)) {
                status = GPU_TLA_SUCC_STATUS_UNSUPPORTED_ENUM;
                break;
            }
            if (size == 0) {
                emptyBranch = true;
                break;
            }
            enumSets[enumCount] = setOffset;
            enumVars[enumCount] = var;
            enumLocals[enumCount] = op == GPU_TLA_SUCC_ENUM_LOCAL ? 1 : 0;
            enumSizes[enumCount] = size;
            enumCount++;
        }
        if (status != GPU_TLA_SUCC_STATUS_OK || emptyBranch) continue;

        long long combinations = 1LL;
        for (int i = 0; i < enumCount; i++) {
            combinations *= enumSizes[i];
            if (combinations < 0) {
                status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
                break;
            }
        }
        if (status != GPU_TLA_SUCC_STATUS_OK) break;

        constexpr int reusableLimit = 2;
        long long reusableResults[reusableLimit];
        unsigned int evaluated = 0;
        for (long long combo = part; combo < combinations; combo += parts) {
            for (int i = 0; i < varCount; i++) tempRoots[i] = currentRoots[i];
            for (int i = 0; i < 64; i++) localRoots[i] = -1LL;
            long long q = combo;
            for (int e = 0; e < enumCount; e++) {
                const int choice = (int) (q % enumSizes[e]);
                q /= enumSizes[e];
                GpuTlaValueRef setRef;
                setRef.heap = heap;
                setRef.offset = (int) enumSets[e];
                int choiceOffset = -1;
                if (!gpuTlaEnumChoiceOffset(heap, heapTop, heapWords, setRef, choice, &choiceOffset)) {
                    if (atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_EVAL_FAILED) == GPU_TLA_SUCC_STATUS_OK) {
                        printf("generic resident eval failed: phase=choice state=%d branch=%d enumIndex=%d choice=%d setOffset=%lld\n",
                                stateIndex, b, e, choice, enumSets[e]);
                    }
                    status = GPU_TLA_SUCC_STATUS_EVAL_FAILED;
                    break;
                }
                if (enumLocals[e]) localRoots[enumVars[e]] = choiceOffset;
                else tempRoots[enumVars[e]] = choiceOffset;
            }
            if (status != GPU_TLA_SUCC_STATUS_OK) break;

            bool keep = true;
            int reusableCount = 0;
            for (int i = 0; i < opCount && keep; i++) {
                const int rec = 3 * (opStart + i);
                const int op = (int) opTable[rec];
                const int var = (int) opTable[rec + 1];
                const int expr = (int) opTable[rec + 2];
                if (op == GPU_TLA_SUCC_ENUM || op == GPU_TLA_SUCC_ENUM_LOCAL) continue;
                if (expr < 0) {
                    status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
                    keep = false;
                    break;
                }
                long long valueOffset = -1LL;
                long long boolOut = 0LL;
                // All combinations visit operations in the same order up to
                // the first rejection. The eligible-operation ordinal is stable.
                int reusable = -1;
                if (combinations > 1 && reusableCount < reusableLimit
                        && (op == GPU_TLA_SUCC_ASSIGN || op == GPU_TLA_SUCC_FILTER)
                        && (exprLens[expr] & GPU_TLA_EXPR_REUSE) != 0) {
                    reusable = reusableCount++;
                }
                int evalStatus = GPU_TLA_IR_STATUS_OK;
                if (reusable >= 0 && (evaluated & (1U << reusable)) != 0) {
                    if (op == GPU_TLA_SUCC_ASSIGN) valueOffset = reusableResults[reusable];
                    else boolOut = reusableResults[reusable];
                } else {
                    evalStatus = gpuTlaEvalExprRef<HasCalls>(exprProgram, exprStarts, exprLens, expr, heap,
                            currentRoots, tempRoots, varCount, localRoots, 64, &valueOffset, &boolOut, heapTop, heapWords,
                        op == GPU_TLA_SUCC_ASSIGN);
                    if (reusable >= 0 && evalStatus == GPU_TLA_IR_STATUS_OK) {
                        reusableResults[reusable] = op == GPU_TLA_SUCC_ASSIGN ? valueOffset : boolOut;
                        evaluated |= 1U << reusable;
                    }
                }
                if (evalStatus != GPU_TLA_IR_STATUS_OK) {
                    if (gpuTlaPublishEvalStatus(statusOut, evalStatus) == GPU_TLA_SUCC_STATUS_OK) {
                        printf("generic resident eval failed: phase=apply state=%d branch=%d opIndex=%d succOp=%d var=%d expr=%d irStatus=%d offset=%lld bool=%lld\n",
                                stateIndex, b, i, op, var, expr, evalStatus, valueOffset, boolOut);
                    }
                    status = gpuTlaSuccStatusForEval(evalStatus);
                    keep = false;
                    break;
                }
                if (op == GPU_TLA_SUCC_ASSIGN) {
                    if (var < 0 || var >= varCount || valueOffset < 0) {
                        status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
                        keep = false;
                        break;
                    }
                    tempRoots[var] = valueOffset;
                } else if (op == GPU_TLA_SUCC_FILTER) {
                    keep = boolOut != 0LL;
                } else {
                    status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
                    keep = false;
                    break;
                }
            }
            if (!keep || status != GPU_TLA_SUCC_STATUS_OK) continue;

#ifdef TLC_INVARIANT_DIAGNOSTICS
            if (tasks) atomicAdd(&plannedNextCandidates, 1ULL);
#endif
            atomicAdd(generated, 1ULL);
            bool inserted = false;
            if (genericCheckedStageExplicitEdge<HasView, HasCalls>(NULL, 0, opTable, opWords,
                    exprProgram, exprStarts,
                    exprLens, heap, currentRoots, tempRoots, varCount,
                    sourceOrdinalBase + idx,
                    heapTop, heapWords, visited, hashCapacity, overflow,
                    statusOut, edgeControl, &inserted, &sourceMemo) < 0) {
                status = *statusOut;
                break;
            }
            if (!inserted) continue;
            const int nextPos = atomicAdd(nextSize, 1);
            if (nextPos >= maxStates) {
                atomicExch(overflow, 1);
                atomicExch(statusOut, GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED);
                continue;
            }
            for (int v = 0; v < varCount; v++) {
                allStateRoots[(size_t) nextPos * varCount + v] = (int) tempRoots[v];
            }
            next[nextPos] = nextPos;
            atomicAdd(stateCount, 1);
        }
    }

    if (status == GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW) {
        atomicExch(statusOut, status);
    } else if (status != GPU_TLA_SUCC_STATUS_OK) {
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, status);
    }
}


__device__ int genericResidentObjectWords(long long header) {
    const int tag = gpuTlaTag(header);
    const int arity = gpuTlaArity(header);
    if (arity < 0) return -1;
    switch (tag) {
    case GPU_TLA_TAG_NULL:
    case GPU_TLA_TAG_BOOL:
    case GPU_TLA_TAG_INT:
        return 1;
    case GPU_TLA_TAG_STRING:
    case GPU_TLA_TAG_OPAQUE:
        return 2;
    case GPU_TLA_TAG_MODEL:
    case GPU_TLA_TAG_INTERVAL:
        return 3;
    case GPU_TLA_TAG_TUPLE:
    case GPU_TLA_TAG_SET_ENUM:
        return 1 + arity;
    case GPU_TLA_TAG_FCN_RCD:
        return gpuTlaAux(header) == GPU_TLA_FCN_DOMAIN_INTERVAL ? 3 + arity : 1 + 2 * arity;
    case GPU_TLA_TAG_RECORD:
        return 1 + 2 * arity;
    default:
        return -1;
    }
}

__device__ __noinline__ bool genericResidentCompactValue(const long long* sourceHeap,
        int sourceTop, int fixedPrefixWords, long long* targetHeap, int targetCapacity,
        int* targetTop, int sourceOffset, int depth, int* targetOffset) {
    if (sourceOffset < 0 || sourceOffset >= sourceTop || depth > 128) return false;
    if (sourceOffset < fixedPrefixWords) {
        *targetOffset = sourceOffset;
        return true;
    }

    const long long header = sourceHeap[sourceOffset];
    const int tag = gpuTlaTag(header);
    const int arity = gpuTlaArity(header);
    const int words = genericResidentObjectWords(header);
    if (words <= 0 || sourceOffset > sourceTop - words || *targetTop > targetCapacity - words) {
        return false;
    }

    const int out = *targetTop;
    *targetTop += words;
    targetHeap[out] = header;
    *targetOffset = out;

    switch (tag) {
    case GPU_TLA_TAG_NULL:
    case GPU_TLA_TAG_BOOL:
    case GPU_TLA_TAG_INT:
        return true;
    case GPU_TLA_TAG_STRING:
    case GPU_TLA_TAG_OPAQUE:
        targetHeap[out + 1] = sourceHeap[sourceOffset + 1];
        return true;
    case GPU_TLA_TAG_MODEL:
    case GPU_TLA_TAG_INTERVAL:
        targetHeap[out + 1] = sourceHeap[sourceOffset + 1];
        targetHeap[out + 2] = sourceHeap[sourceOffset + 2];
        return true;
    case GPU_TLA_TAG_TUPLE:
    case GPU_TLA_TAG_SET_ENUM:
        for (int i = 0; i < arity; i++) {
            int child = -1;
            if (!genericResidentCompactValue(sourceHeap, sourceTop, fixedPrefixWords,
                    targetHeap, targetCapacity, targetTop,
                    (int) sourceHeap[sourceOffset + 1 + i], depth + 1, &child)) {
                return false;
            }
            targetHeap[out + 1 + i] = child;
        }
        return true;
    case GPU_TLA_TAG_FCN_RCD:
        if (gpuTlaAux(header) == GPU_TLA_FCN_DOMAIN_INTERVAL) {
            targetHeap[out + 1] = sourceHeap[sourceOffset + 1];
            targetHeap[out + 2] = sourceHeap[sourceOffset + 2];
            for (int i = 0; i < arity; i++) {
                int child = -1;
                if (!genericResidentCompactValue(sourceHeap, sourceTop, fixedPrefixWords,
                        targetHeap, targetCapacity, targetTop,
                        (int) sourceHeap[sourceOffset + 3 + i], depth + 1, &child)) {
                    return false;
                }
                targetHeap[out + 3 + i] = child;
            }
            return true;
        }
        if (gpuTlaAux(header) != GPU_TLA_FCN_DOMAIN_EXPLICIT) return false;
        for (int i = 0; i < 2 * arity; i++) {
            int child = -1;
            if (!genericResidentCompactValue(sourceHeap, sourceTop, fixedPrefixWords,
                    targetHeap, targetCapacity, targetTop,
                    (int) sourceHeap[sourceOffset + 1 + i], depth + 1, &child)) {
                return false;
            }
            targetHeap[out + 1 + i] = child;
        }
        return true;
    case GPU_TLA_TAG_RECORD:
        for (int i = 0; i < arity; i++) {
            targetHeap[out + 1 + i] = sourceHeap[sourceOffset + 1 + i];
        }
        for (int i = 0; i < arity; i++) {
            int child = -1;
            if (!genericResidentCompactValue(sourceHeap, sourceTop, fixedPrefixWords,
                    targetHeap, targetCapacity, targetTop,
                    (int) sourceHeap[sourceOffset + 1 + arity + i], depth + 1, &child)) {
                return false;
            }
            targetHeap[out + 1 + arity + i] = child;
        }
        return true;
    default:
        return false;
    }
}

__device__ __noinline__ bool genericResidentCompactValueAtomic(const long long* sourceHeap,
        int sourceTop, int fixedPrefixWords, long long* targetHeap, int targetCapacity,
        int* targetTop, int sourceOffset, int depth, int* targetOffset) {
    if (sourceOffset < 0 || sourceOffset >= sourceTop || depth > 128) return false;
    if (sourceOffset < fixedPrefixWords) {
        *targetOffset = sourceOffset;
        return true;
    }
    const long long header = sourceHeap[sourceOffset];
    const int tag = gpuTlaTag(header);
    const int arity = gpuTlaArity(header);
    const int words = genericResidentObjectWords(header);
    if (words <= 0 || sourceOffset > sourceTop - words) return false;
    const int out = atomicAdd(targetTop, words);
    if (out < fixedPrefixWords || out > targetCapacity - words) return false;
    targetHeap[out] = header;
    *targetOffset = out;
    switch (tag) {
    case GPU_TLA_TAG_NULL:
    case GPU_TLA_TAG_BOOL:
    case GPU_TLA_TAG_INT:
        return true;
    case GPU_TLA_TAG_STRING:
    case GPU_TLA_TAG_OPAQUE:
        targetHeap[out + 1] = sourceHeap[sourceOffset + 1];
        return true;
    case GPU_TLA_TAG_MODEL:
    case GPU_TLA_TAG_INTERVAL:
        targetHeap[out + 1] = sourceHeap[sourceOffset + 1];
        targetHeap[out + 2] = sourceHeap[sourceOffset + 2];
        return true;
    case GPU_TLA_TAG_TUPLE:
    case GPU_TLA_TAG_SET_ENUM:
        for (int i = 0; i < arity; i++) {
            int child = -1;
            if (!genericResidentCompactValueAtomic(sourceHeap, sourceTop, fixedPrefixWords,
                    targetHeap, targetCapacity, targetTop,
                    (int) sourceHeap[sourceOffset + 1 + i], depth + 1, &child)) return false;
            targetHeap[out + 1 + i] = child;
        }
        return true;
    case GPU_TLA_TAG_FCN_RCD:
        if (gpuTlaAux(header) == GPU_TLA_FCN_DOMAIN_INTERVAL) {
            targetHeap[out + 1] = sourceHeap[sourceOffset + 1];
            targetHeap[out + 2] = sourceHeap[sourceOffset + 2];
            for (int i = 0; i < arity; i++) {
                int child = -1;
                if (!genericResidentCompactValueAtomic(sourceHeap, sourceTop, fixedPrefixWords,
                        targetHeap, targetCapacity, targetTop,
                        (int) sourceHeap[sourceOffset + 3 + i], depth + 1, &child)) return false;
                targetHeap[out + 3 + i] = child;
            }
            return true;
        }
        if (gpuTlaAux(header) != GPU_TLA_FCN_DOMAIN_EXPLICIT) return false;
        for (int i = 0; i < 2 * arity; i++) {
            int child = -1;
            if (!genericResidentCompactValueAtomic(sourceHeap, sourceTop, fixedPrefixWords,
                    targetHeap, targetCapacity, targetTop,
                    (int) sourceHeap[sourceOffset + 1 + i], depth + 1, &child)) return false;
            targetHeap[out + 1 + i] = child;
        }
        return true;
    case GPU_TLA_TAG_RECORD:
        for (int i = 0; i < arity; i++) targetHeap[out + 1 + i] = sourceHeap[sourceOffset + 1 + i];
        for (int i = 0; i < arity; i++) {
            int child = -1;
            if (!genericResidentCompactValueAtomic(sourceHeap, sourceTop, fixedPrefixWords,
                    targetHeap, targetCapacity, targetTop,
                    (int) sourceHeap[sourceOffset + 1 + arity + i], depth + 1, &child)) return false;
            targetHeap[out + 1 + arity + i] = child;
        }
        return true;
    default:
        return false;
    }
}

__device__ __noinline__ bool genericResidentMeasureValue(const long long* sourceHeap,
        int sourceTop, int fixedPrefixWords, int sourceOffset, int depth, int* wordsOut) {
    if (sourceOffset < 0 || sourceOffset >= sourceTop || depth > 128) return false;
    if (sourceOffset < fixedPrefixWords) {
        *wordsOut = 0;
        return true;
    }
    const long long header = sourceHeap[sourceOffset];
    const int tag = gpuTlaTag(header);
    const int arity = gpuTlaArity(header);
    const int words = genericResidentObjectWords(header);
    if (words <= 0 || sourceOffset > sourceTop - words) return false;

    long long total = words;
    switch (tag) {
    case GPU_TLA_TAG_NULL:
    case GPU_TLA_TAG_BOOL:
    case GPU_TLA_TAG_INT:
    case GPU_TLA_TAG_STRING:
    case GPU_TLA_TAG_OPAQUE:
    case GPU_TLA_TAG_MODEL:
    case GPU_TLA_TAG_INTERVAL:
        *wordsOut = words;
        return true;
    case GPU_TLA_TAG_TUPLE:
    case GPU_TLA_TAG_SET_ENUM:
        for (int i = 0; i < arity; i++) {
            int childWords = 0;
            if (!genericResidentMeasureValue(sourceHeap, sourceTop, fixedPrefixWords,
                    (int) sourceHeap[sourceOffset + 1 + i], depth + 1, &childWords)) return false;
            total += childWords;
        }
        break;
    case GPU_TLA_TAG_FCN_RCD:
        if (gpuTlaAux(header) == GPU_TLA_FCN_DOMAIN_INTERVAL) {
            for (int i = 0; i < arity; i++) {
                int childWords = 0;
                if (!genericResidentMeasureValue(sourceHeap, sourceTop, fixedPrefixWords,
                        (int) sourceHeap[sourceOffset + 3 + i], depth + 1, &childWords)) return false;
                total += childWords;
            }
            break;
        }
        if (gpuTlaAux(header) != GPU_TLA_FCN_DOMAIN_EXPLICIT) return false;
        for (int i = 0; i < 2 * arity; i++) {
            int childWords = 0;
            if (!genericResidentMeasureValue(sourceHeap, sourceTop, fixedPrefixWords,
                    (int) sourceHeap[sourceOffset + 1 + i], depth + 1, &childWords)) return false;
            total += childWords;
        }
        break;
    case GPU_TLA_TAG_RECORD:
        for (int i = 0; i < arity; i++) {
            int childWords = 0;
            if (!genericResidentMeasureValue(sourceHeap, sourceTop, fixedPrefixWords,
                    (int) sourceHeap[sourceOffset + 1 + arity + i], depth + 1, &childWords)) return false;
            total += childWords;
        }
        break;
    default:
        return false;
    }
    if (total < 0LL || total > 2147483647LL) return false;
    *wordsOut = (int) total;
    return true;
}

__global__ void genericResidentMeasureBatchKernel(const long long* sourceHeap, int sourceTop,
        int fixedPrefixWords, const int* roots, const int* stateIndices,
        int firstState, int stateCount, int varCount,
        int* sizes, int* statusOut) {
    const int localState = blockIdx.x * blockDim.x + threadIdx.x;
    if (localState >= stateCount) return;
    const int state = stateIndices[firstState + localState];
    long long total = 0LL;
    for (int var = 0; var < varCount; var++) {
        int words = 0;
        const int sourceOffset = roots[(size_t) state * varCount + var];
        if (!genericResidentMeasureValue(sourceHeap, sourceTop, fixedPrefixWords, sourceOffset, 0, &words)) {
            sizes[localState] = 0;
            atomicExch(statusOut, GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW);
            return;
        }
        total += words;
        if (total > 2147483647LL) {
            sizes[localState] = 0;
            atomicExch(statusOut, GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW);
            return;
        }
    }
    sizes[localState] = (int) total;
}

__global__ void genericResidentCopyMeasuredBatchKernel(const long long* sourceHeap, int sourceTop,
        long long* targetHeap, int targetCapacity, int fixedPrefixWords, int targetBase,
        int* roots, const int* stateIndices, int firstState, int stateCount, int varCount, const int* offsets,
        const int* sizes, int* statusOut) {
    const int localState = blockIdx.x * blockDim.x + threadIdx.x;
    if (localState >= stateCount) return;
    const int state = stateIndices[firstState + localState];
    int localTop = targetBase + offsets[localState];
    const int expectedTop = localTop + sizes[localState];
    if (localTop < fixedPrefixWords || expectedTop < localTop || expectedTop > targetCapacity) {
        atomicExch(statusOut, GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW);
        return;
    }
    for (int var = 0; var < varCount; var++) {
        const size_t rootIndex = (size_t) state * varCount + var;
        int compactOffset = -1;
        if (!genericResidentCompactValue(sourceHeap, sourceTop, fixedPrefixWords,
                targetHeap, targetCapacity, &localTop, roots[rootIndex], 0, &compactOffset)) {
            atomicExch(statusOut, GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW);
            return;
        }
        roots[rootIndex] = compactOffset;
    }
    if (localTop != expectedTop) {
        atomicExch(statusOut, GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW);
    }
}

static bool genericResidentCompactBatchMeasured(const long long* sourceHeap, int sourceTop,
        long long* targetHeap, int targetCapacity, int fixedPrefixWords, int* roots,
        const int* stateIndices, int firstState, int stateCount, int varCount,
        int* targetTop, int* statusOut) {
    if (stateCount <= 0) return true;
    if (gGenericCompactSizes == NULL || gGenericCompactOffsets == NULL || stateCount > gGenericMaxStates) {
        const int status = GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED;
        cudaMemcpy(statusOut, &status, sizeof(int), cudaMemcpyHostToDevice);
        return false;
    }

    const int threads = 128;
    const int blocks = (stateCount + threads - 1) / threads;
    genericResidentMeasureBatchKernel<<<blocks, threads>>>(sourceHeap, sourceTop, fixedPrefixWords, roots,
            stateIndices, firstState, stateCount, varCount, gGenericCompactSizes, statusOut);
    cudaError_t launchErr = cudaGetLastError();
    cudaError_t syncErr = launchErr == cudaSuccess ? cudaDeviceSynchronize() : launchErr;
    if (launchErr != cudaSuccess || syncErr != cudaSuccess) {
        const int status = 1000 + (int) (launchErr != cudaSuccess ? launchErr : syncErr);
        cudaMemcpy(statusOut, &status, sizeof(int), cudaMemcpyHostToDevice);
        return false;
    }
    int status = GPU_TLA_SUCC_STATUS_OK;
    cudaMemcpy(&status, statusOut, sizeof(int), cudaMemcpyDeviceToHost);
    if (status != GPU_TLA_SUCC_STATUS_OK) return false;

    try {
        thrust::exclusive_scan(thrust::device,
                thrust::device_pointer_cast(gGenericCompactSizes),
                thrust::device_pointer_cast(gGenericCompactSizes + stateCount),
                thrust::device_pointer_cast(gGenericCompactOffsets));
    } catch (...) {
        const int scanStatus = GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW;
        cudaMemcpy(statusOut, &scanStatus, sizeof(int), cudaMemcpyHostToDevice);
        return false;
    }
    const cudaError_t scanErr = cudaDeviceSynchronize();
    if (scanErr != cudaSuccess) {
        const int scanStatus = 1000 + (int) scanErr;
        cudaMemcpy(statusOut, &scanStatus, sizeof(int), cudaMemcpyHostToDevice);
        return false;
    }

    int targetBase = fixedPrefixWords;
    int lastOffset = 0;
    int lastSize = 0;
    cudaMemcpy(&targetBase, targetTop, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&lastOffset, gGenericCompactOffsets + stateCount - 1, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&lastSize, gGenericCompactSizes + stateCount - 1, sizeof(int), cudaMemcpyDeviceToHost);
    const long long targetEndLong = (long long) targetBase + (long long) lastOffset + (long long) lastSize;
    if (targetBase < fixedPrefixWords || targetEndLong < targetBase || targetEndLong > targetCapacity) {
        const int overflowStatus = GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW;
        cudaMemcpy(statusOut, &overflowStatus, sizeof(int), cudaMemcpyHostToDevice);
        return false;
    }

    genericResidentCopyMeasuredBatchKernel<<<blocks, threads>>>(sourceHeap, sourceTop, targetHeap, targetCapacity,
            fixedPrefixWords, targetBase, roots, stateIndices, firstState, stateCount, varCount,
            gGenericCompactOffsets, gGenericCompactSizes, statusOut);
    launchErr = cudaGetLastError();
    syncErr = launchErr == cudaSuccess ? cudaDeviceSynchronize() : launchErr;
    if (launchErr != cudaSuccess || syncErr != cudaSuccess) {
        const int copyStatus = 1000 + (int) (launchErr != cudaSuccess ? launchErr : syncErr);
        cudaMemcpy(statusOut, &copyStatus, sizeof(int), cudaMemcpyHostToDevice);
        return false;
    }
    cudaMemcpy(&status, statusOut, sizeof(int), cudaMemcpyDeviceToHost);
    if (status != GPU_TLA_SUCC_STATUS_OK) return false;

    const int targetEnd = (int) targetEndLong;
    cudaMemcpy(targetTop, &targetEnd, sizeof(int), cudaMemcpyHostToDevice);
    return true;
}

__global__ void genericResidentCompactBatchKernel(const long long* sourceHeap, int sourceTop,
        long long* targetHeap, int targetCapacity, int fixedPrefixWords, int* roots,
        int firstState, int stateCount, int varCount, int* targetTop, int* statusOut) {
    const int localState = blockIdx.x * blockDim.x + threadIdx.x;
    if (localState >= stateCount) return;
    const int state = firstState + localState;
    for (int var = 0; var < varCount; var++) {
        const size_t rootIndex = (size_t) state * varCount + var;
        const int sourceOffset = (int) roots[rootIndex];
        int compactOffset = -1;
        if (!genericResidentCompactValueAtomic(sourceHeap, sourceTop, fixedPrefixWords,
                targetHeap, targetCapacity, targetTop, sourceOffset, 0, &compactOffset)) {
            atomicExch(statusOut, GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW);
            return;
        }
        roots[rootIndex] = compactOffset;
    }
}

__global__ void genericResidentCompactLayerKernel(const long long* sourceHeap,
        long long* targetHeap, int heapCapacity, int fixedPrefixWords,
        const int* sourceRoots, int* targetRoots, int stateCount,
        int varCount, int* heapTop, int* statusOut) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int sourceTop = *heapTop;
    if (fixedPrefixWords < 0 || fixedPrefixWords > sourceTop || sourceTop > heapCapacity) {
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
        return;
    }

    for (int i = 0; i < fixedPrefixWords; i++) targetHeap[i] = sourceHeap[i];
    int targetTop = fixedPrefixWords;
    for (int state = 0; state < stateCount; state++) {
        for (int var = 0; var < varCount; var++) {
            int compactOffset = -1;
            const int sourceOffset = (int) sourceRoots[(size_t) state * varCount + var];
            if (!genericResidentCompactValue(sourceHeap, sourceTop, fixedPrefixWords,
                    targetHeap, heapCapacity, &targetTop, sourceOffset, 0, &compactOffset)) {
                atomicExch(statusOut, GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW);
                return;
            }
            targetRoots[(size_t) state * varCount + var] = compactOffset;
        }
    }
    *heapTop = targetTop;
}

static bool genericResidentCompactLayer(int nextSize, int fixedPrefixWords) {
    int sourceHeapTop = 0;
    cudaMemcpy(&sourceHeapTop, gGenericHeapTop, sizeof(int), cudaMemcpyDeviceToHost);
    if (sourceHeapTop > gGenericPeakHeapWords) gGenericPeakHeapWords = sourceHeapTop;
    genericResidentCompactLayerKernel<<<1, 1>>>(gGenericHeap, gGenericCompactHeap,
            gGenericHeapWords, fixedPrefixWords, gGenericNextStateRoots,
            gGenericStateRoots, nextSize, gGenericVarCount, gGenericHeapTop,
            gGenericStatus);
    const cudaError_t launchErr = cudaGetLastError();
    const cudaError_t syncErr = launchErr == cudaSuccess ? cudaDeviceSynchronize() : launchErr;
    if (launchErr != cudaSuccess || syncErr != cudaSuccess) {
        const int status = 1000 + (launchErr != cudaSuccess ? (int) launchErr : (int) syncErr);
        cudaMemcpy(gGenericStatus, &status, sizeof(int), cudaMemcpyHostToDevice);
        return false;
    }
    int status = GPU_TLA_SUCC_STATUS_OK;
    cudaMemcpy(&status, gGenericStatus, sizeof(int), cudaMemcpyDeviceToHost);
    if (status != GPU_TLA_SUCC_STATUS_OK) return false;
    long long* oldHeap = gGenericHeap;
    gGenericHeap = gGenericCompactHeap;
    gGenericCompactHeap = oldHeap;
    return true;
}

static int genericResidentReadHeapTop() {
    int heapTop = 0;
    if (gGenericHeapTop) cudaMemcpy(&heapTop, gGenericHeapTop, sizeof(int), cudaMemcpyDeviceToHost);
    if (heapTop > gGenericPeakHeapWords) gGenericPeakHeapWords = heapTop;
    return heapTop;
}

static bool genericResidentFinishLayer(int nextSize, int fixedPrefixWords, int heapTopBefore) {
    const int heapTopAfter = genericResidentReadHeapTop();
    const int allocatedWords = heapTopAfter > heapTopBefore ? heapTopAfter - heapTopBefore : 0;
    if (!gGenericGcEnabled) {
        gGenericLastLayerAllocatedWords = allocatedWords;
        int* roots = gGenericStateRoots;
        gGenericStateRoots = gGenericNextStateRoots;
        gGenericNextStateRoots = roots;
        gGenericLayersSinceGc++;
        gGenericGcSkippedCount++;
        return true;
    }
    const long long remainingWords = (long long) gGenericHeapWords - heapTopAfter;
    const long long recentAllocation = allocatedWords > gGenericLastLayerAllocatedWords
            ? allocatedWords : gGenericLastLayerAllocatedWords;
    const long long predictedNextWords = recentAllocation * 3LL;
    const bool usageTrigger = (long long) heapTopAfter * 100LL
            >= (long long) gGenericHeapWords * gGenericGcThresholdPercent;
    const bool reserveTrigger = remainingWords < predictedNextWords;
    const bool intervalTrigger = gGenericGcMaxSkippedLayers <= 0
            || gGenericLayersSinceGc >= gGenericGcMaxSkippedLayers;
    const bool compact = nextSize <= 0 || usageTrigger || reserveTrigger || intervalTrigger;

    gGenericLastLayerAllocatedWords = allocatedWords;
    if (compact) {
        if (!genericResidentCompactLayer(nextSize, fixedPrefixWords)) return false;
        gGenericLayersSinceGc = 0;
        gGenericGcCount++;
    } else {
        int* roots = gGenericStateRoots;
        gGenericStateRoots = gGenericNextStateRoots;
        gGenericNextStateRoots = roots;
        gGenericLayersSinceGc++;
        gGenericGcSkippedCount++;
    }
    return true;
}

static bool genericResidentRunBatchedLayer(const long long* branchTable, int branchWords,
        const long long* opTable, int opWords, const long long* exprProgram,
        const long long* exprStarts, const long long* exprLens, int fixedPrefixWords) {
    if (!gGenericGcEnabled || gGenericCompactHeap == NULL || gGenericCompactHeapTop == NULL) return false;
    const int sourceBaseTop = genericResidentReadHeapTop();
    if (sourceBaseTop < fixedPrefixWords || sourceBaseTop > gGenericHeapWords) {
        const int status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
        cudaMemcpy(gGenericStatus, &status, sizeof(int), cudaMemcpyHostToDevice);
        return false;
    }
    cudaError_t err = cudaMemcpy(gGenericCompactHeap, gGenericHeap,
            (size_t) fixedPrefixWords * sizeof(long long), cudaMemcpyDeviceToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(gGenericCompactHeapTop, &fixedPrefixWords,
            sizeof(int), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemset(gGenericNextSize, 0, sizeof(int));
    if (err == cudaSuccess) err = cudaMemset(gGenericStatus, 0, sizeof(int));
    if (err == cudaSuccess) err = cudaMemset(gGenericOverflow, 0, sizeof(int));
    if (err != cudaSuccess) {
        const int status = 1000 + (int) err;
        cudaMemcpy(gGenericStatus, &status, sizeof(int), cudaMemcpyHostToDevice);
        return false;
    }

    const int threads = 128;
    for (int begin = 0; begin < gGenericHostCurrentSize; begin += gGenericBatchStates) {
        const int count = (gGenericHostCurrentSize - begin) < gGenericBatchStates
                ? (gGenericHostCurrentSize - begin) : gGenericBatchStates;
        int batchFirst = 0;
        cudaMemcpy(&batchFirst, gGenericNextSize, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(gGenericHeapTop, &sourceBaseTop, sizeof(int), cudaMemcpyHostToDevice);
        const int blocks = (count + threads - 1) / threads;
        if (gGenericHasCalls) {
genericResidentStepKernel<false, true><<<blocks, threads>>>(branchTable, branchWords, opTable, opWords,
                exprProgram, exprStarts, exprLens, gGenericHeap, gGenericStateRoots,
                gGenericNextStateRoots, gGenericCurrent + begin, count, gGenericNext,
                gGenericNextSize, gGenericStateCount, gGenericVisited, gGenericOverflow,
                gGenericStatus, gGenericHeapTop, gGenericHeapWords, gGenericGenerated,
                gGenericHashCapacity, gGenericMaxStates, gGenericVarCount, begin, NULL);
} else {
genericResidentStepKernel<false><<<blocks, threads>>>(branchTable, branchWords, opTable, opWords,
                exprProgram, exprStarts, exprLens, gGenericHeap, gGenericStateRoots,
                gGenericNextStateRoots, gGenericCurrent + begin, count, gGenericNext,
                gGenericNextSize, gGenericStateCount, gGenericVisited, gGenericOverflow,
                gGenericStatus, gGenericHeapTop, gGenericHeapWords, gGenericGenerated,
                gGenericHashCapacity, gGenericMaxStates, gGenericVarCount, begin, NULL);
}
        cudaError_t launchErr = cudaGetLastError();
        cudaError_t syncErr = launchErr == cudaSuccess ? cudaDeviceSynchronize() : launchErr;
        if (launchErr != cudaSuccess || syncErr != cudaSuccess) {
            const int status = 1000 + (int) (launchErr != cudaSuccess ? launchErr : syncErr);
            cudaMemcpy(gGenericStatus, &status, sizeof(int), cudaMemcpyHostToDevice);
            return false;
        }
        int status = 0;
        int overflow = 0;
        int batchEnd = batchFirst;
        int sourceTop = sourceBaseTop;
        cudaMemcpy(&status, gGenericStatus, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&overflow, gGenericOverflow, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&batchEnd, gGenericNextSize, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&sourceTop, gGenericHeapTop, sizeof(int), cudaMemcpyDeviceToHost);
        if (sourceTop > gGenericPeakHeapWords) gGenericPeakHeapWords = sourceTop;
        if (status != GPU_TLA_SUCC_STATUS_OK || overflow != 0) return false;
        if (batchEnd > batchFirst) {
            const int compactCount = batchEnd - batchFirst;
            if (!genericResidentCompactBatchMeasured(gGenericHeap, sourceTop,
                    gGenericCompactHeap, gGenericHeapWords, fixedPrefixWords,
                    gGenericNextStateRoots, gGenericNext, batchFirst, compactCount, gGenericVarCount,
                    gGenericCompactHeapTop, gGenericStatus)) {
                return false;
            }
        }
    }

    int targetTop = 0;
    int nextSize = 0;
    cudaMemcpy(&targetTop, gGenericCompactHeapTop, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&nextSize, gGenericNextSize, sizeof(int), cudaMemcpyDeviceToHost);
    if (targetTop < fixedPrefixWords || targetTop > gGenericHeapWords) {
        const int status = GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW;
        cudaMemcpy(gGenericStatus, &status, sizeof(int), cudaMemcpyHostToDevice);
        return false;
    }
    if (targetTop > gGenericPeakHeapWords) gGenericPeakHeapWords = targetTop;
    long long* oldHeap = gGenericHeap;
    gGenericHeap = gGenericCompactHeap;
    gGenericCompactHeap = oldHeap;
    cudaMemcpy(gGenericHeapTop, &targetTop, sizeof(int), cudaMemcpyHostToDevice);
    int* oldRoots = gGenericStateRoots;
    gGenericStateRoots = gGenericNextStateRoots;
    gGenericNextStateRoots = oldRoots;
    int* oldCurrent = gGenericCurrent;
    gGenericCurrent = gGenericNext;
    gGenericNext = oldCurrent;
    gGenericHostCurrentSize = nextSize;
    gGenericDepth++;
    gGenericLastLayerAllocatedWords = targetTop - fixedPrefixWords;
    gGenericLayersSinceGc = 0;
    gGenericGcCount++;
    return true;
}

template<bool HasCalls = false>
__global__ void genericResidentGraphStepKernel(const long long* branchTable, int branchWords,
        const long long* opTable, int opWords, const long long* exprProgram,
        const long long* exprStarts, const long long* exprLens, GenericResidentGraphControl* ctl) {
    long long* heap = ctl->heap;
    int* stateRoots = ctl->stateRoots;
    int* allStateRoots = ctl->stateRoots;
    const int* current = ctl->current;
    const int currentSize = ctl->currentSize;
    int* next = ctl->next;
    int* nextSize = ctl->nextSize;
    int* stateCount = ctl->stateCount;
    unsigned long long* visited = ctl->visited;
    int* overflow = ctl->overflow;
    int* statusOut = ctl->status;
    int* heapTop = ctl->heapTop;
    const int heapWords = ctl->heapWords;
    unsigned long long* generated = ctl->generated;
    const int hashCapacity = ctl->hashCapacity;
    const int maxStates = ctl->maxStates;
    const int varCount = ctl->varCount;

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= currentSize) return;
    const bool relationProgram = gpuTlaRelationPackageValid(branchTable, branchWords);
    if (varCount <= 0 || varCount > 128 || (!relationProgram && branchWords % 2 != 0)
            || opWords % 3 != 0) {
        atomicExch(statusOut, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
        return;
    }

    const int stateIndex = current[idx];
    if (stateIndex < 0 || stateIndex >= maxStates) {
        atomicExch(statusOut, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
        return;
    }

    long long currentRoots[128];
    long long tempRoots[128];
    long long localRoots[64];
    long long enumSets[32];
    int enumVars[32];
    int enumLocals[32];
    int enumSizes[32];
    for (int i = 0; i < varCount; i++) currentRoots[i] = stateRoots[(size_t) stateIndex * varCount + i];

    int status = GPU_TLA_SUCC_STATUS_OK;
    if (relationProgram) {
        GpuTlaRelationCursor cursor;
        status = gpuTlaRelationCursorInit(&cursor, branchTable, branchWords,
                (int) branchTable[2], currentRoots, varCount);
        while (status == GPU_TLA_SUCC_STATUS_OK) {
            bool produced = false;
            status = gpuTlaNextRelationCandidate<HasCalls>(branchTable, branchWords, opTable, opWords,
                    exprProgram, exprStarts, exprLens, heap, varCount, heapTop, heapWords,
                    &cursor, true, tempRoots, &produced);
            if (status != GPU_TLA_SUCC_STATUS_OK || !produced) break;
            atomicAdd(generated, 1ULL);
            const unsigned long long fp = gpuTlaStateFingerprint(heap, tempRoots, varCount);
            if (!genericInsertFingerprint(visited, hashCapacity, (long) fp, overflow)) continue;
            const int pos = atomicAdd(stateCount, 1);
            if (pos >= maxStates) {
                atomicExch(overflow, 1);
                status = GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED;
                break;
            }
            for (int v = 0; v < varCount; v++) {
                allStateRoots[(size_t) pos * varCount + v] = (int) tempRoots[v];
            }
            const int nextPos = atomicAdd(nextSize, 1);
            if (nextPos >= maxStates) {
                atomicExch(overflow, 1);
                status = GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED;
                break;
            }
            next[nextPos] = pos;
        }
        if (status == GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW) atomicExch(statusOut, status);
        else if (status != GPU_TLA_SUCC_STATUS_OK) atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, status);
        return;
    }
    const int branchCount = branchWords / 2;
    for (int b = 0; b < branchCount && status == GPU_TLA_SUCC_STATUS_OK; b++) {
        const int opStart = (int) branchTable[2 * b];
        const int opCount = (int) branchTable[2 * b + 1];
        if (opStart < 0 || opCount < 0 || (opStart + opCount) * 3 > opWords) {
            status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
            break;
        }

        if (gpuTlaBranchHasNestedEnum(opTable, opStart, opCount)) {
            GpuTlaNestedCursor cursor;
            gpuTlaNestedCursorInit(&cursor);
            while (status == GPU_TLA_SUCC_STATUS_OK) {
                bool produced = false;
                status = gpuTlaNextNestedCandidate<HasCalls>(opTable, opStart, opCount,
                        exprProgram, exprStarts, exprLens, heap, currentRoots, varCount,
                        heapTop, heapWords, &cursor, tempRoots, localRoots, &produced);
                if (status != GPU_TLA_SUCC_STATUS_OK || !produced) break;
                atomicAdd(generated, 1ULL);
                const unsigned long long fp = gpuTlaStateFingerprint(heap, tempRoots, varCount);
                if (!genericInsertFingerprint(visited, hashCapacity, (long) fp, overflow)) continue;
                const int pos = atomicAdd(stateCount, 1);
                if (pos >= maxStates) {
                    atomicExch(overflow, 1);
                    atomicExch(statusOut, GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED);
                    status = GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED;
                    break;
                }
                for (int v = 0; v < varCount; v++) {
                    allStateRoots[(size_t) pos * varCount + v] = (int) tempRoots[v];
                }
                const int nextPos = atomicAdd(nextSize, 1);
                if (nextPos >= maxStates) {
                    atomicExch(overflow, 1);
                    atomicExch(statusOut, GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED);
                    status = GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED;
                    break;
                }
                next[nextPos] = pos;
            }
            if (status != GPU_TLA_SUCC_STATUS_OK) {
                if (status == GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW) atomicExch(statusOut, status);
                else atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, status);
                break;
            }
            continue;
        }

        for (int i = 0; i < varCount; i++) tempRoots[i] = currentRoots[i];
        for (int i = 0; i < 64; i++) localRoots[i] = -1LL;
        int enumCount = 0;
        bool emptyBranch = false;

        for (int i = 0; i < opCount; i++) {
            const int rec = 3 * (opStart + i);
            const int op = (int) opTable[rec];
            const int var = (int) opTable[rec + 1];
            const int expr = (int) opTable[rec + 2];
            if (op != GPU_TLA_SUCC_ENUM && op != GPU_TLA_SUCC_ENUM_LOCAL) continue;
            if (enumCount >= 32 || var < 0 || (op == GPU_TLA_SUCC_ENUM ? var >= varCount : var >= 64) || expr < 0) {
                status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
                break;
            }
            long long setOffset = -1LL;
            long long boolOut = 0LL;
            const int evalStatus = gpuTlaEvalExprRef<HasCalls>(exprProgram, exprStarts, exprLens, expr, heap,
                    currentRoots, tempRoots, varCount, localRoots, 64, &setOffset, &boolOut, heapTop, heapWords);
            if (evalStatus != GPU_TLA_IR_STATUS_OK || setOffset < 0) {
                if (gpuTlaPublishEvalStatus(statusOut, evalStatus) == GPU_TLA_SUCC_STATUS_OK) {
                    printf("generic resident eval failed: phase=enum state=%d branch=%d opIndex=%d succOp=%d var=%d expr=%d irStatus=%d offset=%lld bool=%lld\n",
                            stateIndex, b, i, op, var, expr, evalStatus, setOffset, boolOut);
                }
                status = gpuTlaSuccStatusForEval(evalStatus);
                break;
            }
            GpuTlaValueRef setRef;
            setRef.heap = heap;
            setRef.offset = (int) setOffset;
            int size = 0;
            if (!gpuTlaEnumSize(setRef, &size)) {
                status = GPU_TLA_SUCC_STATUS_UNSUPPORTED_ENUM;
                break;
            }
            if (size == 0) {
                emptyBranch = true;
                break;
            }
            enumSets[enumCount] = setOffset;
            enumVars[enumCount] = var;
            enumLocals[enumCount] = op == GPU_TLA_SUCC_ENUM_LOCAL ? 1 : 0;
            enumSizes[enumCount] = size;
            enumCount++;
        }
        if (status != GPU_TLA_SUCC_STATUS_OK || emptyBranch) continue;

        long long combinations = 1LL;
        for (int i = 0; i < enumCount; i++) {
            combinations *= enumSizes[i];
            if (combinations < 0) {
                status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
                break;
            }
        }
        if (status != GPU_TLA_SUCC_STATUS_OK) break;

        for (long long combo = 0; combo < combinations; combo++) {
            for (int i = 0; i < varCount; i++) tempRoots[i] = currentRoots[i];
        for (int i = 0; i < 64; i++) localRoots[i] = -1LL;
            long long q = combo;
            for (int e = 0; e < enumCount; e++) {
                const int choice = (int) (q % enumSizes[e]);
                q /= enumSizes[e];
                GpuTlaValueRef setRef;
                setRef.heap = heap;
                setRef.offset = (int) enumSets[e];
                int choiceOffset = -1;
                if (!gpuTlaEnumChoiceOffset(heap, heapTop, heapWords, setRef, choice, &choiceOffset)) {
                    if (atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_EVAL_FAILED) == GPU_TLA_SUCC_STATUS_OK) {
                        printf("generic resident eval failed: phase=choice state=%d branch=%d enumIndex=%d choice=%d setOffset=%lld\n",
                                stateIndex, b, e, choice, enumSets[e]);
                    }
                    status = GPU_TLA_SUCC_STATUS_EVAL_FAILED;
                    break;
                }
                if (enumLocals[e]) localRoots[enumVars[e]] = choiceOffset;
                else tempRoots[enumVars[e]] = choiceOffset;
            }
            if (status != GPU_TLA_SUCC_STATUS_OK) break;

            bool keep = true;
            for (int i = 0; i < opCount && keep; i++) {
                const int rec = 3 * (opStart + i);
                const int op = (int) opTable[rec];
                const int var = (int) opTable[rec + 1];
                const int expr = (int) opTable[rec + 2];
                if (op == GPU_TLA_SUCC_ENUM || op == GPU_TLA_SUCC_ENUM_LOCAL) continue;
                if (expr < 0) {
                    status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
                    keep = false;
                    break;
                }
                long long valueOffset = -1LL;
                long long boolOut = 0LL;
                const int evalStatus = gpuTlaEvalExprRef<HasCalls>(exprProgram, exprStarts, exprLens, expr, heap,
                        currentRoots, tempRoots, varCount, localRoots, 64, &valueOffset, &boolOut, heapTop, heapWords,
                        op == GPU_TLA_SUCC_ASSIGN);
                if (evalStatus != GPU_TLA_IR_STATUS_OK) {
                    if (gpuTlaPublishEvalStatus(statusOut, evalStatus) == GPU_TLA_SUCC_STATUS_OK) {
                        printf("generic resident eval failed: phase=apply state=%d branch=%d opIndex=%d succOp=%d var=%d expr=%d irStatus=%d offset=%lld bool=%lld\n",
                                stateIndex, b, i, op, var, expr, evalStatus, valueOffset, boolOut);
                    }
                    status = gpuTlaSuccStatusForEval(evalStatus);
                    keep = false;
                    break;
                }
                if (op == GPU_TLA_SUCC_ASSIGN) {
                    if (var < 0 || var >= varCount || valueOffset < 0) {
                        status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
                        keep = false;
                        break;
                    }
                    tempRoots[var] = valueOffset;
                } else if (op == GPU_TLA_SUCC_FILTER) {
                    keep = boolOut != 0LL;
                } else {
                    status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
                    keep = false;
                    break;
                }
            }
            if (!keep || status != GPU_TLA_SUCC_STATUS_OK) continue;

            atomicAdd(generated, 1ULL);
            const unsigned long long fp = gpuTlaStateFingerprint(heap, tempRoots, varCount);
            if (!genericInsertFingerprint(visited, hashCapacity, (long) fp, overflow)) continue;
            const int pos = atomicAdd(stateCount, 1);
            if (pos >= maxStates) {
                atomicExch(overflow, 1);
                atomicExch(statusOut, GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED);
                continue;
            }
            for (int v = 0; v < varCount; v++) allStateRoots[(size_t) pos * varCount + v] = (int) tempRoots[v];
            const int nextPos = atomicAdd(nextSize, 1);
            if (nextPos >= maxStates) {
                atomicExch(overflow, 1);
                atomicExch(statusOut, GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED);
                continue;
            }
            next[nextPos] = pos;
        }
    }

    if (status == GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW) {
        atomicExch(statusOut, status);
    } else if (status != GPU_TLA_SUCC_STATUS_OK) {
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, status);
    }
}


__global__ void genericResidentGraphControlKernel(GenericResidentGraphControl* ctl,
        cudaGraphConditionalHandle handle) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int nextSize = ctl->nextSize ? *(ctl->nextSize) : 0;
    const int status = ctl->status ? *(ctl->status) : GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
    const int overflow = ctl->overflow ? *(ctl->overflow) : 1;
    int* tmp = ctl->current;
    ctl->current = ctl->next;
    ctl->next = tmp;
    ctl->currentSize = nextSize;
    ctl->depth++;
    const unsigned int keepGoing = (nextSize > 0 && status == 0 && overflow == 0 && ctl->depth < ctl->maxDepth) ? 1U : 0U;
    cudaGraphSetConditional(handle, keepGoing);
}

extern "C"
JNIEXPORT void JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_semanticBackendPrepare(
        JNIEnv* env, jclass, jboolean enabled, jint modelCount,
        jint permutationCount, jintArray permutationMapArray,
        jlongArray modelStringArray, jintArray modelTypeArray,
        jlongArray stringIdArray, jintArray stringTokenArray,
        jintArray stringOffsetArray, jcharArray stringCharArray,
        jlong fpPolynomial, jint visitedPageShift,
        jint invariantExprFirst, jintArray invariantOrdinalArray,
        jint snapshotInvariantOrdinal, jint opsVariable,
        jint noValModelIndex, jint snapshotCacheEntries,
        jlong operationFieldId, jlong keyFieldId, jlong valueFieldId,
        jlong readStringId, jlong writeStringId) {
    if (gGenericHeap != NULL || gSemanticIdentityPrepared) {
        gpuCsrCycleInvalid(env, "cannot replace active or prepared checked GPU metadata; cleanup required");
        return;
    }
    gSemanticPendingIdentityMode = 0;
    gSemanticIdentityPrepared = false;
    gSemanticPendingEnabled = false;
    gSemanticPendingPermutations.clear();
    gSemanticPendingModelStrings.clear();
    gSemanticPendingModelTypes.clear();
    gSemanticPendingStringIds.clear();
    gSemanticPendingStringTokens.clear();
    gSemanticPendingStringOffsets.clear();
    gSemanticPendingStringChars.clear();
    gSemanticPendingInvariantOrdinals.clear();
    gSemanticPendingSnapshotOrdinal = -1;
    gSemanticPendingOpsVariable = -1;
    gSemanticPendingNoValModel = -1;
    gSemanticPendingSnapshotCacheCapacity = 0;
    if (enabled != JNI_TRUE) return;

    const int permutations = permutationMapArray == NULL ? -1
            : env->GetArrayLength(permutationMapArray);
    const int modelStrings = modelStringArray == NULL ? -1
            : env->GetArrayLength(modelStringArray);
    const int modelTypes = modelTypeArray == NULL ? -1
            : env->GetArrayLength(modelTypeArray);
    const int stringIds = stringIdArray == NULL ? -1
            : env->GetArrayLength(stringIdArray);
    const int stringTokens = stringTokenArray == NULL ? -1
            : env->GetArrayLength(stringTokenArray);
    const int stringOffsets = stringOffsetArray == NULL ? -1
            : env->GetArrayLength(stringOffsetArray);
    const int stringChars = stringCharArray == NULL ? -1
            : env->GetArrayLength(stringCharArray);
    const int invariantCount = invariantOrdinalArray == NULL ? -1
            : env->GetArrayLength(invariantOrdinalArray);
    bool valid = modelCount >= 0 && permutationCount > 0
            && (long long) permutations == (long long) modelCount * permutationCount
            && modelStrings == modelCount && modelTypes == modelCount
            && stringIds > 0 && stringTokens == stringIds
            && stringOffsets == stringIds + 1 && stringChars >= 0
            && invariantCount >= 0 && fpPolynomial != 0
            && visitedPageShift >= 12 && visitedPageShift <= 24
            && snapshotCacheEntries >= 0
            && (snapshotCacheEntries == 0
                    || (snapshotCacheEntries & (snapshotCacheEntries - 1)) == 0)
            && (snapshotInvariantOrdinal < 0
                    || (opsVariable >= 0 && noValModelIndex >= 0
                            && noValModelIndex < modelCount));
    if (valid) {
        gSemanticPendingPermutations.resize(permutations);
        gSemanticPendingModelStrings.resize(modelStrings);
        gSemanticPendingModelTypes.resize(modelTypes);
        gSemanticPendingStringIds.resize(stringIds);
        gSemanticPendingStringTokens.resize(stringTokens);
        gSemanticPendingStringOffsets.resize(stringOffsets);
        gSemanticPendingStringChars.resize(stringChars);
        gSemanticPendingInvariantOrdinals.resize(invariantCount);
        if (permutations > 0) env->GetIntArrayRegion(permutationMapArray, 0, permutations,
                reinterpret_cast<jint*>(gSemanticPendingPermutations.data()));
        if (modelStrings > 0) env->GetLongArrayRegion(modelStringArray, 0, modelStrings,
                reinterpret_cast<jlong*>(gSemanticPendingModelStrings.data()));
        if (modelTypes > 0) env->GetIntArrayRegion(modelTypeArray, 0, modelTypes,
                reinterpret_cast<jint*>(gSemanticPendingModelTypes.data()));
        env->GetLongArrayRegion(stringIdArray, 0, stringIds,
                reinterpret_cast<jlong*>(gSemanticPendingStringIds.data()));
        env->GetIntArrayRegion(stringTokenArray, 0, stringTokens,
                reinterpret_cast<jint*>(gSemanticPendingStringTokens.data()));
        env->GetIntArrayRegion(stringOffsetArray, 0, stringOffsets,
                reinterpret_cast<jint*>(gSemanticPendingStringOffsets.data()));
        if (stringChars > 0) {
            env->GetCharArrayRegion(stringCharArray, 0, stringChars,
                    reinterpret_cast<jchar*>(
                            gSemanticPendingStringChars.data()));
        }
        if (invariantCount > 0) {
            env->GetIntArrayRegion(invariantOrdinalArray, 0, invariantCount,
                    reinterpret_cast<jint*>(
                            gSemanticPendingInvariantOrdinals.data()));
        }
        valid = !env->ExceptionCheck()
                && gSemanticPendingStringOffsets.front() == 0
                && gSemanticPendingStringOffsets.back() == stringChars;
        for (int i = 0; valid && i < stringIds; i++) {
            valid = gSemanticPendingStringOffsets[i] >= 0
                    && gSemanticPendingStringOffsets[i]
                            <= gSemanticPendingStringOffsets[i + 1];
        }
        for (int i = 0; valid && i < permutations; i++) {
            valid = gSemanticPendingPermutations[i] >= 0
                    && gSemanticPendingPermutations[i] < modelCount;
        }
    }
    if (!valid) {
        gSemanticPendingPermutations.clear();
        gSemanticPendingModelStrings.clear();
        gSemanticPendingModelTypes.clear();
        gSemanticPendingStringIds.clear();
        gSemanticPendingStringTokens.clear();
        gSemanticPendingStringOffsets.clear();
        gSemanticPendingStringChars.clear();
        gSemanticPendingInvariantOrdinals.clear();
        if (!env->ExceptionCheck()) {
            jclass cls = env->FindClass("java/lang/IllegalArgumentException");
            if (cls != NULL) env->ThrowNew(cls,
                    "invalid checked GPU semantic backend descriptor");
        }
        return;
    }
    gSemanticPendingModelCount = modelCount;
    gSemanticPendingPermutationCount = permutationCount;
    gSemanticPendingPageShift = visitedPageShift;
    gSemanticPendingFpPolynomial = (unsigned long long) fpPolynomial;
    gSemanticPendingInvariantExprFirst = invariantExprFirst;
    gSemanticPendingSnapshotOrdinal = snapshotInvariantOrdinal;
    gSemanticPendingOpsVariable = opsVariable;
    gSemanticPendingNoValModel = noValModelIndex;
    gSemanticPendingSnapshotCacheCapacity = snapshotCacheEntries;
    gSemanticPendingOperationField = (unsigned long long) operationFieldId;
    gSemanticPendingKeyField = (unsigned long long) keyFieldId;
    gSemanticPendingValueField = (unsigned long long) valueFieldId;
    gSemanticPendingReadString = (unsigned long long) readStringId;
    gSemanticPendingWriteString = (unsigned long long) writeStringId;
    gSemanticPendingEnabled = true;
}

extern "C"
JNIEXPORT void JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_genericFrontierInit(JNIEnv* env, jclass,
        jint maxStates, jint varCount, jint heapWords, jint hashCapacity, jint stackBytes, jboolean gcEnabled,
        jint gcThresholdPercent, jint gcMaxSkippedLayers, jint batchStates, jint frontierMode,
        jint gpuOutputHeapWords, jint gpuOutputMaxStates,
        jint gpuInputMaxStates, jint gpuShareCapacity,
        jint gpuJavaBatchBytes, jint edgeCapacity, jint actionPropertyExprFirst,
        jint actionPropertyExprCount, jint livenessActionExprFirst,
        jint livenessActionExprCount, jlong livenessWeakFairMask,
        jintArray stateLabelKindsArray,
        jintArray stateLabelOperandsArray,
        jboolean captureEdges,
        jboolean compactEdges,
        jboolean captureStuttering, jboolean checkDeadlock) {
    // Consume the pending identity exactly once. Cleanup clears pending/active
    // state on every other path, including zero-dimension cleanup and failure.
    const bool prepared = gSemanticIdentityPrepared;
    const int identityMode = gSemanticPendingIdentityMode;
    const int sortStride = gPendingFingerprintSortStride;
    const bool traversalTrace = gPendingFingerprintTraversalTrace;
    freeGenericResidentGpu();
    if (maxStates <= 0 || varCount <= 0 || varCount > 128 || heapWords <= 0) return;
    if (gSemanticPendingEnabled && !prepared) {
        gpuCsrCycleInvalid(env, "checked GPU initialization requires pre-allocation identity/layout ABI v1; incompatible JAR/.so");
        return;
    }
    gSemanticIdentityMode = identityMode;
    gLegacy64KeyOnly = identityMode == 1
            && checkedOptionEnabled("TLC_GPU_CHECKED_LEGACY64_KEY_ONLY");
    gSemanticIdentityConfigured = gSemanticPendingEnabled;
    gGenericMaxStates = (int) maxStates;
    gGenericVarCount = (int) varCount;
    gGenericHeapWords = (int) heapWords;
    gGenericBaseHeapWords = 0;
    gGenericHashCapacity = hashCapacity > 0 ? nextPow2Int((int) hashCapacity) : nextPow2Int(gGenericMaxStates * 2);
    gGenericGpuSegmented = frontierMode == 2;
    gGenericSegmented = frontierMode != 0;
    if (identityMode == GPU_IDENTITY_NEW_LEGACY64 && !gGenericGpuSegmented) {
        gpuCsrCycleInvalid(env, "new-legacy64 identity requires gpu-segmented");
        freeGenericResidentGpu();
        return;
    }
    gGenericGcEnabled = frontierMode == 1 || (frontierMode == 0 && gcEnabled == JNI_TRUE);
    gGenericGcThresholdPercent = gcThresholdPercent < 10 ? 10
            : (gcThresholdPercent > 95 ? 95 : (int) gcThresholdPercent);
    gGenericGcMaxSkippedLayers = gcMaxSkippedLayers < 0 ? 0 : (int) gcMaxSkippedLayers;
    gGenericBatchStates = batchStates < 1024 ? 1024 : (int) batchStates;
    gGpuOutputHeapWords = gpuOutputHeapWords > 0 ? (int) gpuOutputHeapWords : 0;
    gGpuOutputMaxStates = gpuOutputMaxStates > 0 ? (int) gpuOutputMaxStates : 0;
    gGpuSourceCapacity = gpuInputMaxStates > 0
            ? std::min(gGenericMaxStates, (int) gpuInputMaxStates)
            : gGenericMaxStates;
    if ((sortStride || traversalTrace) && (!gSemanticPendingEnabled || !gGenericGpuSegmented
            || identityMode == 1 || identityMode == GPU_IDENTITY_NEW_LEGACY64)) {
        gpuCsrCycleInvalid(env, "requested GPU fingerprint traversal requires checked semantic gpu-segmented with fp64-digest or normalized64");
        freeGenericResidentGpu();
        return;
    }
    gInvariantLanes = gGenericGpuSegmented && !gSemanticPendingInvariantOrdinals.empty()
            ? std::min({8192, gGenericBatchStates, gGpuSourceCapacity,
                    (2147483647 - gGenericHeapWords) / invariantSliceWords,
                    std::max(1, gGenericHeapWords / invariantSliceWords / 4)}) : 0;
    const int sortSlots = sortStride ? std::max(gGenericBatchStates, gGpuSourceCapacity) : 0;
    size_t sortBytes = 0;
    if (!semanticAddSize(&sortBytes, (size_t) sortStride, sizeof(int))
            || (sortSlots && sortBytes > SIZE_MAX / (size_t) sortSlots)) {
        gpuCsrCycleInvalid(env, "GPU fingerprint presort workspace size overflow");
        freeGenericResidentGpu();
        return;
    }
    sortBytes *= (size_t) sortSlots;
    gGpuShareCapacity = gpuShareCapacity > 0 ? nextPow2Int((int) gpuShareCapacity) : 0;
    gGpuJavaBatchBytes = gpuJavaBatchBytes >= 1048576
            ? (int) gpuJavaBatchBytes : 64 * 1024 * 1024;
    gGpuCaptureEdges = captureEdges == JNI_TRUE;
    gGpuCompactEdges = compactEdges == JNI_TRUE;
    gGpuCaptureStuttering = captureStuttering == JNI_TRUE;
    gGpuCheckDeadlock = checkDeadlock == JNI_TRUE;
    gGpuEdgeCapacity = edgeCapacity > 0 ? (int) edgeCapacity : 0;
    gGpuActionPropertyExprFirst = (int) actionPropertyExprFirst;
    gGpuActionPropertyExprCount = actionPropertyExprCount > 0
            ? (int) actionPropertyExprCount : 0;
    gGpuLivenessActionExprFirst = (int) livenessActionExprFirst;
    gGpuLivenessActionExprCount = livenessActionExprCount > 0
            ? (int) livenessActionExprCount : 0;
    gGpuLivenessWeakFairMask = (unsigned long long) livenessWeakFairMask;
    const int stateLabelKindCount = stateLabelKindsArray == NULL ? 0
            : env->GetArrayLength(stateLabelKindsArray);
    const int stateLabelOperandCount = stateLabelOperandsArray == NULL ? 0
            : env->GetArrayLength(stateLabelOperandsArray);
    if (stateLabelKindCount != stateLabelOperandCount
            || stateLabelKindCount > 64) {
        jclass errorClass = env->FindClass("java/lang/IllegalArgumentException");
        if (errorClass != NULL) env->ThrowNew(errorClass,
                "invalid checked GPU liveness state-label layout");
        freeGenericResidentGpu();
        return;
    }
    gGpuStateLabelCount = stateLabelKindCount;
    resetGenericTransferStats();
    const size_t requestedStackBytes = stackBytes < 4096 ? 4096 : (size_t) stackBytes;
    cudaError_t stackErr = cudaDeviceSetLimit(cudaLimitStackSize, requestedStackBytes);
    if (stackErr != cudaSuccess) {
        char message[192];
        snprintf(message, sizeof(message), "failed to configure generic GPU thread stack: %s",
                cudaGetErrorString(stackErr));
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, message);
        freeGenericResidentGpu();
        return;
    }
    size_t preflightFreeBytes = 0;
    size_t preflightTotalBytes = 0;
    const cudaError_t memoryInfoErr = cudaMemGetInfo(&preflightFreeBytes, &preflightTotalBytes);
    if (memoryInfoErr == cudaSuccess) {
        size_t heapBytes = 0;
        size_t rootsBytes = 0;
        size_t scanBytes = 0;
        size_t frontierBytes = 0;
        size_t visitedBytes = 0;
        const size_t requestedBytes = genericResidentAllocationBytes(&heapBytes, &rootsBytes,
                &scanBytes, &frontierBytes, &visitedBytes);
        if (requestedBytes == SIZE_MAX) {
            freeGenericResidentGpu();
            gpuCsrCycleInvalid(env, "invalid or overflowing checked GPU resident allocation layout");
            return;
        }
        size_t modeBytes = 0;
        if (gGenericGpuSegmented) {
            const size_t acceptedRoots = (size_t) gGenericMaxStates * gGenericVarCount * sizeof(int);
            const size_t acceptedIndices = (size_t) gGenericMaxStates * sizeof(int);
            const size_t outputRoots = (size_t) gGpuOutputMaxStates * gGenericVarCount * sizeof(int);
            const size_t outputHeap = (size_t) gGpuOutputHeapWords * sizeof(long long);
            const size_t shareTables = (size_t) gGpuShareCapacity * 4U * sizeof(int);
            modeBytes = acceptedRoots + acceptedIndices + sizeof(int)
                    + 2U * (2U * outputRoots + outputHeap + 4U * sizeof(int)
                            + 2U * sizeof(unsigned long long))
                    + shareTables + 2U * sizeof(unsigned long long);
            if (gGpuCaptureEdges || gGpuActionPropertyExprCount > 0
                    || gGpuCheckDeadlock
                    || (gSemanticPendingEnabled
                            && (!gSemanticPendingInvariantOrdinals.empty()
                                    || gSemanticPendingSnapshotOrdinal >= 0))) {
                modeBytes += (size_t) gGpuEdgeCapacity
                                * GPU_CHECKED_EDGE_RECORD_WORDS
                                * sizeof(long long)
                        + (gGpuCompactEdges
                                ? (size_t) gGpuEdgeCapacity
                                        * GPU_CHECKED_EDGE_RECORD_WORDS
                                        * sizeof(long long)
                                        + sizeof(GpuCheckedEdgeControl)
                                : 0U)
                        + (gGpuCompactEdges ? 0U
                                : (size_t) gGpuEdgeCapacity * gGenericVarCount
                                        * sizeof(int))
                        + (size_t) gGpuSourceCapacity * sizeof(int)
                        + (size_t) gGpuSourceCapacity
                                * sizeof(unsigned long long)
                        + (size_t) gGpuStateLabelCount * 2U * sizeof(int)
                        + sizeof(GpuCheckedEdgeControl) + 4U * sizeof(int);
                if (gGpuCompactEdges) {
                    const size_t csrBytes = gpuCsrPacketBytes(
                            gGpuSourceCapacity, gGpuEdgeCapacity);
                    modeBytes += 2U * csrBytes;
                }
            }
        }
        size_t totalRequestedBytes = requestedBytes;
        if (!semanticAddSize(&totalRequestedBytes, 1, modeBytes)
                || !semanticAddSize(&totalRequestedBytes, 1, sortBytes)) {
            freeGenericResidentGpu();
            gpuCsrCycleInvalid(env, "checked GPU resident preflight size overflow");
            return;
        }
        if (totalRequestedBytes > preflightFreeBytes) {
            genericResidentThrowPreflightError(env, totalRequestedBytes, preflightFreeBytes, preflightTotalBytes,
                    heapBytes, rootsBytes, scanBytes, frontierBytes, visitedBytes);
            freeGenericResidentGpu();
            return;
        }
    }

    cudaError_t allocationErr = cudaSuccess;
    const char* allocationName = "heap";
    if ((allocationErr = cudaMemcpyToSymbol(dInvariantLanes, &gInvariantLanes, sizeof(int))) != cudaSuccess) goto allocation_failed;
    if ((allocationErr = cudaMalloc(&gGenericHeap, ((size_t) gGenericHeapWords + (size_t) gInvariantLanes * invariantSliceWords) * sizeof(long long))) != cudaSuccess) goto allocation_failed;
    allocationName = "compact heap";
    if (gGenericGcEnabled && (allocationErr = cudaMalloc(&gGenericCompactHeap, (size_t) gGenericHeapWords * sizeof(long long))) != cudaSuccess) goto allocation_failed;
    allocationName = "state roots";
    if ((allocationErr = cudaMalloc(&gGenericStateRoots, (size_t) gGenericMaxStates * gGenericVarCount * sizeof(int))) != cudaSuccess) goto allocation_failed;
    allocationName = "next state roots";
    if ((allocationErr = cudaMalloc(&gGenericNextStateRoots, (size_t) gGenericMaxStates * gGenericVarCount * sizeof(int))) != cudaSuccess) goto allocation_failed;
    allocationName = "compact scan sizes";
    if ((allocationErr = cudaMalloc(&gGenericCompactSizes, (size_t) gGenericMaxStates * sizeof(int))) != cudaSuccess) goto allocation_failed;
    allocationName = "compact scan offsets";
    if ((allocationErr = cudaMalloc(&gGenericCompactOffsets, (size_t) gGenericMaxStates * sizeof(int))) != cudaSuccess) goto allocation_failed;
    allocationName = "current frontier";
    if ((allocationErr = cudaMalloc(&gGenericCurrent, (size_t) gGenericMaxStates * sizeof(int))) != cudaSuccess) goto allocation_failed;
    allocationName = "next frontier";
    if ((allocationErr = cudaMalloc(&gGenericNext, (size_t) gGenericMaxStates * sizeof(int))) != cudaSuccess) goto allocation_failed;
    allocationName = "visited fingerprint table";
    if ((allocationErr = cudaMalloc(&gGenericVisited,
            gSemanticPendingEnabled ? sizeof(unsigned long long)
                    : (size_t) gGenericHashCapacity
                            * sizeof(unsigned long long))) != cudaSuccess) goto allocation_failed;
    allocationName = "frontier counters";
    if ((allocationErr = cudaMalloc(&gGenericCurrentSize, sizeof(int))) != cudaSuccess) goto allocation_failed;
    if ((allocationErr = cudaMalloc(&gGenericNextSize, sizeof(int))) != cudaSuccess) goto allocation_failed;
    if ((allocationErr = cudaMalloc(&gGenericStateCount, sizeof(int))) != cudaSuccess) goto allocation_failed;
    if ((allocationErr = cudaMalloc(&gGenericOverflow, sizeof(int))) != cudaSuccess) goto allocation_failed;
    if ((allocationErr = cudaMalloc(&gGenericStatus, sizeof(int))) != cudaSuccess) goto allocation_failed;
    if ((allocationErr = cudaMalloc(&gGenericHeapTop, sizeof(int))) != cudaSuccess) goto allocation_failed;
    if (gGenericGcEnabled && (allocationErr = cudaMalloc(&gGenericCompactHeapTop, sizeof(int))) != cudaSuccess) goto allocation_failed;
    if ((allocationErr = cudaMalloc(&gGenericGenerated, sizeof(unsigned long long))) != cudaSuccess) goto allocation_failed;
    if (gSemanticPendingEnabled) {
        allocationName = "checked semantic metadata and paged visited";
        if ((allocationErr = initializeSemanticRuntime()) != cudaSuccess) {
            goto allocation_failed;
        }
        allocationName = "fingerprint presort workspace and traversal configuration";
        if ((allocationErr = initializeFingerprintTraversal(sortStride, sortSlots, traversalTrace, sortBytes))
                != cudaSuccess) goto allocation_failed;
    }
    if (gGenericGpuSegmented) {
        allocationName = "GPU-segmented streams";
        if ((allocationErr = cudaStreamCreateWithFlags(&gGpuComputeStream, cudaStreamNonBlocking)) != cudaSuccess) goto allocation_failed;
        if ((allocationErr = cudaStreamCreateWithFlags(&gGpuCopyStream, cudaStreamNonBlocking)) != cudaSuccess) goto allocation_failed;
        if ((allocationErr = cudaStreamCreateWithFlags(&gGpuUploadStream, cudaStreamNonBlocking)) != cudaSuccess) goto allocation_failed;
        allocationName = "GPU-segmented accepted staging";
        if ((allocationErr = cudaMalloc(&gGpuAcceptedRoots,
                (size_t) gGenericMaxStates * gGenericVarCount * sizeof(int))) != cudaSuccess) goto allocation_failed;
        if ((allocationErr = cudaMalloc(&gGpuAcceptedIndices,
                (size_t) gGenericMaxStates * sizeof(int))) != cudaSuccess) goto allocation_failed;
        if ((allocationErr = cudaMalloc(&gGpuAcceptedCount, sizeof(int))) != cudaSuccess) goto allocation_failed;
        if (gGpuCaptureEdges || gGpuActionPropertyExprCount > 0
                || gGpuCheckDeadlock
                || (gSemanticPendingEnabled
                        && (!gSemanticPendingInvariantOrdinals.empty()
                                || gSemanticPendingSnapshotOrdinal >= 0))) {
            allocationName = "checked GPU edge staging";
            if (gGpuEdgeCapacity <= 0) {
                allocationErr = cudaErrorInvalidValue;
                goto allocation_failed;
            }
            if ((allocationErr = cudaMalloc(&gGpuEdgeRecords,
                    (size_t) gGpuEdgeCapacity * GPU_CHECKED_EDGE_RECORD_WORDS
                            * sizeof(long long))) != cudaSuccess) goto allocation_failed;
            if (gGpuCompactEdges
                    && (allocationErr = cudaMalloc(&gGpuEdgeRecordsAlt,
                            (size_t) gGpuEdgeCapacity
                                    * GPU_CHECKED_EDGE_RECORD_WORDS
                                    * sizeof(long long))) != cudaSuccess) {
                goto allocation_failed;
            }
            if (!gGpuCompactEdges
                    && (allocationErr = cudaMalloc(&gGpuEdgeRoots,
                            (size_t) gGpuEdgeCapacity * gGenericVarCount
                                    * sizeof(int))) != cudaSuccess) {
                goto allocation_failed;
            }
            if ((allocationErr = cudaMalloc(&gGpuEdgeCount,
                    sizeof(int))) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaMalloc(&gGpuSourceSuccessorCounts,
                    (size_t) gGpuSourceCapacity * sizeof(int))) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaMalloc(&gGpuPropertyViolationOrdinal,
                    sizeof(int))) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaMalloc(&gGpuFailureSource,
                    sizeof(int))) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaMalloc(&gGpuSourceActionEnabled,
                    (size_t) gGpuSourceCapacity
                            * sizeof(unsigned long long))) != cudaSuccess) {
                goto allocation_failed;
            }
            if (gGpuStateLabelCount > 0) {
                allocationName = "checked GPU liveness state labels";
                if ((allocationErr = cudaMalloc(&gGpuStateLabelKinds,
                        (size_t) gGpuStateLabelCount * sizeof(int)))
                        != cudaSuccess) goto allocation_failed;
                if ((allocationErr = cudaMalloc(&gGpuStateLabelOperands,
                        (size_t) gGpuStateLabelCount * sizeof(int)))
                        != cudaSuccess) goto allocation_failed;
                std::vector<jint> stateKinds(gGpuStateLabelCount);
                std::vector<jint> stateOperands(gGpuStateLabelCount);
                env->GetIntArrayRegion(stateLabelKindsArray, 0,
                        gGpuStateLabelCount, stateKinds.data());
                env->GetIntArrayRegion(stateLabelOperandsArray, 0,
                        gGpuStateLabelCount, stateOperands.data());
                if (env->ExceptionCheck()) goto allocation_failed;
                if ((allocationErr = cudaMemcpy(gGpuStateLabelKinds,
                        stateKinds.data(),
                        (size_t) gGpuStateLabelCount * sizeof(int),
                        cudaMemcpyHostToDevice)) != cudaSuccess) {
                    goto allocation_failed;
                }
                if ((allocationErr = cudaMemcpy(gGpuStateLabelOperands,
                        stateOperands.data(),
                        (size_t) gGpuStateLabelCount * sizeof(int),
                        cudaMemcpyHostToDevice)) != cudaSuccess) {
                    goto allocation_failed;
                }
            }
            if ((allocationErr = cudaMalloc(&gGpuEdgeControl,
                    sizeof(GpuCheckedEdgeControl))) != cudaSuccess) goto allocation_failed;
            if (gGpuCompactEdges
                    && (allocationErr = cudaMalloc(&gGpuEdgeControlAlt,
                            sizeof(GpuCheckedEdgeControl))) != cudaSuccess) {
                goto allocation_failed;
            }
            GpuCheckedEdgeControl edgeControl;
            edgeControl.records = gGpuEdgeRecords;
            edgeControl.cachedSourceFingerprints = NULL;
            edgeControl.cachedSourceIds = NULL;
            edgeControl.roots = gGpuEdgeRoots;
            edgeControl.count = gGpuEdgeCount;
            edgeControl.sourceSuccessorCounts = gGpuSourceSuccessorCounts;
            edgeControl.propertyViolationOrdinal = gGpuPropertyViolationOrdinal;
            edgeControl.failureSource = gGpuFailureSource;
            edgeControl.sourceActionEnabled = gGpuSourceActionEnabled;
            edgeControl.stateLabelKinds = gGpuStateLabelKinds;
            edgeControl.stateLabelOperands = gGpuStateLabelOperands;
            edgeControl.capacity = gGpuEdgeCapacity;
            edgeControl.sourceCapacity = gGpuSourceCapacity;
            edgeControl.varCount = gGenericVarCount;
            edgeControl.actionPropertyExprFirst = gGpuActionPropertyExprFirst;
            edgeControl.actionPropertyExprCount = gGpuActionPropertyExprCount;
            edgeControl.livenessActionExprFirst = gGpuLivenessActionExprFirst;
            edgeControl.livenessActionExprCount = gGpuLivenessActionExprCount;
            edgeControl.stateLabelCount = gGpuStateLabelCount;
            edgeControl.livenessWeakFairMask = gGpuLivenessWeakFairMask;
            edgeControl.captureEdges = gGpuCaptureEdges ? 1 : 0;
            edgeControl.compactEdges = gGpuCompactEdges ? 1 : 0;
            edgeControl.captureStuttering = gGpuCaptureStuttering ? 1 : 0;
            edgeControl.checkDeadlock = gGpuCheckDeadlock ? 1 : 0;
            if ((allocationErr = cudaMemcpy(gGpuEdgeControl, &edgeControl,
                    sizeof(GpuCheckedEdgeControl),
                    cudaMemcpyHostToDevice)) != cudaSuccess) goto allocation_failed;
            if (gGpuCompactEdges) {
                edgeControl.records = gGpuEdgeRecordsAlt;
                if ((allocationErr = cudaMemcpy(gGpuEdgeControlAlt,
                        &edgeControl, sizeof(GpuCheckedEdgeControl),
                        cudaMemcpyHostToDevice)) != cudaSuccess) {
                    goto allocation_failed;
                }
            }
        }
        allocationName = "GPU-segmented output buffers";
        if (gGpuCompactEdges) {
            gGpuCsrCapacityBytes = gpuCsrPacketBytes(gGpuSourceCapacity,
                    gGpuEdgeCapacity);
        }
        for (int i = 0; i < 2; i++) {
            const size_t packetBytes = (size_t) gGpuOutputHeapWords * sizeof(long long)
                    + (size_t) gGpuOutputMaxStates * gGenericVarCount * sizeof(int);
            if ((allocationErr = cudaMalloc(&gGpuOutputHeap[i],
                    packetBytes)) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaMalloc(&gGpuOutputRoots[i],
                    (size_t) gGpuOutputMaxStates * gGenericVarCount * sizeof(int))) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaMalloc(&gGpuOutputControl[i], 8U * sizeof(int))) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaHostAlloc((void**) &gGpuPinnedHeap[i],
                    packetBytes, cudaHostAllocDefault)) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaHostAlloc((void**) &gGpuPinnedControl[i],
                    8U * sizeof(int), cudaHostAllocDefault)) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaMalloc(&gGpuOutputShareHits[i],
                    sizeof(unsigned long long))) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaMalloc(&gGpuOutputShareMisses[i],
                    sizeof(unsigned long long))) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaEventCreateWithFlags(&gGpuComputeDone[i], cudaEventDisableTiming)) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaEventCreateWithFlags(&gGpuCopyDone[i], cudaEventDisableTiming)) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaEventCreateWithFlags(&gGpuInputReady[i], cudaEventDisableTiming)) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaEventCreateWithFlags(&gGpuInputConsumed[i], cudaEventDisableTiming)) != cudaSuccess) goto allocation_failed;
            if (gGpuCompactEdges
                    && (allocationErr = cudaMalloc(&gGpuCsrDevice[i],
                            gGpuCsrCapacityBytes)) != cudaSuccess) {
                goto allocation_failed;
            }
            if (gGpuCompactEdges
                    && (allocationErr = cudaHostAlloc(
                            (void**) &gGpuPinnedCsr[i],
                            gGpuCsrCapacityBytes,
                            cudaHostAllocDefault)) != cudaSuccess) {
                goto allocation_failed;
            }
            if (gGpuCompactEdges
                    && (allocationErr = cudaEventCreateWithFlags(
                            &gGpuEdgeCopyDone[i],
                            cudaEventDisableTiming)) != cudaSuccess) {
                goto allocation_failed;
            }
            if ((allocationErr = cudaEventRecord(gGpuCopyDone[i], gGpuCopyStream)) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaEventRecord(gGpuInputConsumed[i], gGpuComputeStream)) != cudaSuccess) goto allocation_failed;
            if (gGpuCompactEdges
                    && (allocationErr = cudaEventRecord(
                            gGpuEdgeCopyDone[i],
                            gGpuCopyStream)) != cudaSuccess) {
                goto allocation_failed;
            }
        }
        allocationName = "GPU-segmented sharing table";
        if ((allocationErr = cudaMalloc(&gGpuShareKeys,
                (size_t) gGpuShareCapacity * sizeof(int))) != cudaSuccess) goto allocation_failed;
        if ((allocationErr = cudaMalloc(&gGpuShareValues,
                (size_t) gGpuShareCapacity * sizeof(int))) != cudaSuccess) goto allocation_failed;
        if ((allocationErr = cudaMalloc(&gGpuShareSizes,
                (size_t) gGpuShareCapacity * sizeof(int))) != cudaSuccess) goto allocation_failed;
        if ((allocationErr = cudaMalloc(&gGpuShareOffsets,
                (size_t) gGpuShareCapacity * sizeof(int))) != cudaSuccess) goto allocation_failed;
        if ((allocationErr = cudaMalloc(&gGpuShareHits, sizeof(unsigned long long))) != cudaSuccess) goto allocation_failed;
        if ((allocationErr = cudaMalloc(&gGpuShareMisses, sizeof(unsigned long long))) != cudaSuccess) goto allocation_failed;
    }
    if ((allocationErr = cudaMemset(gGenericHeap, 0, (size_t) gGenericHeapWords * sizeof(long long))) != cudaSuccess) goto allocation_failed;
    if ((allocationErr = cudaMemset(gGenericStateRoots, 0, (size_t) gGenericMaxStates * gGenericVarCount * sizeof(int))) != cudaSuccess) goto allocation_failed;
    if ((allocationErr = cudaMemset(gGenericVisited, 0,
            gSemanticPendingEnabled ? sizeof(unsigned long long)
                    : (size_t) gGenericHashCapacity
                            * sizeof(unsigned long long))) != cudaSuccess) goto allocation_failed;
    if ((allocationErr = cudaMemset(gGenericCurrentSize, 0, sizeof(int))) != cudaSuccess) goto allocation_failed;
    if ((allocationErr = cudaMemset(gGenericNextSize, 0, sizeof(int))) != cudaSuccess) goto allocation_failed;
    if ((allocationErr = cudaMemset(gGenericStateCount, 0, sizeof(int))) != cudaSuccess) goto allocation_failed;
    if ((allocationErr = cudaMemset(gGenericOverflow, 0, sizeof(int))) != cudaSuccess) goto allocation_failed;
    if ((allocationErr = cudaMemset(gGenericStatus, 0, sizeof(int))) != cudaSuccess) goto allocation_failed;
    if ((allocationErr = cudaMemset(gGenericHeapTop, 0, sizeof(int))) != cudaSuccess) goto allocation_failed;
    if (gGenericGcEnabled && (allocationErr = cudaMemset(gGenericCompactHeapTop, 0, sizeof(int))) != cudaSuccess) goto allocation_failed;
    if ((allocationErr = cudaMemset(gGenericGenerated, 0, sizeof(unsigned long long))) != cudaSuccess) goto allocation_failed;
    if (gGenericGpuSegmented) {
        if ((allocationErr = cudaMemset(gGpuAcceptedCount, 0, sizeof(int))) != cudaSuccess) goto allocation_failed;
        if (gGpuEdgeControl != NULL) {
            if ((allocationErr = cudaMemset(gGpuEdgeCount, 0,
                    sizeof(int))) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaMemset(gGpuSourceSuccessorCounts, 0,
                    (size_t) gGpuSourceCapacity * sizeof(int))) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaMemset(gGpuPropertyViolationOrdinal, 0xff,
                    sizeof(int))) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaMemset(gGpuFailureSource, 0xff,
                    sizeof(int))) != cudaSuccess) goto allocation_failed;
            if ((allocationErr = cudaMemset(gGpuSourceActionEnabled, 0,
                    (size_t) gGpuSourceCapacity
                            * sizeof(unsigned long long))) != cudaSuccess) {
                goto allocation_failed;
            }
        }
        if ((allocationErr = cudaMemset(gGpuShareHits, 0, sizeof(unsigned long long))) != cudaSuccess) goto allocation_failed;
        if ((allocationErr = cudaMemset(gGpuShareMisses, 0, sizeof(unsigned long long))) != cudaSuccess) goto allocation_failed;
    }
    gGenericHostCurrentSize = 0;
    gGenericDepth = 0;
    gGenericPeakHeapWords = 0;
    gGenericLayersSinceGc = 0;
    gGenericLastLayerAllocatedWords = 0;
    gGenericGcCount = 0ULL;
    gGenericGcSkippedCount = 0ULL;
    gGenericSegmented = frontierMode != 0;
    gGenericHostFrontierSize = 0;
    gGenericSegmentSourceTop = 0;
    return;

allocation_failed:
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    const int failedMaxStates = gGenericMaxStates;
    const int failedVarCount = gGenericVarCount;
    const int failedHeapWords = gGenericHeapWords;
    const int failedHashCapacity = gGenericHashCapacity;
    cudaMemGetInfo(&freeBytes, &totalBytes);
    freeGenericResidentGpu();
    char message[256];
    snprintf(message, sizeof(message),
            "generic GPU resident initialization failed while allocating %s: %s (maxStates=%d, varCount=%d, heapWords=%d, hashCapacity=%d, CUDA free=%zuMiB/%zuMiB)",
            allocationName, cudaGetErrorString(allocationErr), failedMaxStates, failedVarCount, failedHeapWords,
            failedHashCapacity, freeBytes / (1024 * 1024), totalBytes / (1024 * 1024));
    jclass errorClass = env->FindClass("java/lang/RuntimeException");
    if (errorClass != NULL) env->ThrowNew(errorClass, message);
}

extern "C"
JNIEXPORT jlongArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_semanticValidationIdentityConfig(
        JNIEnv* env, jclass) {
    size_t stackBytes = 0;
    const cudaError_t error = cudaDeviceGetLimit(&stackBytes, cudaLimitStackSize);
    if (error != cudaSuccess || gSemanticNextStableId == NULL) {
        gpuCsrCycleInvalid(env, "identity config query requires an active CUDA backend");
        return NULL;
    }
    jlong values[] = {gSemanticIdentityMode, (jlong) stackBytes, gGenericHashCapacity,
            (jlong) gSemanticVisitedDigestPageHost.size()};
    jlongArray result = env->NewLongArray(4);
    if (result) env->SetLongArrayRegion(result, 0, 4, values);
    return result;
}

extern "C"
JNIEXPORT jint JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_semanticVisitedLayoutVersion(JNIEnv*, jclass) {
    return 1;
}

extern "C"
JNIEXPORT void JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_finiteStateDomainConfigure(
        JNIEnv* env, jclass, jlongArray heap, jintArray roots, jintArray starts) {
    if (!heap || !roots || !starts || gSemanticIdentityMode != GPU_IDENTITY_NEW_LEGACY64
            || !gGenericHeap || gSemanticIdentityStarted || gFiniteStateHeap) {
        gpuCsrCycleInvalid(env, "finite state plan requires a fresh mode 4 visited table");
        return;
    }
    const int heapWords = env->GetArrayLength(heap), entries = env->GetArrayLength(roots);
    const int variables = env->GetArrayLength(starts) - 1;
    if (heapWords <= 0 || heapWords > 262144 || entries <= 0 || entries > 8192
            || variables != gGenericVarCount || variables < 1 || variables > 128) {
        gpuCsrCycleInvalid(env, "invalid finite state plan dimensions");
        return;
    }
    std::vector<jlong> words(heapWords);
    std::vector<jint> offsets(entries), bounds(variables + 1);
    env->GetLongArrayRegion(heap, 0, heapWords, words.data());
    env->GetIntArrayRegion(roots, 0, entries, offsets.data());
    env->GetIntArrayRegion(starts, 0, variables + 1, bounds.data());
    if (env->ExceptionCheck()) return;
    bool valid = bounds[0] == 0 && bounds[variables] == entries;
    for (int i = 0; i < variables; ++i) valid &= bounds[i] >= 0 && bounds[i] < bounds[i + 1]
            && bounds[i + 1] <= entries && bounds[i + 1] - bounds[i] <= 64;
    for (const int offset : offsets) valid &= offset >= 0 && offset < heapWords;
    if (!valid) {
        gpuCsrCycleInvalid(env, "invalid finite state plan offsets");
        return;
    }
    cudaError_t error = cudaMalloc(&gFiniteStateHeap, heapWords * sizeof(jlong));
    if (error == cudaSuccess) error = cudaMalloc(&gFiniteStateRoots, entries * sizeof(jint));
    if (error == cudaSuccess) error = cudaMalloc(&gFiniteStateStarts, (variables + 1) * sizeof(jint));
    if (error == cudaSuccess) error = cudaMemcpy(gFiniteStateHeap, words.data(),
            heapWords * sizeof(jlong), cudaMemcpyHostToDevice);
    if (error == cudaSuccess) error = cudaMemcpy(gFiniteStateRoots, offsets.data(),
            entries * sizeof(jint), cudaMemcpyHostToDevice);
    if (error == cudaSuccess) error = cudaMemcpy(gFiniteStateStarts, bounds.data(),
            (variables + 1) * sizeof(jint), cudaMemcpyHostToDevice);
    const FiniteStateDictionary plan{gFiniteStateHeap, gFiniteStateRoots, gFiniteStateStarts, variables};
    const FiniteStateDomainFailure noFailure{-1, {}};
    if (error == cudaSuccess) error = cudaMemcpyToSymbol(dFiniteStateDomainFailure, &noFailure, sizeof(noFailure));
    if (error == cudaSuccess) error = cudaMemcpyToSymbol(dFiniteStateDictionary, &plan, sizeof(plan));
    if (error != cudaSuccess) {
        freeFiniteStateDictionary();
        gpuCsrCycleInvalid(env, cudaGetErrorString(error));
    }
}

extern "C"
JNIEXPORT void JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_semanticIdentityPrepare(
        JNIEnv* env, jclass, jint version, jint mode, jint layout) {
    if (version != 1 || !semanticIdentitySupported(mode) || layout != (semanticIdentitySingleKey(mode) ? 2 : 1)
            || !gSemanticPendingEnabled || gGenericHeap != NULL
            || gSemanticIdentityPrepared || gSemanticIdentityConfigured || gSemanticIdentityStarted
            || (mode != 0 && gSemanticPendingPermutationCount != 1)) {
        gpuCsrCycleInvalid(env, "invalid, repeated or incompatible pre-allocation GPU identity/layout v1");
        return;
    }
    gSemanticPendingIdentityMode = mode;
    gSemanticIdentityPrepared = true;
}

extern "C"
JNIEXPORT void JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_semanticTraversalPrepare(
        JNIEnv* env, jclass, jint stride, jboolean trace) {
    if (!gSemanticIdentityPrepared || gGenericHeap || gPendingFingerprintSortStride
            || gPendingFingerprintTraversalTrace || stride < 0 || stride > (1 << 20)
            || (!stride && trace != JNI_TRUE)) {
        gpuCsrCycleInvalid(env, "invalid or repeated GPU fingerprint traversal configuration");
        return;
    }
    gPendingFingerprintSortStride = stride;
    gPendingFingerprintTraversalTrace = trace == JNI_TRUE;
}

extern "C"
JNIEXPORT jlongArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_semanticTraversalStats(
        JNIEnv* env, jclass) {
    if (!gSemanticIdentityConfigured || !gGenericHeap) {
        gpuCsrCycleInvalid(env, "fingerprint traversal query requires an active semantic backend");
        return NULL;
    }
    unsigned long long hits[2] = {};
    if (gPendingFingerprintTraversalTrace && gpuCsrCycleError(env,
            cudaMemcpyFromSymbol(hits, dFingerprintTraversalHits, sizeof(hits)), "fingerprint traversal counters")) return NULL;
    jlong values[] = {gFingerprintSortStride != 0, gFingerprintSortSlots, gFingerprintSortStride,
            (jlong) gFingerprintSortSlots * gFingerprintSortStride * (jlong) sizeof(int),
            (jlong) hits[0], (jlong) hits[1]};
    jlongArray result = env->NewLongArray(6);
    if (result) env->SetLongArrayRegion(result, 0, 6, values);
    return result;
}

extern "C"
JNIEXPORT jlongArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_semanticVisitedLayout(
        JNIEnv* env, jclass, jint version) {
    if (version != 1) {
        gpuCsrCycleInvalid(env, "visited allocation query requires version 1");
        return NULL;
    }
    SemanticVisitedLayout layout = {};
    const bool active = gSemanticNextStableId != NULL;
    if (active && !semanticVisitedLayoutBytes(gGenericHashCapacity, gSemanticPendingPageShift,
            gSemanticIdentityMode, &layout)) {
        gpuCsrCycleInvalid(env, "active visited allocation layout is invalid");
        return NULL;
    }
    size_t freeBytes = 0, totalBytes = 0, stackBytes = 0;
    const cudaError_t error = cudaMemGetInfo(&freeBytes, &totalBytes);
    if (error != cudaSuccess || cudaDeviceGetLimit(&stackBytes, cudaLimitStackSize) != cudaSuccess) {
        gpuCsrCycleInvalid(env, "visited allocation query failed to read CUDA memory/stack limits");
        return NULL;
    }
    // Fields: version,active,mode,layout,capacity,shift,key/digest/ID pages,
    // key/digest/ID/pointer bytes,expected/actual visited bytes,digest ptr present,
    // allocation count,CUDA free,total,effective stack. Historical query is unchanged.
    jlong values[] = {1, active, gSemanticIdentityMode, active ? (layout.digestBytes == 0 ? 2 : 1) : 0,
            active ? gGenericHashCapacity : 0, gSemanticPendingPageShift,
            (jlong) gSemanticVisitedKeyPageHost.size(), (jlong) gSemanticVisitedDigestPageHost.size(),
            (jlong) gSemanticVisitedIdPageHost.size(), (jlong) layout.keyBytes, (jlong) layout.digestBytes,
            (jlong) layout.idBytes, (jlong) layout.pointerBytes, (jlong) layout.totalBytes,
            (jlong) gSemanticVisitedAllocatedBytes, gSemanticVisitedDigestPages != NULL,
            gSemanticVisitedAllocations, (jlong) freeBytes, (jlong) totalBytes, (jlong) stackBytes};
    jlongArray result = env->NewLongArray(20);
    if (result) env->SetLongArrayRegion(result, 0, 20, values);
    return result;
}

extern "C"
JNIEXPORT void JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_semanticIdentityConfigure(
        JNIEnv* env, jclass, jint mode) {
    if (!semanticIdentitySupported(mode) || !gSemanticPendingEnabled
            || gSemanticNextStableId == NULL || gGenericHeap == NULL
            || gSemanticIdentityConfigured || gSemanticIdentityStarted
            || (mode != 0 && (gSemanticPendingPermutationCount != 1 || gSemanticViewMode != 0))) {
        gpuCsrCycleInvalid(env, "invalid, incompatible or repeated GPU identity configuration");
        return;
    }
    const int value = mode;
    const cudaError_t error = cudaMemcpyToSymbol(dSemanticIdentityMode, &value, sizeof(value));
    if (error != cudaSuccess) {
        gpuCsrCycleInvalid(env, cudaGetErrorString(error));
        return;
    }
    gSemanticIdentityMode = value;
    gSemanticIdentityConfigured = true;
}

extern "C"
JNIEXPORT void JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_semanticViewConfigure(
        JNIEnv* env, jclass, jint version, jint mode, jint vars,
        jintArray variablesArray, jlongArray programArray, jlongArray constantsArray) {
    if (version != 1 || !gSemanticPendingEnabled || gGenericHeap == NULL
            || vars != gGenericVarCount || vars <= 0 || vars > 128
            || mode < 1 || mode > 3 || variablesArray == NULL
            || programArray == NULL || constantsArray == NULL || gSemanticViewMode != 0
            || gSemanticIdentityMode != 0) {
        gpuCsrCycleInvalid(env, "invalid or repeated GPU VIEW identity configuration (version 1 required)");
        return;
    }
    const int count = env->GetArrayLength(variablesArray);
    const int words = env->GetArrayLength(programArray);
    const int constants = env->GetArrayLength(constantsArray);
    if ((mode == 1 && count != 1) || (mode != 3 && (words != 0 || constants != 0))
            || (mode == 3 && (count != 0 || words < 2 || (words & 1) != 0
                    || gSemanticPendingPermutationCount != 1))
            || constants > gGenericHeapWords) {
        gpuCsrCycleInvalid(env, "invalid GPU VIEW projection/program shape or unsupported symmetry combination");
        return;
    }
    std::vector<int> projection(count);
    std::vector<long long> program(words);
    std::vector<long long> constantHeap(constants);
    env->GetIntArrayRegion(variablesArray, 0, count, projection.data());
    env->GetLongArrayRegion(programArray, 0, words, reinterpret_cast<jlong*>(program.data()));
    env->GetLongArrayRegion(constantsArray, 0, constants, reinterpret_cast<jlong*>(constantHeap.data()));
    if (env->ExceptionCheck()) return;
    for (int i = 0; i < count; i++) {
        if (projection[i] < 0 || projection[i] >= vars) {
            gpuCsrCycleInvalid(env, "GPU VIEW variable index is out of bounds");
            return;
        }
    }
    if (gpuTlaProgramHasCalls(program.data(), words)) {
        gpuCsrCycleInvalid(env, "recursive VIEW expressions are not yet supported");
        return;
    }
    for (int i = 0; i < words; i += 2) {
        if (program[i] < 1 || program[i] > GPU_TLA_IR_SET_TO_SEQ
                || program[i] == GPU_TLA_IR_LOAD_NEXT_VAR) {
            gpuCsrCycleInvalid(env, "GPU VIEW program has an invalid state opcode");
            return;
        }
    }
    cudaError_t error = semanticCopyVector(&gSemanticViewVariables, projection);
    if (error == cudaSuccess) error = semanticCopyVector(&gSemanticViewProgram, program);
#define VIEW_SYMBOL_COPY(symbol, value) \
    if (error == cudaSuccess) error = cudaMemcpyToSymbol(symbol, &(value), sizeof(value))
    VIEW_SYMBOL_COPY(dSemanticViewVariables, gSemanticViewVariables);
    VIEW_SYMBOL_COPY(dSemanticViewCount, count);
    VIEW_SYMBOL_COPY(dSemanticViewProgram, gSemanticViewProgram);
    VIEW_SYMBOL_COPY(dSemanticViewProgramWords, words);
    VIEW_SYMBOL_COPY(dSemanticViewHeapTop, gGenericHeapTop);
    VIEW_SYMBOL_COPY(dSemanticViewHeapWords, gGenericHeapWords);
    VIEW_SYMBOL_COPY(dSemanticViewMode, mode);
#undef VIEW_SYMBOL_COPY
    if (gpuCsrCycleError(env, error, "configure VIEW identity")) return;
    gSemanticViewMode = mode;
    gSemanticViewConstants.swap(constantHeap);
}

extern "C"
JNIEXPORT void JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_genericFrontierLoadInitial(JNIEnv* env, jclass,
        jlongArray heapArray, jlongArray rootsArray) {
    gSemanticIdentityStarted = true;
    if (gGenericHeap == NULL || gGenericStateRoots == NULL) return;
    const int heapLen = env->GetArrayLength(heapArray);
    const int rootsLen = env->GetArrayLength(rootsArray);
    if (heapLen <= 0 || heapLen > gGenericHeapWords || rootsLen != gGenericVarCount) return;
    if (gSemanticViewConstants.size() > (size_t) (gGenericHeapWords - heapLen)) {
        gpuCsrCycleInvalid(env, "GPU VIEW fixed constants exceed the initial heap capacity");
        return;
    }

    jlong* hHeapJ = env->GetLongArrayElements(heapArray, NULL);
    jlong* hRootsJ = env->GetLongArrayElements(rootsArray, NULL);
    long long* dRoots = NULL;
    cudaMemcpy(gGenericHeap, hHeapJ, (size_t) heapLen * sizeof(long long), cudaMemcpyHostToDevice);
    if (!gSemanticViewConstants.empty()) {
        cudaMemcpy(gGenericHeap + heapLen, gSemanticViewConstants.data(),
                gSemanticViewConstants.size() * sizeof(long long), cudaMemcpyHostToDevice);
    }
    cudaMalloc(&dRoots, (size_t) rootsLen * sizeof(long long));
    cudaMemcpy(dRoots, hRootsJ, (size_t) rootsLen * sizeof(long long), cudaMemcpyHostToDevice);
    cudaMemset(gGenericCurrentSize, 0, sizeof(int));
    cudaMemset(gGenericNextSize, 0, sizeof(int));
    cudaMemset(gGenericStateCount, 0, sizeof(int));
    cudaMemset(gGenericOverflow, 0, sizeof(int));
    cudaMemset(gGenericStatus, 0, sizeof(int));
    cudaMemset(gGenericHeapTop, 0, sizeof(int));
    const int initialTop = heapLen + (int) gSemanticViewConstants.size();
    if (gSemanticViewMode == 3) cudaMemcpy(gGenericHeapTop, &initialTop, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(gGenericGenerated, 0, sizeof(unsigned long long));
    if (gSemanticViewMode != 0) {
    if (gGenericHasCalls) {
genericResidentLoadInitialKernel<true, true><<<1, 1>>>(gGenericHeap, dRoots, rootsLen, gGenericStateRoots, gGenericCurrent,
            gGenericVisited, gGenericCurrentSize, gGenericStateCount, gGenericOverflow,
            gGenericHashCapacity, gGenericMaxStates);
} else {
genericResidentLoadInitialKernel<true><<<1, 1>>>(gGenericHeap, dRoots, rootsLen, gGenericStateRoots, gGenericCurrent,
            gGenericVisited, gGenericCurrentSize, gGenericStateCount, gGenericOverflow,
            gGenericHashCapacity, gGenericMaxStates);
}
    } else {
    if (gGenericHasCalls) {
genericResidentLoadInitialKernel<false, true><<<1, 1>>>(gGenericHeap, dRoots, rootsLen, gGenericStateRoots, gGenericCurrent,
            gGenericVisited, gGenericCurrentSize, gGenericStateCount, gGenericOverflow,
            gGenericHashCapacity, gGenericMaxStates);
} else {
genericResidentLoadInitialKernel<false><<<1, 1>>>(gGenericHeap, dRoots, rootsLen, gGenericStateRoots, gGenericCurrent,
            gGenericVisited, gGenericCurrentSize, gGenericStateCount, gGenericOverflow,
            gGenericHashCapacity, gGenericMaxStates);
}
    }
    cudaError_t loadLaunchErr = cudaGetLastError();
    cudaError_t loadSyncErr = cudaDeviceSynchronize();
    if (loadLaunchErr != cudaSuccess || loadSyncErr != cudaSuccess) {
        int status = 1000 + (loadLaunchErr != cudaSuccess ? (int) loadLaunchErr : (int) loadSyncErr);
        cudaMemcpy(gGenericStatus, &status, sizeof(int), cudaMemcpyHostToDevice);
    }
    cudaMemcpy(&gGenericHostCurrentSize, gGenericCurrentSize, sizeof(int), cudaMemcpyDeviceToHost);
    gGenericBaseHeapWords = heapLen;
    gGenericPeakHeapWords = heapLen;
    if (gGenericHeapTop && gSemanticViewMode != 3) cudaMemcpy(gGenericHeapTop, &heapLen, sizeof(int), cudaMemcpyHostToDevice);
    gGenericDepth = 0;
    cudaFree(dRoots);
    env->ReleaseLongArrayElements(heapArray, hHeapJ, JNI_ABORT);
    env->ReleaseLongArrayElements(rootsArray, hRootsJ, JNI_ABORT);
    if (loadLaunchErr == cudaSuccess && loadSyncErr == cudaSuccess && gGenericHostCurrentSize == 0) {
        if (gpuSegmentReportFiniteStateFailure(initialTop)) {
            gpuCsrCycleInvalid(env, "mode 4 initial state is outside the finite state dictionary");
            return;
        }
        if (fingerprintTraversalFailed(env)) return;
    }
    gGenericHostFrontierSize = gGenericHostCurrentSize;
    if (gGenericGpuSegmented) gGpuSegmentedDistinctCount = (unsigned long long) gGenericHostCurrentSize;
}

extern "C"
JNIEXPORT jintArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_genericFrontierAppendInitialGpuSegment(
        JNIEnv* env, jclass, jlongArray dynamicHeapArray, jintArray rootsArray,
        jint fixedPrefixWordsArg) {
    gSemanticIdentityStarted = true;
    if (!gGenericGpuSegmented || gGenericHeap == NULL || gGenericStateRoots == NULL
            || gGpuAcceptedIndices == NULL || gGpuAcceptedCount == NULL) {
        jclass errorClass = env->FindClass("java/lang/IllegalStateException");
        if (errorClass != NULL) env->ThrowNew(errorClass,
                "generic GPU multi-initial loading requires gpu-segmented mode");
        return NULL;
    }
    const int dynamicWords = env->GetArrayLength(dynamicHeapArray);
    const int rootsLen = env->GetArrayLength(rootsArray);
    const int fixedPrefixWords = (int) fixedPrefixWordsArg;
    if (dynamicWords <= 0 || rootsLen <= 0 || rootsLen % gGenericVarCount != 0
            || fixedPrefixWords < gGenericBaseHeapWords
            || fixedPrefixWords > gGenericHeapWords - dynamicWords) {
        jclass errorClass = env->FindClass("java/lang/IllegalArgumentException");
        if (errorClass != NULL) env->ThrowNew(errorClass,
                "invalid generic GPU initial segment shape");
        return NULL;
    }
    const int stateCount = rootsLen / gGenericVarCount;
    if (stateCount > gGenericMaxStates) {
        jclass errorClass = env->FindClass("java/lang/IllegalArgumentException");
        if (errorClass != NULL) env->ThrowNew(errorClass,
                "generic GPU initial segment exceeds staging capacity");
        return NULL;
    }

    jlong* hostDynamic = env->GetLongArrayElements(dynamicHeapArray, NULL);
    jint* hostRoots = env->GetIntArrayElements(rootsArray, NULL);
    if (hostDynamic == NULL || hostRoots == NULL) {
        if (hostDynamic != NULL) env->ReleaseLongArrayElements(dynamicHeapArray, hostDynamic, JNI_ABORT);
        if (hostRoots != NULL) env->ReleaseIntArrayElements(rootsArray, hostRoots, JNI_ABORT);
        return NULL;
    }

    cudaError_t err = cudaSuccess;
    const std::chrono::steady_clock::time_point h2dBegin = std::chrono::steady_clock::now();
    err = cudaMemcpyAsync(gGenericHeap + fixedPrefixWords, hostDynamic,
            (size_t) dynamicWords * sizeof(long long), cudaMemcpyHostToDevice, gGpuComputeStream);
    if (err == cudaSuccess) {
        gTransferH2DBytes += (unsigned long long) dynamicWords * sizeof(long long);
        gTransferH2DCalls++;
        err = cudaMemcpyAsync(gGenericStateRoots, hostRoots,
                (size_t) rootsLen * sizeof(int), cudaMemcpyHostToDevice, gGpuComputeStream);
    }
    if (err == cudaSuccess) {
        gTransferH2DBytes += (unsigned long long) rootsLen * sizeof(int);
        gTransferH2DCalls++;
        err = cudaMemsetAsync(gGpuAcceptedCount, 0, sizeof(int), gGpuComputeStream);
    }
    if (err == cudaSuccess) err = cudaMemsetAsync(gGenericOverflow, 0, sizeof(int), gGpuComputeStream);
    const int threads = 128;
    if (err == cudaSuccess && gSemanticViewMode == 3) {
        const int top = fixedPrefixWords + dynamicWords;
        err = cudaMemcpyAsync(gGenericHeapTop, &top, sizeof(top), cudaMemcpyHostToDevice, gGpuComputeStream);
    }
    if (err == cudaSuccess) {
        if (gSemanticViewMode != 0) {
        if (gGenericHasCalls) {
genericGpuAppendInitialKernel<true, true><<<(stateCount + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(gGenericHeap, gGenericStateRoots, stateCount,
                gGenericVarCount, gGenericVisited, gGenericHashCapacity,
                gGpuAcceptedIndices, gGpuAcceptedCount, gGenericOverflow);
} else {
genericGpuAppendInitialKernel<true><<<(stateCount + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(gGenericHeap, gGenericStateRoots, stateCount,
                gGenericVarCount, gGenericVisited, gGenericHashCapacity,
                gGpuAcceptedIndices, gGpuAcceptedCount, gGenericOverflow);
}
        } else {
        if (gGenericHasCalls) {
genericGpuAppendInitialKernel<false, true><<<(stateCount + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(gGenericHeap, gGenericStateRoots, stateCount,
                gGenericVarCount, gGenericVisited, gGenericHashCapacity,
                gGpuAcceptedIndices, gGpuAcceptedCount, gGenericOverflow);
} else {
genericGpuAppendInitialKernel<false><<<(stateCount + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(gGenericHeap, gGenericStateRoots, stateCount,
                gGenericVarCount, gGenericVisited, gGenericHashCapacity,
                gGpuAcceptedIndices, gGpuAcceptedCount, gGenericOverflow);
}
        }
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) err = cudaStreamSynchronize(gGpuComputeStream);
    gTransferH2DWaitNanos += genericElapsedNanos(h2dBegin);
    env->ReleaseLongArrayElements(dynamicHeapArray, hostDynamic, JNI_ABORT);
    env->ReleaseIntArrayElements(rootsArray, hostRoots, JNI_ABORT);
    if (err != cudaSuccess) {
        char message[256];
        snprintf(message, sizeof(message), "generic GPU initial segment upload failed: %s",
                cudaGetErrorString(err));
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, message);
        return NULL;
    }

    int acceptedCount = 0;
    int overflow = 0;
    const std::chrono::steady_clock::time_point d2hBegin = std::chrono::steady_clock::now();
    err = cudaMemcpy(&acceptedCount, gGpuAcceptedCount, sizeof(int), cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) err = cudaMemcpy(&overflow, gGenericOverflow, sizeof(int), cudaMemcpyDeviceToHost);
    gTransferD2HControlBytes += 2U * sizeof(int);
    gTransferD2HCalls++;
    if (err != cudaSuccess || overflow != 0 || acceptedCount < 0 || acceptedCount > stateCount) {
        if (err == cudaSuccess && gpuSegmentReportFiniteStateFailure(fixedPrefixWords + dynamicWords)) {
            gpuCsrCycleInvalid(env, "mode 4 initial state is outside the finite state dictionary");
            return NULL;
        }
        if (err == cudaSuccess && fingerprintTraversalFailed(env)) return NULL;
        const int status = err == cudaSuccess ? GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED : 1000 + (int) err;
        cudaMemcpy(gGenericStatus, &status, sizeof(int), cudaMemcpyHostToDevice);
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass,
                overflow != 0 ? "generic GPU visited table overflow while loading initial states"
                              : "generic GPU initial-state acceptance failed");
        return NULL;
    }

    std::vector<int> accepted((size_t) acceptedCount);
    if (acceptedCount > 0) {
        err = cudaMemcpy(accepted.data(), gGpuAcceptedIndices,
                (size_t) acceptedCount * sizeof(int), cudaMemcpyDeviceToHost);
        gTransferD2HPayloadBytes += (unsigned long long) acceptedCount * sizeof(int);
        gTransferD2HCalls++;
    }
    gTransferD2HWaitNanos += genericElapsedNanos(d2hBegin);
    if (err != cudaSuccess) {
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass,
                "generic GPU initial-state acceptance download failed");
        return NULL;
    }

    const int sourceTop = fixedPrefixWords + dynamicWords;
    if (sourceTop > gGenericPeakHeapWords) gGenericPeakHeapWords = sourceTop;
    if (gGenericHeapTop != NULL) cudaMemcpy(gGenericHeapTop, &sourceTop, sizeof(int), cudaMemcpyHostToDevice);
    gGpuSegmentedDistinctCount += (unsigned long long) acceptedCount;
    jintArray result = env->NewIntArray(acceptedCount);
    if (result != NULL && acceptedCount > 0) {
        env->SetIntArrayRegion(result, 0, acceptedCount, accepted.data());
    }
    return result;
}

extern "C"
JNIEXPORT void JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_genericFrontierFinishInitial(
        JNIEnv* env, jclass, jint initialFrontierSize) {
    if (!gGenericGpuSegmented || initialFrontierSize <= 0
            || (unsigned long long) initialFrontierSize > gGpuSegmentedDistinctCount) {
        jclass errorClass = env->FindClass("java/lang/IllegalStateException");
        if (errorClass != NULL) env->ThrowNew(errorClass,
                "generic GPU initial frontier exceeds accepted initial states");
        return;
    }
    gGenericHostFrontierSize = (int) initialFrontierSize;
    gGenericHostCurrentSize = (int) initialFrontierSize;
    gGenericDepth = 0;
}

extern "C"
JNIEXPORT void JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_genericFrontierLoadSegment(JNIEnv* env, jclass,
        jlongArray heapArray, jlongArray rootsArray, jint fixedPrefixWordsArg) {
    if (!gGenericSegmented || gGenericHeap == NULL || gGenericStateRoots == NULL) {
        jclass errorClass = env->FindClass("java/lang/IllegalStateException");
        if (errorClass != NULL) env->ThrowNew(errorClass, "generic GPU host-segmented frontier is not initialized");
        return;
    }
    const int heapLen = env->GetArrayLength(heapArray);
    const int rootsLen = env->GetArrayLength(rootsArray);
    const int fixedPrefixWords = (int) fixedPrefixWordsArg;
    if (heapLen <= 0 || fixedPrefixWords < gGenericBaseHeapWords
            || fixedPrefixWords + heapLen > gGenericHeapWords
            || rootsLen <= 0 || rootsLen % gGenericVarCount != 0) {
        jclass errorClass = env->FindClass("java/lang/IllegalArgumentException");
        if (errorClass != NULL) env->ThrowNew(errorClass, "invalid generic GPU frontier segment shape");
        return;
    }
    const int stateCount = rootsLen / gGenericVarCount;
    if (stateCount > gGenericMaxStates) {
        jclass errorClass = env->FindClass("java/lang/IllegalArgumentException");
        if (errorClass != NULL) env->ThrowNew(errorClass, "generic GPU frontier input segment exceeds segment capacity");
        return;
    }
    jlong* hHeap = env->GetLongArrayElements(heapArray, NULL);
    jlong* hRoots = env->GetLongArrayElements(rootsArray, NULL);
    if (hHeap == NULL || hRoots == NULL) {
        if (hHeap) env->ReleaseLongArrayElements(heapArray, hHeap, JNI_ABORT);
        if (hRoots) env->ReleaseLongArrayElements(rootsArray, hRoots, JNI_ABORT);
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, "unable to access generic GPU frontier segment");
        return;
    }
    int* hostIndices = (int*) malloc((size_t) stateCount * sizeof(int));
    int* hostRoots32 = (int*) malloc((size_t) rootsLen * sizeof(int));
    if (hostIndices == NULL || hostRoots32 == NULL) {
        if (hostIndices) free(hostIndices);
        if (hostRoots32) free(hostRoots32);
        env->ReleaseLongArrayElements(heapArray, hHeap, JNI_ABORT);
        env->ReleaseLongArrayElements(rootsArray, hRoots, JNI_ABORT);
        jclass errorClass = env->FindClass("java/lang/OutOfMemoryError");
        if (errorClass != NULL) env->ThrowNew(errorClass, "unable to allocate generic GPU frontier segment indexes");
        return;
    }
    for (int i = 0; i < stateCount; i++) hostIndices[i] = i;
    bool rootsInRange = true;
    for (int i = 0; i < rootsLen; i++) {
        if (hRoots[i] < 0 || hRoots[i] > 2147483647LL) {
            rootsInRange = false;
            break;
        }
        hostRoots32[i] = (int) hRoots[i];
    }
    if (!rootsInRange) {
        free(hostIndices);
        free(hostRoots32);
        env->ReleaseLongArrayElements(heapArray, hHeap, JNI_ABORT);
        env->ReleaseLongArrayElements(rootsArray, hRoots, JNI_ABORT);
        jclass errorClass = env->FindClass("java/lang/IllegalArgumentException");
        if (errorClass != NULL) env->ThrowNew(errorClass, "generic GPU frontier root offset exceeds 32-bit heap address range");
        return;
    }
    cudaError_t err = cudaMemcpy(gGenericHeap + fixedPrefixWords, hHeap,
            (size_t) heapLen * sizeof(long long), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(gGenericStateRoots, hostRoots32,
            (size_t) rootsLen * sizeof(int), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(gGenericCurrent, hostIndices,
            (size_t) stateCount * sizeof(int), cudaMemcpyHostToDevice);
    const int sourceTop = fixedPrefixWords + heapLen;
    if (err == cudaSuccess) err = cudaMemcpy(gGenericHeapTop, &sourceTop, sizeof(int), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemset(gGenericNextSize, 0, sizeof(int));
    if (err == cudaSuccess) err = cudaMemset(gGenericOverflow, 0, sizeof(int));
    if (err == cudaSuccess) err = cudaMemset(gGenericStatus, 0, sizeof(int));
    if (err != cudaSuccess) {
        char message[192];
        snprintf(message, sizeof(message), "generic GPU frontier segment upload failed: %s", cudaGetErrorString(err));
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, message);
    }
    gGenericHostCurrentSize = stateCount;
    gGenericHostFrontierSize = stateCount;
    gGenericSegmentSourceTop = sourceTop;
    free(hostIndices);
    free(hostRoots32);
    env->ReleaseLongArrayElements(heapArray, hHeap, JNI_ABORT);
    env->ReleaseLongArrayElements(rootsArray, hRoots, JNI_ABORT);
}

__global__ void gpuSegmentFillIndicesKernel(int* indices, int count, bool previouslyChecked) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) indices[index] = index;
    if (index == 0) dPreviouslyCheckedInputs = previouslyChecked;
}

__device__ int gpuSegmentClaimShareSlot(int* keys, int capacity, int sourceOffset,
        bool* owner, int* statusOut) {
    const unsigned long long hash = gpuTlaMix64((unsigned long long) (unsigned int) sourceOffset);
    for (int probe = 0; probe < capacity; probe++) {
        // A failed chunk is discarded and retried by the existing host loop.
        if (probe > 0 && (probe & 255) == 0
                && atomicAdd(statusOut, 0) != GPU_TLA_SUCC_STATUS_OK) return -1;
        const int slot = (int) ((hash + (unsigned long long) probe)
                & (unsigned long long) (capacity - 1));
        int key = atomicAdd(keys + slot, 0);
        if (key == sourceOffset) {
            *owner = false;
            return slot;
        }
        if (key == -1) {
            key = atomicCAS(keys + slot, -1, sourceOffset);
            if (key == -1) {
                *owner = true;
                return slot;
            }
            if (key == sourceOffset) {
                *owner = false;
                return slot;
            }
        }
    }
    return -1;
}

__device__ __noinline__ bool gpuSegmentMarkValue(const long long* sourceHeap,
        int sourceTop, int fixedPrefixWords, int sourceOffset, int* shareKeys,
        int shareCapacity, int depth, int* statusOut, unsigned long long* shareHits,
        unsigned long long* shareMisses) {
    if (sourceOffset < 0 || sourceOffset >= sourceTop || depth > 128) {
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
        return false;
    }
    if (sourceOffset < fixedPrefixWords) return true;
    bool owner = false;
    const int slot = gpuSegmentClaimShareSlot(shareKeys, shareCapacity, sourceOffset, &owner, statusOut);
    if (slot < 0) {
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_SHARE_OVERFLOW);
        return false;
    }
    if (!owner) {
        atomicAdd(shareHits, 1ULL);
        return true;
    }
    atomicAdd(shareMisses, 1ULL);

    const long long header = sourceHeap[sourceOffset];
    const int tag = gpuTlaTag(header);
    const int arity = gpuTlaArity(header);
    const int words = genericResidentObjectWords(header);
    if (words <= 0 || sourceOffset > sourceTop - words) {
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
        return false;
    }
    switch (tag) {
    case GPU_TLA_TAG_NULL:
    case GPU_TLA_TAG_BOOL:
    case GPU_TLA_TAG_INT:
    case GPU_TLA_TAG_STRING:
    case GPU_TLA_TAG_OPAQUE:
    case GPU_TLA_TAG_MODEL:
    case GPU_TLA_TAG_INTERVAL:
        return true;
    case GPU_TLA_TAG_TUPLE:
    case GPU_TLA_TAG_SET_ENUM:
        for (int i = 0; i < arity; i++) {
            if (!gpuSegmentMarkValue(sourceHeap, sourceTop, fixedPrefixWords,
                    (int) sourceHeap[sourceOffset + 1 + i], shareKeys, shareCapacity,
                    depth + 1, statusOut, shareHits, shareMisses)) return false;
        }
        return true;
    case GPU_TLA_TAG_FCN_RCD: {
        const int first = gpuTlaAux(header) == GPU_TLA_FCN_DOMAIN_INTERVAL ? 3 : 1;
        const int count = gpuTlaAux(header) == GPU_TLA_FCN_DOMAIN_INTERVAL ? arity : 2 * arity;
        if (gpuTlaAux(header) != GPU_TLA_FCN_DOMAIN_INTERVAL
                && gpuTlaAux(header) != GPU_TLA_FCN_DOMAIN_EXPLICIT) {
            atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
            return false;
        }
        for (int i = 0; i < count; i++) {
            if (!gpuSegmentMarkValue(sourceHeap, sourceTop, fixedPrefixWords,
                    (int) sourceHeap[sourceOffset + first + i], shareKeys, shareCapacity,
                    depth + 1, statusOut, shareHits, shareMisses)) return false;
        }
        return true;
    }
    case GPU_TLA_TAG_RECORD:
        for (int i = 0; i < arity; i++) {
            if (!gpuSegmentMarkValue(sourceHeap, sourceTop, fixedPrefixWords,
                    (int) sourceHeap[sourceOffset + 1 + arity + i], shareKeys,
                    shareCapacity, depth + 1, statusOut, shareHits, shareMisses)) return false;
        }
        return true;
    default:
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
        return false;
    }
}

__global__ void gpuSegmentInitOutputKernel(int* outputControl, int stateCount,
        int fixedPrefixWords, unsigned long long* shareHits,
        unsigned long long* shareMisses) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    outputControl[0] = GPU_TLA_SUCC_STATUS_OK;
    outputControl[1] = stateCount;
    outputControl[2] = 0;
    outputControl[3] = fixedPrefixWords;
    *shareHits = 0ULL;
    *shareMisses = 0ULL;
}

__global__ void gpuSegmentMarkAcceptedKernel(const long long* sourceHeap, int sourceTop,
        int fixedPrefixWords, const int* acceptedRoots, int acceptedFirst,
        int stateCount, int varCount, int* shareKeys, int shareCapacity,
        int* statusOut, unsigned long long* shareHits,
        unsigned long long* shareMisses) {
    const int root = blockIdx.x * blockDim.x + threadIdx.x;
    const int rootCount = stateCount * varCount;
    if (root >= rootCount) return;
    const int sourceOffset = acceptedRoots[(size_t) acceptedFirst * varCount + root];
    gpuSegmentMarkValue(sourceHeap, sourceTop, fixedPrefixWords, sourceOffset,
            shareKeys, shareCapacity, 0, statusOut, shareHits, shareMisses);
}

__global__ void gpuSegmentMeasureMarkedKernel(const long long* sourceHeap, int sourceTop,
        const int* shareKeys, int shareCapacity, int* sizes, int* statusOut) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= shareCapacity) return;
    const int sourceOffset = shareKeys[slot];
    if (sourceOffset == -1) {
        sizes[slot] = 0;
        return;
    }
    if (sourceOffset < 0 || sourceOffset >= sourceTop) {
        sizes[slot] = 0;
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
        return;
    }
    const int words = genericResidentObjectWords(sourceHeap[sourceOffset]);
    if (words <= 0 || sourceOffset > sourceTop - words) {
        sizes[slot] = 0;
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
        return;
    }
    sizes[slot] = words;
}

__global__ void gpuSegmentAssignOffsetsKernel(const int* shareKeys, int shareCapacity,
        const int* sizes, const int* offsets, int fixedPrefixWords, int outputCapacity,
        int* shareValues, int* outputTop, int* statusOut) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= shareCapacity || shareKeys[slot] == -1) return;
    const int offset = offsets[slot];
    const int words = sizes[slot];
    if (offset < 0 || words <= 0 || offset > outputCapacity - words) {
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW);
        return;
    }
    shareValues[slot] = fixedPrefixWords + offset;
    atomicMax(outputTop, offset + words);
}

__device__ bool gpuSegmentFindMappedOffset(const int* shareKeys,
        const int* shareValues, int shareCapacity, int fixedPrefixWords,
        int sourceOffset, int* targetOffset) {
    if (sourceOffset < fixedPrefixWords) {
        *targetOffset = sourceOffset;
        return true;
    }
    const unsigned long long hash = gpuTlaMix64((unsigned long long) (unsigned int) sourceOffset);
    for (int probe = 0; probe < shareCapacity; probe++) {
        const int slot = (int) ((hash + (unsigned long long) probe)
                & (unsigned long long) (shareCapacity - 1));
        const int key = shareKeys[slot];
        if (key == sourceOffset) {
            *targetOffset = shareValues[slot];
            return *targetOffset >= fixedPrefixWords;
        }
        if (key == -1) return false;
    }
    return false;
}

__device__ bool gpuSegmentWriteMappedReference(long long* targetWord,
        const int* shareKeys, const int* shareValues, int shareCapacity,
        int fixedPrefixWords, int sourceOffset) {
    int targetOffset = -1;
    if (!gpuSegmentFindMappedOffset(shareKeys, shareValues, shareCapacity,
            fixedPrefixWords, sourceOffset, &targetOffset)) return false;
    *targetWord = targetOffset;
    return true;
}

__global__ void gpuSegmentCopyMarkedKernel(const long long* sourceHeap, int sourceTop,
        int fixedPrefixWords, const int* shareKeys, const int* shareValues,
        int shareCapacity, long long* outputHeap, int outputCapacity,
        int* statusOut) {
    if (atomicAdd(statusOut, 0) != GPU_TLA_SUCC_STATUS_OK) return;
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= shareCapacity) return;
    const int sourceOffset = shareKeys[slot];
    if (sourceOffset == -1) return;
    const int absoluteTarget = shareValues[slot];
    const int target = absoluteTarget - fixedPrefixWords;
    const long long header = sourceHeap[sourceOffset];
    const int tag = gpuTlaTag(header);
    const int arity = gpuTlaArity(header);
    const int words = genericResidentObjectWords(header);
    if (target < 0 || words <= 0 || target > outputCapacity - words
            || sourceOffset < fixedPrefixWords || sourceOffset > sourceTop - words) {
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW);
        return;
    }
    outputHeap[target] = header;
    switch (tag) {
    case GPU_TLA_TAG_NULL:
    case GPU_TLA_TAG_BOOL:
    case GPU_TLA_TAG_INT:
        return;
    case GPU_TLA_TAG_STRING:
    case GPU_TLA_TAG_OPAQUE:
        outputHeap[target + 1] = sourceHeap[sourceOffset + 1];
        return;
    case GPU_TLA_TAG_MODEL:
    case GPU_TLA_TAG_INTERVAL:
        outputHeap[target + 1] = sourceHeap[sourceOffset + 1];
        outputHeap[target + 2] = sourceHeap[sourceOffset + 2];
        return;
    case GPU_TLA_TAG_TUPLE:
    case GPU_TLA_TAG_SET_ENUM:
        for (int i = 0; i < arity; i++) {
            if (!gpuSegmentWriteMappedReference(outputHeap + target + 1 + i,
                    shareKeys, shareValues, shareCapacity, fixedPrefixWords,
                    (int) sourceHeap[sourceOffset + 1 + i])) {
                atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
                return;
            }
        }
        return;
    case GPU_TLA_TAG_FCN_RCD:
        if (gpuTlaAux(header) == GPU_TLA_FCN_DOMAIN_INTERVAL) {
            outputHeap[target + 1] = sourceHeap[sourceOffset + 1];
            outputHeap[target + 2] = sourceHeap[sourceOffset + 2];
            for (int i = 0; i < arity; i++) {
                if (!gpuSegmentWriteMappedReference(outputHeap + target + 3 + i,
                        shareKeys, shareValues, shareCapacity, fixedPrefixWords,
                        (int) sourceHeap[sourceOffset + 3 + i])) {
                    atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
                    return;
                }
            }
            return;
        }
        if (gpuTlaAux(header) != GPU_TLA_FCN_DOMAIN_EXPLICIT) {
            atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
            return;
        }
        for (int i = 0; i < 2 * arity; i++) {
            if (!gpuSegmentWriteMappedReference(outputHeap + target + 1 + i,
                    shareKeys, shareValues, shareCapacity, fixedPrefixWords,
                    (int) sourceHeap[sourceOffset + 1 + i])) {
                atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
                return;
            }
        }
        return;
    case GPU_TLA_TAG_RECORD:
        for (int i = 0; i < arity; i++) {
            outputHeap[target + 1 + i] = sourceHeap[sourceOffset + 1 + i];
        }
        for (int i = 0; i < arity; i++) {
            if (!gpuSegmentWriteMappedReference(outputHeap + target + 1 + arity + i,
                    shareKeys, shareValues, shareCapacity, fixedPrefixWords,
                    (int) sourceHeap[sourceOffset + 1 + arity + i])) {
                atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
                return;
            }
        }
        return;
    default:
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
    }
}

__global__ void gpuSegmentMapAcceptedRootsKernel(const int* acceptedRoots,
        int acceptedFirst, int stateCount, int varCount, const int* shareKeys,
        const int* shareValues, int shareCapacity, int fixedPrefixWords,
        int* outputRoots, int* statusOut) {
    if (atomicAdd(statusOut, 0) != GPU_TLA_SUCC_STATUS_OK) return;
    const int root = blockIdx.x * blockDim.x + threadIdx.x;
    const int rootCount = stateCount * varCount;
    if (root >= rootCount) return;
    const int sourceOffset = acceptedRoots[(size_t) acceptedFirst * varCount + root];
    int targetOffset = -1;
    if (!gpuSegmentFindMappedOffset(shareKeys, shareValues, shareCapacity,
            fixedPrefixWords, sourceOffset, &targetOffset)) {
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
        return;
    }
    outputRoots[root] = targetOffset;
}

__global__ void gpuSegmentPackRootsKernel(long long* outputPacket, int outputHeapWords,
        const int* outputRoots, int rootCount) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= rootCount) return;
    int* packetRoots = reinterpret_cast<int*>(outputPacket + outputHeapWords);
    packetRoots[index] = outputRoots[index];
}

__global__ void gpuSegmentCommitShareStatsKernel(const unsigned long long* chunkHits,
        const unsigned long long* chunkMisses, unsigned long long* totalHits,
        unsigned long long* totalMisses) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    atomicAdd(totalHits, *chunkHits);
    atomicAdd(totalMisses, *chunkMisses);
}

__global__ void gpuSegmentCollectGenerationKernel(const int* status, const int* overflow,
        const int* acceptedCount, const int* heapTop, const int* edgeCount,
        const int* propertyViolationOrdinal, const int* failureSource,
        int* outputControl) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    outputControl[0] = *status;
    outputControl[1] = *overflow;
    outputControl[2] = *acceptedCount;
    outputControl[3] = *heapTop;
    outputControl[4] = edgeCount == NULL ? 0 : *edgeCount;
    outputControl[5] = propertyViolationOrdinal == NULL
            ? -1 : *propertyViolationOrdinal;
    outputControl[6] = failureSource == NULL ? -1 : *failureSource;
    outputControl[7] = 0;
}
struct GpuSegmentPendingCopy {
    bool active;
    int sequence;
    int states;
    int heapWords;
};

struct GpuSegmentPendingEdgeCopy {
    bool active;
    int edgeCount;
    int sourceBase;
    int sourceCount;
};

static const long long GPU_CHECKED_CSR_MAGIC = 0x4750554353523031LL;
// v3 adds one per-source fairness-enabled mask.  The Java reader accepts v2
// packets so an older checked native library remains readable during a staged
// deployment; the legacy libtlc_gpu.so never uses this protocol.
static const int GPU_CHECKED_CSR_VERSION = 3;
static const int GPU_CHECKED_CSR_HEADER_WORDS = 16;

struct GpuCheckedEdgeRecord {
    long long words[GPU_CHECKED_EDGE_RECORD_WORDS];
};

struct GpuCheckedEdgeLess {
    __host__ __device__ bool operator()(const GpuCheckedEdgeRecord& left,
            const GpuCheckedEdgeRecord& right) const {
        if (left.words[0] != right.words[0]) {
            return left.words[0] < right.words[0];
        }
        return left.words[2] < right.words[2];
    }
};

struct GpuCheckedEdgeSamePair {
    __host__ __device__ bool operator()(const GpuCheckedEdgeRecord& left,
            const GpuCheckedEdgeRecord& right) const {
        return left.words[0] == right.words[0]
                && left.words[2] == right.words[2];
    }
};

struct GpuSemanticEdgeLess {
    __host__ __device__ bool operator()(const GpuCheckedEdgeRecord& left,
            const GpuCheckedEdgeRecord& right) const {
        if (left.words[0] != right.words[0]) return left.words[0] < right.words[0];
        if (left.words[2] != right.words[2]) return left.words[2] < right.words[2];
        return (unsigned long long) left.words[5] < (unsigned long long) right.words[5];
    }
};

struct GpuSemanticEdgeSame {
    __host__ __device__ bool operator()(const GpuCheckedEdgeRecord& left,
            const GpuCheckedEdgeRecord& right) const {
        return left.words[0] == right.words[0] && left.words[2] == right.words[2]
                && left.words[5] == right.words[5];
    }
};

__global__ void gpuMergeDuplicateEdgeLabelsKernel(
        GpuCheckedEdgeRecord* records, int edgeCount) {
    const int edge = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge <= 0 || edge >= edgeCount) return;
    const long long source = records[edge].words[0];
    const long long target = records[edge].words[2];
    if (records[edge - 1].words[0] != source
            || records[edge - 1].words[2] != target) return;

    // The sorted run is normally only two or three records long.  Merge into
    // its first record before unique removes the remaining topology copies.
    // Action predicates are existential over parallel edges, hence OR is the
    // required reduction for both action and fairness label bits.
    int leader = edge - 1;
    while (leader > 0 && records[leader - 1].words[0] == source
            && records[leader - 1].words[2] == target) {
        leader--;
    }
    atomicOr(reinterpret_cast<unsigned long long*>(
            &records[leader].words[5]),
            (unsigned long long) records[edge].words[5]);
}

static size_t gpuCsrAlign(size_t value, size_t alignment) {
    return (value + alignment - 1U) & ~(alignment - 1U);
}

struct GpuCsrLayout {
    size_t sourceFingerprints;
    size_t sourceIds;
    size_t sourceStateLabels;
    size_t sourceSelfActionMask;
    size_t sourceSelfLoopPresence;
    size_t sourceFairnessEnabledMask;
    size_t edgeOffsets;
    size_t targetIds;
    size_t actionLabels;
    size_t bytes;
};

static GpuCsrLayout gpuCsrLayout(int sourceCount, int edgeCount) {
    GpuCsrLayout layout;
    size_t offset = GPU_CHECKED_CSR_HEADER_WORDS * sizeof(long long);
    layout.sourceFingerprints = gpuCsrAlign(offset, sizeof(long long));
    offset = layout.sourceFingerprints
            + (size_t) sourceCount * sizeof(long long);
    layout.sourceIds = gpuCsrAlign(offset, sizeof(int));
    offset = layout.sourceIds + (size_t) sourceCount * sizeof(int);
    layout.sourceStateLabels = gpuCsrAlign(offset, sizeof(long long));
    offset = layout.sourceStateLabels
            + (size_t) sourceCount * sizeof(unsigned long long);
    layout.sourceSelfActionMask = gpuCsrAlign(offset, sizeof(long long));
    offset = layout.sourceSelfActionMask
            + (size_t) sourceCount * sizeof(unsigned long long);
    layout.sourceSelfLoopPresence = gpuCsrAlign(offset, sizeof(unsigned char));
    offset = layout.sourceSelfLoopPresence
            + (size_t) sourceCount * sizeof(unsigned char);
    layout.sourceFairnessEnabledMask = gpuCsrAlign(offset, sizeof(long long));
    offset = layout.sourceFairnessEnabledMask
            + (size_t) sourceCount * sizeof(unsigned long long);
    layout.edgeOffsets = gpuCsrAlign(offset, sizeof(int));
    offset = layout.edgeOffsets
            + (size_t) (sourceCount + 1) * sizeof(int);
    layout.targetIds = gpuCsrAlign(offset, sizeof(int));
    offset = layout.targetIds + (size_t) edgeCount * sizeof(int);
    layout.actionLabels = gpuCsrAlign(offset, sizeof(long long));
    offset = layout.actionLabels
            + (size_t) edgeCount * sizeof(unsigned long long);
    layout.bytes = gpuCsrAlign(offset, sizeof(long long));
    return layout;
}

static size_t gpuCsrPacketBytes(int sourceCount, int edgeCount) {
    return gpuCsrLayout(sourceCount, edgeCount).bytes;
}

__global__ void gpuCsrCountEdgesKernel(const GpuCheckedEdgeRecord* records,
        int edgeCount, int sourceCount, int* offsets, int* statusOut) {
    const int edge = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge >= edgeCount) return;
    const int source = (int) records[edge].words[0];
    if (source < 0 || source >= sourceCount) {
        atomicCAS(statusOut, GPU_TLA_SUCC_STATUS_OK,
                GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
        return;
    }
    atomicAdd(offsets + source + 1, 1);
}

__global__ void gpuCsrPackTargetsKernel(
        const GpuCheckedEdgeRecord* records, int edgeCount,
        int* targetIds, unsigned long long* actionLabels) {
    const int edge = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge >= edgeCount) return;
    targetIds[edge] = (int) records[edge].words[2];
    actionLabels[edge] = (unsigned long long) records[edge].words[5];
}

struct GpuCheckedSelfEdge {
    __host__ __device__ bool operator()(const GpuCheckedEdgeRecord& record) const {
        return record.words[1] == record.words[2];
    }
};

__global__ void gpuCsrCollectSelfLoopsKernel(
        const GpuCheckedEdgeRecord* records, int edgeCount, int sourceCount,
        unsigned long long* sourceSelfActionMask,
        unsigned char* sourceSelfLoopPresence) {
    const int edge = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge >= edgeCount) return;
    const int source = (int) records[edge].words[0];
    if (source < 0 || source >= sourceCount
            || records[edge].words[1] != records[edge].words[2]) return;
    atomicOr(sourceSelfActionMask + source,
            (unsigned long long) records[edge].words[5]);
    // All writers store the same non-zero value.  The byte is only consumed
    // after the producing stream has completed, so this does not require a
    // byte-sized CUDA atomic.
    sourceSelfLoopPresence[source] = 1U;
}

static int gpuSegmentDeduplicateEdges(long long* records, int edgeCount) {
    if (edgeCount <= 0) return 0;
    GpuCheckedEdgeRecord* raw =
            reinterpret_cast<GpuCheckedEdgeRecord*>(records);
    thrust::device_ptr<GpuCheckedEdgeRecord> begin =
            thrust::device_pointer_cast(raw);
    thrust::device_ptr<GpuCheckedEdgeRecord> end = begin + edgeCount;
    thrust::device_ptr<GpuCheckedEdgeRecord> uniqueEnd = end;
    if (gSemanticPendingEnabled) {
        // Orbit-equivalent targets may have different action/fairness labels.
        // Preserve parallel label alternatives and real self-actions; only
        // the separately evaluated synthetic stuttering loop remains implicit.
        if (edgeCount > 1) {
            thrust::sort(thrust::cuda::par.on(gGpuComputeStream), begin, end,
                    GpuSemanticEdgeLess());
            uniqueEnd = thrust::unique(thrust::cuda::par.on(gGpuComputeStream),
                    begin, end, GpuSemanticEdgeSame());
        }
        return (int) (uniqueEnd - begin);
    }
    if (edgeCount > 1) {
        thrust::sort(thrust::cuda::par.on(gGpuComputeStream), begin, end,
                GpuCheckedEdgeLess());
        const int threads = 128;
        gpuMergeDuplicateEdgeLabelsKernel<<<
                (edgeCount + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(raw, edgeCount);
        uniqueEnd = thrust::unique(thrust::cuda::par.on(gGpuComputeStream),
                begin, end, GpuCheckedEdgeSamePair());
    }
    return (int) (thrust::remove_if(thrust::cuda::par.on(gGpuComputeStream),
            begin, uniqueEnd, GpuCheckedSelfEdge()) - begin);
}

static bool gpuSegmentBuildCsr(JNIEnv* env, int slot, long long* records,
        int edgeCount, int sourceCount) {
    const GpuCsrLayout layout = gpuCsrLayout(sourceCount, edgeCount);
    if (layout.bytes > gGpuCsrCapacityBytes) {
        jclass errorClass = env->FindClass("java/lang/OutOfMemoryError");
        if (errorClass != NULL) env->ThrowNew(errorClass,
                "checked GPU CSR packet exceeds the persistent ring capacity");
        return false;
    }
    int* offsets = reinterpret_cast<int*>(
            gGpuCsrDevice[slot] + layout.edgeOffsets);
    // The wire copy includes alignment bytes between target IDs and labels.
    cudaError_t err = cudaMemsetAsync(gGpuCsrDevice[slot] + layout.targetIds, 0,
            layout.bytes - layout.targetIds, gGpuComputeStream);
    if (err == cudaSuccess) err = cudaMemsetAsync(offsets, 0,
            (size_t) (sourceCount + 1) * sizeof(int), gGpuComputeStream);
    const int threads = 128;
    if (err == cudaSuccess && edgeCount > 0) {
        gpuCsrCountEdgesKernel<<<(edgeCount + threads - 1) / threads,
                threads, 0, gGpuComputeStream>>>(
                reinterpret_cast<GpuCheckedEdgeRecord*>(records), edgeCount,
                sourceCount, offsets, gGenericStatus);
        try {
            thrust::inclusive_scan(thrust::cuda::par.on(gGpuComputeStream),
                    thrust::device_pointer_cast(offsets),
                    thrust::device_pointer_cast(offsets + sourceCount + 1),
                    thrust::device_pointer_cast(offsets));
        } catch (...) {
            const int status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
            cudaMemcpyAsync(gGenericStatus, &status, sizeof(int),
                    cudaMemcpyHostToDevice, gGpuComputeStream);
        }
        gpuCsrPackTargetsKernel<<<(edgeCount + threads - 1) / threads,
                threads, 0, gGpuComputeStream>>>(
                reinterpret_cast<GpuCheckedEdgeRecord*>(records), edgeCount,
                reinterpret_cast<int*>(gGpuCsrDevice[slot]
                        + layout.targetIds),
                reinterpret_cast<unsigned long long*>(gGpuCsrDevice[slot]
                        + layout.actionLabels));
        err = cudaGetLastError();
    }
    if (err != cudaSuccess) {
        char message[256];
        snprintf(message, sizeof(message),
                "checked GPU CSR construction failed: %s",
                cudaGetErrorString(err));
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, message);
        return false;
    }
    return true;
}

static void gpuSegmentWaitForCsrSlot(int slot) {
    std::unique_lock<std::mutex> lock(gGpuCsrMutex);
    gGpuCsrAvailable.wait(lock, [slot] { return !gGpuCsrInUse[slot]; });
}

static bool gpuSegmentPublishCsr(JNIEnv* env, jobject consumer,
        jmethodID acceptMethod, int slot, int sourceBase, int sourceCount,
        int edgeCount) {
    if (consumer == NULL || acceptMethod == NULL) {
        jclass errorClass = env->FindClass("java/lang/IllegalStateException");
        if (errorClass != NULL) env->ThrowNew(errorClass,
                "checked GPU compact CSR has no Java consumer");
        return false;
    }
    const GpuCsrLayout layout = gpuCsrLayout(sourceCount, edgeCount);
    const size_t headerBytes = GPU_CHECKED_CSR_HEADER_WORDS
            * sizeof(long long);
    cudaError_t err = cudaEventRecord(gGpuComputeDone[slot],
            gGpuComputeStream);
    if (err == cudaSuccess) {
        err = cudaStreamWaitEvent(gGpuCopyStream,
                gGpuComputeDone[slot], 0);
    }
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(gGpuPinnedCsr[slot] + headerBytes,
                gGpuCsrDevice[slot] + headerBytes,
                layout.bytes - headerBytes, cudaMemcpyDeviceToHost,
                gGpuCopyStream);
    }
    if (err == cudaSuccess) {
        err = cudaEventRecord(gGpuEdgeCopyDone[slot], gGpuCopyStream);
    }
    const std::chrono::steady_clock::time_point waitBegin =
            std::chrono::steady_clock::now();
    if (err == cudaSuccess) {
        err = cudaEventSynchronize(gGpuEdgeCopyDone[slot]);
    }
    gTransferD2HWaitNanos += genericElapsedNanos(waitBegin);
    if (err != cudaSuccess) {
        char message[256];
        snprintf(message, sizeof(message),
                "checked GPU CSR D2H transfer failed: %s",
                cudaGetErrorString(err));
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, message);
        return false;
    }
    gTransferD2HPayloadBytes += layout.bytes - headerBytes;
    gTransferD2HControlBytes += headerBytes;
    gTransferD2HCalls++;

    long long* header = reinterpret_cast<long long*>(gGpuPinnedCsr[slot]);
    header[0] = GPU_CHECKED_CSR_MAGIC;
    header[1] = GPU_CHECKED_CSR_VERSION;
    header[2] = slot;
    header[3] = sourceBase;
    header[4] = sourceCount;
    header[5] = edgeCount;
    header[6] = (long long) layout.sourceFingerprints;
    header[7] = (long long) layout.sourceIds;
    header[8] = (long long) layout.sourceStateLabels;
    header[9] = (long long) layout.sourceSelfActionMask;
    header[10] = (long long) layout.sourceSelfLoopPresence;
    header[11] = (long long) layout.edgeOffsets;
    header[12] = (long long) layout.targetIds;
    header[13] = (long long) layout.actionLabels;
    header[14] = (long long) layout.bytes;
    header[15] = (long long) layout.sourceFairnessEnabledMask;
    {
        std::lock_guard<std::mutex> lock(gGpuCsrMutex);
        gGpuCsrInUse[slot] = true;
    }
    jobject buffer = env->NewDirectByteBuffer(gGpuPinnedCsr[slot],
            (jlong) layout.bytes);
    if (buffer == NULL) {
        std::lock_guard<std::mutex> lock(gGpuCsrMutex);
        gGpuCsrInUse[slot] = false;
        gGpuCsrAvailable.notify_all();
        return false;
    }
    env->CallVoidMethod(consumer, acceptMethod, buffer);
    env->DeleteLocalRef(buffer);
    if (env->ExceptionCheck()) {
        std::lock_guard<std::mutex> lock(gGpuCsrMutex);
        gGpuCsrInUse[slot] = false;
        gGpuCsrAvailable.notify_all();
        return false;
    }
    return true;
}

struct GpuSegmentHostBatch {
    std::vector<long long> heap;
    std::vector<int> roots;
    std::vector<int> descriptors;
};

// Each edge descriptor contains:
// heap offset/length, roots offset, edge count, record-word offset,
// source-state base ordinal, and source-state count.  Heap/root offsets are
// local to one compacted chunk just like accepted frontier descriptors.
struct GpuSegmentEdgeBatch {
    std::vector<long long> heap;
    std::vector<int> roots;
    std::vector<long long> records;
    std::vector<int> descriptors;
};

static const int GPU_CHECKED_EDGE_DESCRIPTOR_WORDS = 7;

static size_t gpuSegmentHostBatchBytes(const GpuSegmentHostBatch& batch) {
    return batch.heap.size() * sizeof(long long)
            + batch.roots.size() * sizeof(int)
            + batch.descriptors.size() * sizeof(int);
}

static size_t gpuSegmentEdgeBatchBytes(const GpuSegmentEdgeBatch& batch) {
    return batch.heap.size() * sizeof(long long)
            + batch.roots.size() * sizeof(int)
            + batch.records.size() * sizeof(long long)
            + batch.descriptors.size() * sizeof(int);
}

static bool gpuSegmentAppendCompactEdgeRecords(JNIEnv* env,
        const long long* records, int edgeCount, int sourceBase,
        int sourceCount, std::vector<GpuSegmentEdgeBatch>& batches,
        GpuSegmentEdgeBatch& currentBatch) {
    int edgeFirst = 0;
    const size_t descriptorBytes = GPU_CHECKED_EDGE_DESCRIPTOR_WORDS
            * sizeof(int);
    const size_t recordBytes = GPU_CHECKED_EDGE_RECORD_WORDS
            * sizeof(long long);
    const int maxChunk = (int) (((size_t) gGpuJavaBatchBytes
            - descriptorBytes) / recordBytes);
    if (maxChunk <= 0) {
        jclass errorClass = env->FindClass("java/lang/IllegalStateException");
        if (errorClass != NULL) env->ThrowNew(errorClass,
                "checked GPU compact edge batch is too small");
        return false;
    }
    while (edgeFirst < edgeCount) {
        int candidate = edgeCount - edgeFirst;
        if (candidate > maxChunk) candidate = maxChunk;
        const size_t recordWords = (size_t) candidate
                * GPU_CHECKED_EDGE_RECORD_WORDS;
        const size_t appendBytes = recordWords * sizeof(long long)
                + descriptorBytes;
        if (!currentBatch.descriptors.empty()
                && gpuSegmentEdgeBatchBytes(currentBatch) + appendBytes
                        > (size_t) gGpuJavaBatchBytes) {
            batches.push_back(GpuSegmentEdgeBatch());
            batches.back().records.swap(currentBatch.records);
            batches.back().descriptors.swap(currentBatch.descriptors);
        }
        if (currentBatch.records.size() > 2147483647U - recordWords) {
            jclass errorClass = env->FindClass("java/lang/OutOfMemoryError");
            if (errorClass != NULL) env->ThrowNew(errorClass,
                    "checked GPU compact edge JNI batch exceeds Java array capacity");
            return false;
        }
        const int recordOffset = (int) currentBatch.records.size();
        currentBatch.records.insert(currentBatch.records.end(),
                records + (size_t) edgeFirst * GPU_CHECKED_EDGE_RECORD_WORDS,
                records + (size_t) (edgeFirst + candidate)
                        * GPU_CHECKED_EDGE_RECORD_WORDS);
        currentBatch.descriptors.push_back(0);
        currentBatch.descriptors.push_back(0);
        currentBatch.descriptors.push_back(0);
        currentBatch.descriptors.push_back(candidate);
        currentBatch.descriptors.push_back(recordOffset);
        currentBatch.descriptors.push_back(sourceBase);
        currentBatch.descriptors.push_back(sourceCount);
        edgeFirst += candidate;
    }
    return true;
}

static bool gpuSegmentFlushPendingEdges(JNIEnv* env, int slot,
        GpuSegmentPendingEdgeCopy* pending,
        std::vector<GpuSegmentEdgeBatch>& batches,
        GpuSegmentEdgeBatch& currentBatch) {
    if (!pending[slot].active) return true;
    const std::chrono::steady_clock::time_point waitBegin =
            std::chrono::steady_clock::now();
    const cudaError_t err = cudaEventSynchronize(gGpuEdgeCopyDone[slot]);
    gTransferD2HWaitNanos += genericElapsedNanos(waitBegin);
    if (err != cudaSuccess) {
        char message[256];
        snprintf(message, sizeof(message),
                "checked GPU compact edge D2H synchronization failed: %s",
                cudaGetErrorString(err));
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, message);
        return false;
    }
    if (!gpuSegmentAppendCompactEdgeRecords(env,
            gGpuPinnedEdgeRecords[slot], pending[slot].edgeCount,
            pending[slot].sourceBase, pending[slot].sourceCount, batches,
            currentBatch)) return false;
    pending[slot].active = false;
    return true;
}

static bool gpuSegmentScheduleCompactEdges(JNIEnv* env, int slot,
        const long long* deviceRecords, int edgeCount, int sourceBase,
        int sourceCount, GpuSegmentPendingEdgeCopy* pending) {
    const size_t bytes = (size_t) edgeCount
            * GPU_CHECKED_EDGE_RECORD_WORDS * sizeof(long long);
    cudaError_t err = cudaMemcpyAsync(gGpuPinnedEdgeRecords[slot],
            deviceRecords, bytes, cudaMemcpyDeviceToHost, gGpuCopyStream);
    if (err == cudaSuccess) {
        err = cudaEventRecord(gGpuEdgeCopyDone[slot], gGpuCopyStream);
    }
    if (err != cudaSuccess) {
        char message[256];
        snprintf(message, sizeof(message),
                "checked GPU compact edge D2H launch failed: %s",
                cudaGetErrorString(err));
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, message);
        return false;
    }
    gTransferD2HPayloadBytes += bytes;
    gTransferD2HCalls++;
    pending[slot].active = true;
    pending[slot].edgeCount = edgeCount;
    pending[slot].sourceBase = sourceBase;
    pending[slot].sourceCount = sourceCount;
    return true;
}

static bool gpuSegmentFlushPending(JNIEnv* env, int slot, GpuSegmentPendingCopy* pending,
        std::vector<GpuSegmentHostBatch>& batches, GpuSegmentHostBatch& currentBatch) {
    if (!pending[slot].active) return true;
    const std::chrono::steady_clock::time_point waitBegin = std::chrono::steady_clock::now();
    const cudaError_t waitErr = cudaEventSynchronize(gGpuCopyDone[slot]);
    gTransferD2HWaitNanos += genericElapsedNanos(waitBegin);
    if (waitErr != cudaSuccess) {
        char message[256];
        snprintf(message, sizeof(message), "generic GPU segmented D2H synchronization failed: %s",
                cudaGetErrorString(waitErr));
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, message);
        return false;
    }
    const size_t rootCount = (size_t) pending[slot].states * gGenericVarCount;
    const size_t appendBytes = (size_t) pending[slot].heapWords * sizeof(long long)
            + rootCount * sizeof(int) + 4U * sizeof(int);
    if (!currentBatch.descriptors.empty()
            && gpuSegmentHostBatchBytes(currentBatch) + appendBytes > (size_t) gGpuJavaBatchBytes) {
        batches.push_back(GpuSegmentHostBatch());
        batches.back().heap.swap(currentBatch.heap);
        batches.back().roots.swap(currentBatch.roots);
        batches.back().descriptors.swap(currentBatch.descriptors);
    }
    if (currentBatch.heap.size() > 2147483647U - (size_t) pending[slot].heapWords
            || currentBatch.roots.size() > 2147483647U - rootCount) {
        jclass errorClass = env->FindClass("java/lang/OutOfMemoryError");
        if (errorClass != NULL) env->ThrowNew(errorClass,
                "generic GPU segmented JNI batch exceeds Java array capacity");
        return false;
    }
    currentBatch.descriptors.push_back((int) currentBatch.heap.size());
    currentBatch.descriptors.push_back(pending[slot].heapWords);
    currentBatch.descriptors.push_back((int) currentBatch.roots.size());
    currentBatch.descriptors.push_back((int) rootCount);
    currentBatch.heap.insert(currentBatch.heap.end(), gGpuPinnedHeap[slot],
            gGpuPinnedHeap[slot] + pending[slot].heapWords);
    const int* packetRoots = reinterpret_cast<const int*>(
            gGpuPinnedHeap[slot] + pending[slot].heapWords);
    currentBatch.roots.insert(currentBatch.roots.end(), packetRoots, packetRoots + rootCount);
    pending[slot].active = false;
    return true;
}

static bool gpuSegmentCompactEdgeChunk(JNIEnv* env, int edgeFirst,
        int* edgeCountInOut, int generatedTop, int fixedPrefixWords,
        std::vector<long long>& heapOut, std::vector<int>& rootsOut) {
    int candidate = *edgeCountInOut;
    if (candidate > gGpuOutputMaxStates) candidate = gGpuOutputMaxStates;
    const int slot = 0;
    const int threads = 128;
    int control[4] = { GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW, 0, 0,
            fixedPrefixWords };
    cudaError_t err = cudaSuccess;
    while (true) {
        cudaMemsetAsync(gGpuShareKeys, 0xff,
                (size_t) gGpuShareCapacity * sizeof(int), gGpuComputeStream);
        gpuSegmentInitOutputKernel<<<1, 1, 0, gGpuComputeStream>>>(
                gGpuOutputControl[slot], candidate, fixedPrefixWords,
                gGpuOutputShareHits[slot], gGpuOutputShareMisses[slot]);
        const int rootCount = candidate * gGenericVarCount;
        gpuSegmentMarkAcceptedKernel<<<(rootCount + threads - 1) / threads,
                threads, 0, gGpuComputeStream>>>(
                gGenericHeap, generatedTop, fixedPrefixWords, gGpuEdgeRoots,
                edgeFirst, candidate, gGenericVarCount, gGpuShareKeys,
                gGpuShareCapacity, gGpuOutputControl[slot],
                gGpuOutputShareHits[slot], gGpuOutputShareMisses[slot]);
        const int shareBlocks = (gGpuShareCapacity + threads - 1) / threads;
        gpuSegmentMeasureMarkedKernel<<<shareBlocks, threads, 0,
                gGpuComputeStream>>>(gGenericHeap, generatedTop,
                gGpuShareKeys, gGpuShareCapacity, gGpuShareSizes,
                gGpuOutputControl[slot]);
        try {
            thrust::exclusive_scan(thrust::cuda::par.on(gGpuComputeStream),
                    thrust::device_pointer_cast(gGpuShareSizes),
                    thrust::device_pointer_cast(gGpuShareSizes
                            + gGpuShareCapacity),
                    thrust::device_pointer_cast(gGpuShareOffsets));
        } catch (...) {
            const int scanStatus = GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW;
            cudaMemcpyAsync(gGpuOutputControl[slot], &scanStatus, sizeof(int),
                    cudaMemcpyHostToDevice, gGpuComputeStream);
        }
        gpuSegmentAssignOffsetsKernel<<<shareBlocks, threads, 0,
                gGpuComputeStream>>>(gGpuShareKeys, gGpuShareCapacity,
                gGpuShareSizes, gGpuShareOffsets, fixedPrefixWords,
                gGpuOutputHeapWords, gGpuShareValues,
                gGpuOutputControl[slot] + 2, gGpuOutputControl[slot]);
        gpuSegmentCopyMarkedKernel<<<shareBlocks, threads, 0,
                gGpuComputeStream>>>(gGenericHeap, generatedTop,
                fixedPrefixWords, gGpuShareKeys, gGpuShareValues,
                gGpuShareCapacity, gGpuOutputHeap[slot], gGpuOutputHeapWords,
                gGpuOutputControl[slot]);
        gpuSegmentMapAcceptedRootsKernel<<<
                (rootCount + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(gGpuEdgeRoots, edgeFirst, candidate,
                gGenericVarCount, gGpuShareKeys, gGpuShareValues,
                gGpuShareCapacity, fixedPrefixWords, gGpuOutputRoots[slot],
                gGpuOutputControl[slot]);
        err = cudaMemcpyAsync(gGpuPinnedControl[slot],
                gGpuOutputControl[slot], 4U * sizeof(int),
                cudaMemcpyDeviceToHost, gGpuComputeStream);
        const std::chrono::steady_clock::time_point controlWaitBegin =
                std::chrono::steady_clock::now();
        if (err == cudaSuccess) err = cudaStreamSynchronize(gGpuComputeStream);
        gTransferD2HControlBytes += 4U * sizeof(int);
        gTransferD2HCalls++;
        gTransferD2HWaitNanos += genericElapsedNanos(controlWaitBegin);
        if (err != cudaSuccess) {
            jclass errorClass = env->FindClass("java/lang/RuntimeException");
            if (errorClass != NULL) env->ThrowNew(errorClass,
                    "checked GPU edge compaction failed");
            return false;
        }
        for (int i = 0; i < 4; i++) control[i] = gGpuPinnedControl[slot][i];
        if (control[0] == GPU_TLA_SUCC_STATUS_OK) break;
        if ((control[0] != GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW
                && control[0] != GPU_TLA_SUCC_STATUS_SHARE_OVERFLOW)
                || candidate <= 1) {
            jclass errorClass = env->FindClass("java/lang/IllegalStateException");
            if (errorClass != NULL) env->ThrowNew(errorClass,
                    "one checked GPU edge target exceeds output heap or sharing capacity");
            return false;
        }
        candidate = (candidate + 1) / 2;
    }

    const int outputWords = control[2];
    const int rootCount = candidate * gGenericVarCount;
    gpuSegmentCommitShareStatsKernel<<<1, 1, 0, gGpuComputeStream>>>(
            gGpuOutputShareHits[slot], gGpuOutputShareMisses[slot],
            gGpuShareHits, gGpuShareMisses);
    gpuSegmentPackRootsKernel<<<(rootCount + threads - 1) / threads,
            threads, 0, gGpuComputeStream>>>(gGpuOutputHeap[slot], outputWords,
            gGpuOutputRoots[slot], rootCount);
    cudaEventRecord(gGpuComputeDone[slot], gGpuComputeStream);
    cudaStreamWaitEvent(gGpuCopyStream, gGpuComputeDone[slot], 0);
    const size_t payloadBytes = (size_t) outputWords * sizeof(long long)
            + (size_t) rootCount * sizeof(int);
    err = cudaMemcpyAsync(gGpuPinnedHeap[slot], gGpuOutputHeap[slot],
            payloadBytes, cudaMemcpyDeviceToHost, gGpuCopyStream);
    if (err == cudaSuccess) {
        cudaEventRecord(gGpuCopyDone[slot], gGpuCopyStream);
        const std::chrono::steady_clock::time_point waitBegin =
                std::chrono::steady_clock::now();
        err = cudaEventSynchronize(gGpuCopyDone[slot]);
        gTransferD2HWaitNanos += genericElapsedNanos(waitBegin);
    }
    if (err != cudaSuccess) {
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass,
                "checked GPU edge payload transfer failed");
        return false;
    }
    gTransferD2HPayloadBytes += payloadBytes;
    gTransferD2HCalls++;
    gTransferDynamicHeapWords += outputWords;
    heapOut.assign(gGpuPinnedHeap[slot], gGpuPinnedHeap[slot] + outputWords);
    const int* packedRoots = reinterpret_cast<const int*>(
            gGpuPinnedHeap[slot] + outputWords);
    rootsOut.assign(packedRoots, packedRoots + rootCount);
    *edgeCountInOut = candidate;
    return true;
}

static bool gpuSegmentAppendEdges(JNIEnv* env, int edgeCount,
        int generatedTop, int fixedPrefixWords, int sourceBase,
        int sourceCount, std::vector<GpuSegmentEdgeBatch>& batches,
        GpuSegmentEdgeBatch& currentBatch) {
    int edgeFirst = 0;
    while (edgeFirst < edgeCount) {
        int candidate = edgeCount - edgeFirst;
        std::vector<long long> compactHeap;
        std::vector<int> compactRoots;
        if (!gpuSegmentCompactEdgeChunk(env, edgeFirst, &candidate,
                generatedTop, fixedPrefixWords, compactHeap, compactRoots)) {
            return false;
        }
        const size_t recordWords = (size_t) candidate
                * GPU_CHECKED_EDGE_RECORD_WORDS;
        const size_t appendBytes = compactHeap.size() * sizeof(long long)
                + compactRoots.size() * sizeof(int)
                + recordWords * sizeof(long long)
                + GPU_CHECKED_EDGE_DESCRIPTOR_WORDS * sizeof(int);
        if (!currentBatch.descriptors.empty()
                && gpuSegmentEdgeBatchBytes(currentBatch) + appendBytes
                        > (size_t) gGpuJavaBatchBytes) {
            batches.push_back(GpuSegmentEdgeBatch());
            batches.back().heap.swap(currentBatch.heap);
            batches.back().roots.swap(currentBatch.roots);
            batches.back().records.swap(currentBatch.records);
            batches.back().descriptors.swap(currentBatch.descriptors);
        }
        if (currentBatch.heap.size() > 2147483647U - compactHeap.size()
                || currentBatch.roots.size() > 2147483647U
                        - compactRoots.size()
                || currentBatch.records.size() > 2147483647U - recordWords) {
            jclass errorClass = env->FindClass("java/lang/OutOfMemoryError");
            if (errorClass != NULL) env->ThrowNew(errorClass,
                    "checked GPU edge JNI batch exceeds Java array capacity");
            return false;
        }
        const int heapOffset = (int) currentBatch.heap.size();
        const int rootsOffset = (int) currentBatch.roots.size();
        const int recordOffset = (int) currentBatch.records.size();
        currentBatch.heap.insert(currentBatch.heap.end(), compactHeap.begin(),
                compactHeap.end());
        currentBatch.roots.insert(currentBatch.roots.end(), compactRoots.begin(),
                compactRoots.end());
        currentBatch.records.resize(currentBatch.records.size() + recordWords);
        const cudaError_t recordErr = cudaMemcpy(
                currentBatch.records.data() + recordOffset,
                gGpuEdgeRecords + (size_t) edgeFirst
                        * GPU_CHECKED_EDGE_RECORD_WORDS,
                recordWords * sizeof(long long), cudaMemcpyDeviceToHost);
        if (recordErr != cudaSuccess) {
            jclass errorClass = env->FindClass("java/lang/RuntimeException");
            if (errorClass != NULL) env->ThrowNew(errorClass,
                    "checked GPU edge-record transfer failed");
            return false;
        }
        gTransferD2HPayloadBytes += recordWords * sizeof(long long);
        gTransferD2HCalls++;
        currentBatch.descriptors.push_back(heapOffset);
        currentBatch.descriptors.push_back((int) compactHeap.size());
        currentBatch.descriptors.push_back(rootsOffset);
        currentBatch.descriptors.push_back(candidate);
        currentBatch.descriptors.push_back(recordOffset);
        currentBatch.descriptors.push_back(sourceBase);
        currentBatch.descriptors.push_back(sourceCount);
        edgeFirst += candidate;
    }
    return true;
}

static jobjectArray gpuSegmentBuildJavaResult(JNIEnv* env,
        std::vector<GpuSegmentEdgeBatch>& edgeBatches,
        std::vector<GpuSegmentHostBatch>& acceptedBatches) {
    const size_t objectCount = 1U + edgeBatches.size() * 4U
            + acceptedBatches.size() * 3U;
    if (objectCount > 2147483647U) {
        jclass errorClass = env->FindClass("java/lang/OutOfMemoryError");
        if (errorClass != NULL) env->ThrowNew(errorClass,
                "checked GPU segmented result has too many JNI arrays");
        return NULL;
    }
    jclass objectClass = env->FindClass("java/lang/Object");
    if (objectClass == NULL) return NULL;
    jobjectArray result = env->NewObjectArray((jsize) objectCount,
            objectClass, NULL);
    if (result == NULL) return NULL;
    jintArray header = env->NewIntArray(2);
    const jint headerWords[2] = { (jint) edgeBatches.size(),
            (jint) acceptedBatches.size() };
    if (header == NULL) return NULL;
    env->SetIntArrayRegion(header, 0, 2, headerWords);
    env->SetObjectArrayElement(result, 0, header);
    env->DeleteLocalRef(header);

    jsize output = 1;
    for (size_t index = 0; index < edgeBatches.size(); index++) {
        GpuSegmentEdgeBatch& batch = edgeBatches[index];
        jlongArray heap = env->NewLongArray((jsize) batch.heap.size());
        jintArray roots = env->NewIntArray((jsize) batch.roots.size());
        jlongArray records = env->NewLongArray((jsize) batch.records.size());
        jintArray descriptors = env->NewIntArray(
                (jsize) batch.descriptors.size());
        if (heap == NULL || roots == NULL || records == NULL
                || descriptors == NULL) return NULL;
        if (!batch.heap.empty()) env->SetLongArrayRegion(heap, 0,
                (jsize) batch.heap.size(), (const jlong*) batch.heap.data());
        if (!batch.roots.empty()) env->SetIntArrayRegion(roots, 0,
                (jsize) batch.roots.size(), (const jint*) batch.roots.data());
        if (!batch.records.empty()) env->SetLongArrayRegion(records, 0,
                (jsize) batch.records.size(),
                (const jlong*) batch.records.data());
        if (!batch.descriptors.empty()) env->SetIntArrayRegion(descriptors, 0,
                (jsize) batch.descriptors.size(),
                (const jint*) batch.descriptors.data());
        env->SetObjectArrayElement(result, output++, heap);
        env->SetObjectArrayElement(result, output++, roots);
        env->SetObjectArrayElement(result, output++, records);
        env->SetObjectArrayElement(result, output++, descriptors);
        env->DeleteLocalRef(heap);
        env->DeleteLocalRef(roots);
        env->DeleteLocalRef(records);
        env->DeleteLocalRef(descriptors);
        if (env->ExceptionCheck()) return NULL;
    }
    for (size_t index = 0; index < acceptedBatches.size(); index++) {
        GpuSegmentHostBatch& batch = acceptedBatches[index];
        jlongArray heap = env->NewLongArray((jsize) batch.heap.size());
        jintArray roots = env->NewIntArray((jsize) batch.roots.size());
        jintArray descriptors = env->NewIntArray(
                (jsize) batch.descriptors.size());
        if (heap == NULL || roots == NULL || descriptors == NULL) return NULL;
        if (!batch.heap.empty()) env->SetLongArrayRegion(heap, 0,
                (jsize) batch.heap.size(), (const jlong*) batch.heap.data());
        if (!batch.roots.empty()) env->SetIntArrayRegion(roots, 0,
                (jsize) batch.roots.size(), (const jint*) batch.roots.data());
        if (!batch.descriptors.empty()) env->SetIntArrayRegion(descriptors, 0,
                (jsize) batch.descriptors.size(),
                (const jint*) batch.descriptors.data());
        env->SetObjectArrayElement(result, output++, heap);
        env->SetObjectArrayElement(result, output++, roots);
        env->SetObjectArrayElement(result, output++, descriptors);
        env->DeleteLocalRef(heap);
        env->DeleteLocalRef(roots);
        env->DeleteLocalRef(descriptors);
        if (env->ExceptionCheck()) return NULL;
    }
    return result;
}

static bool gpuSegmentEnsureInputBuffers(JNIEnv* env, int heapWords,
        int rootWords) {
    heapWords = heapWords > 0 ? heapWords : 1;
    rootWords = rootWords > 0 ? rootWords : 1;
    if (gGpuInputHeap[0] != NULL && gGpuInputRoots[0] != NULL
            && heapWords <= gGpuInputHeapCapacity
            && rootWords <= gGpuInputRootsCapacity) return true;
    if (gGpuComputeStream) cudaStreamSynchronize(gGpuComputeStream);
    if (gGpuUploadStream) cudaStreamSynchronize(gGpuUploadStream);
    for (int slot = 0; slot < 2; slot++) {
        if (gGpuInputHeap[slot]) cudaFree(gGpuInputHeap[slot]);
        if (gGpuInputRoots[slot]) cudaFree(gGpuInputRoots[slot]);
        if (gGpuPinnedInputHeap[slot]) cudaFreeHost(gGpuPinnedInputHeap[slot]);
        if (gGpuPinnedInputRoots[slot]) cudaFreeHost(gGpuPinnedInputRoots[slot]);
        gGpuInputHeap[slot] = NULL;
        gGpuInputRoots[slot] = NULL;
        gGpuPinnedInputHeap[slot] = NULL;
        gGpuPinnedInputRoots[slot] = NULL;
    }
    const int heapCapacity = nextPow2Int(heapWords);
    const int rootsCapacity = nextPow2Int(rootWords);
    cudaError_t err = cudaSuccess;
    for (int slot = 0; slot < 2 && err == cudaSuccess; slot++) {
        err = cudaMalloc(&gGpuInputHeap[slot],
                (size_t) heapCapacity * sizeof(long long));
        if (err == cudaSuccess) err = cudaMalloc(&gGpuInputRoots[slot],
                (size_t) rootsCapacity * sizeof(int));
        if (err == cudaSuccess) err = cudaHostAlloc(
                (void**) &gGpuPinnedInputHeap[slot],
                (size_t) heapCapacity * sizeof(long long),
                cudaHostAllocDefault);
        if (err == cudaSuccess) err = cudaHostAlloc(
                (void**) &gGpuPinnedInputRoots[slot],
                (size_t) rootsCapacity * sizeof(int), cudaHostAllocDefault);
    }
    if (err != cudaSuccess) {
        for (int slot = 0; slot < 2; slot++) {
            if (gGpuInputHeap[slot]) cudaFree(gGpuInputHeap[slot]);
            if (gGpuInputRoots[slot]) cudaFree(gGpuInputRoots[slot]);
            if (gGpuPinnedInputHeap[slot]) cudaFreeHost(gGpuPinnedInputHeap[slot]);
            if (gGpuPinnedInputRoots[slot]) cudaFreeHost(gGpuPinnedInputRoots[slot]);
            gGpuInputHeap[slot] = NULL;
            gGpuInputRoots[slot] = NULL;
            gGpuPinnedInputHeap[slot] = NULL;
            gGpuPinnedInputRoots[slot] = NULL;
        }
        gGpuInputHeapCapacity = 0;
        gGpuInputRootsCapacity = 0;
        char message[256];
        snprintf(message, sizeof(message),
                "checked GPU input pipeline allocation failed: %s",
                cudaGetErrorString(err));
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, message);
        return false;
    }
    gGpuInputHeapCapacity = heapCapacity;
    gGpuInputRootsCapacity = rootsCapacity;
    for (int slot = 0; slot < 2; slot++) {
        cudaEventRecord(gGpuInputConsumed[slot], gGpuComputeStream);
    }
    return true;
}

static bool gpuSegmentScheduleInput(JNIEnv* env, int slot,
        const jlong* hostDynamic, int dynamicWords, const jint* hostRoots,
        int rootsLen) {
    const std::chrono::steady_clock::time_point waitBegin =
            std::chrono::steady_clock::now();
    cudaError_t err = cudaEventSynchronize(gGpuInputConsumed[slot]);
    gTransferH2DWaitNanos += genericElapsedNanos(waitBegin);
    if (err == cudaSuccess && dynamicWords > 0) {
        memcpy(gGpuPinnedInputHeap[slot], hostDynamic,
                (size_t) dynamicWords * sizeof(long long));
        err = cudaMemcpyAsync(gGpuInputHeap[slot],
                gGpuPinnedInputHeap[slot],
                (size_t) dynamicWords * sizeof(long long),
                cudaMemcpyHostToDevice, gGpuUploadStream);
        gTransferH2DBytes += (unsigned long long) dynamicWords
                * sizeof(long long);
        gTransferH2DCalls++;
    }
    if (err == cudaSuccess) {
        memcpy(gGpuPinnedInputRoots[slot], hostRoots,
                (size_t) rootsLen * sizeof(int));
        err = cudaMemcpyAsync(gGpuInputRoots[slot],
                gGpuPinnedInputRoots[slot],
                (size_t) rootsLen * sizeof(int), cudaMemcpyHostToDevice,
                gGpuUploadStream);
        gTransferH2DBytes += (unsigned long long) rootsLen * sizeof(int);
        gTransferH2DCalls++;
    }
    if (err == cudaSuccess) {
        err = cudaEventRecord(gGpuInputReady[slot], gGpuUploadStream);
    }
    if (err != cudaSuccess) {
        char message[256];
        snprintf(message, sizeof(message),
                "checked GPU input prefetch failed: %s",
                cudaGetErrorString(err));
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, message);
        return false;
    }
    return true;
}


static int genericHostObjectWords(long long header);

// Each reachable object is emitted once in CheckedValueEncoder's word format.
static bool gpuSegmentReportReachable(std::vector<int>& pending, int heapTop) {
    std::unordered_set<int> seen;
    for (size_t i = 0; i < pending.size(); ++i) {
        const int offset = pending[i];
        if (!seen.insert(offset).second) continue;
        long long header;
        if (offset < 0 || offset >= heapTop || cudaMemcpy(&header, gGenericHeap + offset,
                sizeof(header), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        const int words = genericHostObjectWords(header);
        if (words <= 0 || words > heapTop - offset) return false;
        std::vector<long long> object(words);
        if (cudaMemcpy(object.data(), gGenericHeap + offset, words * sizeof(long long),
                cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        fprintf(stderr, "GPU_WITNESS object %d", offset);
        for (long long word : object) fprintf(stderr, " %lld", word);
        fputc('\n', stderr);
        int firstChild = words;
        switch (gpuTlaTag(header)) {
        case GPU_TLA_TAG_TUPLE: case GPU_TLA_TAG_SET_ENUM: firstChild = 1; break;
        case GPU_TLA_TAG_RECORD: firstChild = 1 + gpuTlaArity(header); break;
        case GPU_TLA_TAG_FCN_RCD:
            firstChild = gpuTlaAux(header) == GPU_TLA_FCN_DOMAIN_INTERVAL ? 3 : 1;
            break;
        }
        for (int child = firstChild; child < words; ++child) pending.push_back((int)object[child]);
    }
    return true;
}

static bool gpuSegmentReportWitness(const CheckedPropertyWitness& witness, int sourceCount,
        int heapTop) {
    if (witness.source < 0 || witness.source >= sourceCount) return false;
    std::vector<int> pending(gGenericVarCount);
    if (cudaMemcpy(pending.data(), gGenericStateRoots + (size_t)witness.source * gGenericVarCount,
            pending.size() * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    fprintf(stderr, "GPU_WITNESS sourceRoots");
    for (int offset : pending) fprintf(stderr, " %d", offset);
    fprintf(stderr, "\nGPU_WITNESS targetRoots");
    for (int v = 0; v < gGenericVarCount; ++v) fprintf(stderr, " %d", witness.roots[v]);
    fputc('\n', stderr);
    pending.insert(pending.end(), witness.roots, witness.roots + gGenericVarCount);
    return gpuSegmentReportReachable(pending, heapTop);
}

static bool gpuSegmentReportFiniteStateFailure(int heapTop) {
    if (!gFiniteStateHeap) return false;
    FiniteStateDomainFailure failure;
    if (cudaMemcpyFromSymbol(&failure, dFiniteStateDomainFailure, sizeof(failure)) != cudaSuccess
            || failure.variable < 0) return false;
    fprintf(stderr, "GPU finite state domain violation variable=%d\n", failure.variable);
    fprintf(stderr, "GPU_WITNESS targetRoots");
    for (int i = 0; i < gGenericVarCount; ++i) fprintf(stderr, " %d", failure.roots[i]);
    fputc('\n', stderr);
    try {
        std::vector<int> pending(failure.roots, failure.roots + gGenericVarCount);
        if (!gpuSegmentReportReachable(pending, heapTop)) {
            fprintf(stderr, "GPU_WITNESS incomplete (device read failed)\n");
        }
    } catch (const std::bad_alloc&) {
        fprintf(stderr, "GPU_WITNESS incomplete (host allocation failed)\n");
    }
    return true;
}

static bool gpuSegmentProcessInput(JNIEnv* env, int inputSlot,
        int dynamicWords, int rootsLen, int fixedPrefixWords,
        int branchLen, int opLen, int exprProgramLen,
        GpuSegmentPendingCopy* pending, std::vector<GpuSegmentHostBatch>& batches,
        GpuSegmentHostBatch& currentBatch,
        std::vector<GpuSegmentEdgeBatch>& edgeBatches,
        GpuSegmentEdgeBatch& currentEdgeBatch,
        GpuSegmentPendingEdgeCopy* pendingEdges, int sourceBase,
        int* sequence, jobject csrConsumer, jmethodID csrAcceptMethod,
        bool directInput) {
    const int stateCount = rootsLen / gGenericVarCount;
    const int edgeSlot = gGpuCompactEdges ? inputSlot : 0;
    if (gGpuCompactEdges) gpuSegmentWaitForCsrSlot(edgeSlot);
    GpuCheckedEdgeControl* activeEdgeControl = edgeSlot == 0
            ? gGpuEdgeControl : gGpuEdgeControlAlt;
    long long* activeEdgeRecords = edgeSlot == 0
            ? gGpuEdgeRecords : gGpuEdgeRecordsAlt;
    cudaError_t err = cudaSuccess;
    if (!directInput) {
        err = cudaStreamWaitEvent(gGpuComputeStream, gGpuInputReady[inputSlot], 0);
    }
    if (!directInput && err == cudaSuccess && dynamicWords > 0) {
        err = cudaMemcpyAsync(gGenericHeap + fixedPrefixWords,
                gGpuInputHeap[inputSlot],
                (size_t) dynamicWords * sizeof(long long), cudaMemcpyDeviceToDevice,
                gGpuComputeStream);
    }
    if (!directInput && err == cudaSuccess) {
        err = cudaMemcpyAsync(gGenericStateRoots, gGpuInputRoots[inputSlot],
                (size_t) rootsLen * sizeof(int), cudaMemcpyDeviceToDevice,
                gGpuComputeStream);
    }
    if (!directInput && err == cudaSuccess) {
        err = cudaEventRecord(gGpuInputConsumed[inputSlot],
                gGpuComputeStream);
    }
    if (err != cudaSuccess) {
        char message[256];
        snprintf(message, sizeof(message), "generic GPU segmented input consume failed: %s",
                cudaGetErrorString(err));
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, message);
        return false;
    }

    const int sourceTop = fixedPrefixWords + dynamicWords;
    const int threads = 128;
    if (gFingerprintOrderCache) {
        // Only the incoming immutable graph is eligible. Reset before reusing
        // offsets in the next segment, on the same stream as fingerprinting.
        resetFingerprintOrderCache<<<fingerprintOrderCacheSlots / threads, threads,
                0, gGpuComputeStream>>>(gGenericHeap, sourceTop);
    }
    const bool previouslyChecked = gGenericDepth > 0 && gSemanticPendingEnabled
            && !gGpuCaptureEdges && gSemanticViewMode == 0
            && gSemanticPendingPermutationCount == 1;
    gpuSegmentFillIndicesKernel<<<(stateCount + threads - 1) / threads, threads, 0,
            gGpuComputeStream>>>(gGenericCurrent, stateCount, previouslyChecked);
    cudaMemsetAsync(gGpuAcceptedCount, 0, sizeof(int), gGpuComputeStream);
    cudaMemsetAsync(gGenericStateCount, 0, sizeof(int), gGpuComputeStream);
    cudaMemsetAsync(gGenericOverflow, 0, sizeof(int), gGpuComputeStream);
    cudaMemsetAsync(gGenericStatus, 0, sizeof(int), gGpuComputeStream);
    if (activeEdgeControl != NULL) {
        cudaMemsetAsync(gGpuEdgeCount, 0, sizeof(int), gGpuComputeStream);
        cudaMemsetAsync(gGpuSourceSuccessorCounts, 0,
                (size_t) stateCount * sizeof(int), gGpuComputeStream);
        cudaMemsetAsync(gGpuPropertyViolationOrdinal, 0xff, sizeof(int),
                gGpuComputeStream);
        cudaMemsetAsync(gGpuFailureSource, 0xff, sizeof(int),
                gGpuComputeStream);
        cudaMemsetAsync(gGpuSourceActionEnabled, 0,
                (size_t) stateCount * sizeof(unsigned long long),
                gGpuComputeStream);
    }
    cudaMemcpyAsync(gGenericHeapTop, &sourceTop, sizeof(int), cudaMemcpyHostToDevice,
            gGpuComputeStream);
    const GpuCsrLayout sourceLayout = gpuCsrLayout(stateCount, 0);
    unsigned long long* sourceStateLabels = NULL;
    unsigned long long* sourceSelfActionMask = NULL;
    unsigned char* sourceSelfLoopPresence = NULL;
    unsigned long long* sourceFairnessEnabledMask = NULL;
    if (gGpuCompactEdges) {
        // This slot is producer-owned after its previous consumer released it.
        // Initialize the source sections and their padding before metadata writes.
        err = cudaMemsetAsync(gGpuCsrDevice[edgeSlot], 0,
                sourceLayout.bytes, gGpuComputeStream);
        if (err != cudaSuccess) {
            jclass errorClass = env->FindClass("java/lang/IllegalStateException");
            if (errorClass != NULL) env->ThrowNew(errorClass,
                    "checked GPU CSR source initialization failed");
            return false;
        }
        long long* sourceFingerprints = reinterpret_cast<long long*>(
                gGpuCsrDevice[edgeSlot] + sourceLayout.sourceFingerprints);
        int* sourceIds = reinterpret_cast<int*>(
                gGpuCsrDevice[edgeSlot] + sourceLayout.sourceIds);
        sourceStateLabels = reinterpret_cast<unsigned long long*>(
                gGpuCsrDevice[edgeSlot] + sourceLayout.sourceStateLabels);
        sourceSelfActionMask = reinterpret_cast<unsigned long long*>(
                gGpuCsrDevice[edgeSlot] + sourceLayout.sourceSelfActionMask);
        sourceSelfLoopPresence = reinterpret_cast<unsigned char*>(
                gGpuCsrDevice[edgeSlot] + sourceLayout.sourceSelfLoopPresence);
        sourceFairnessEnabledMask = reinterpret_cast<unsigned long long*>(
                gGpuCsrDevice[edgeSlot]
                        + sourceLayout.sourceFairnessEnabledMask);
        cudaMemsetAsync(sourceFairnessEnabledMask, 0,
                (size_t) stateCount * sizeof(unsigned long long),
                gGpuComputeStream);
        if (gSemanticViewMode != 0) {
        if (gGenericHasCalls) {
if (!gpuTlaEnsureCallScratch(env, (size_t) ((stateCount + threads - 1) / threads) * threads)) return false;
genericCheckedCollectSourceMetadataKernel<true, true><<<
                (stateCount + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(gGenericResidentBranch, branchLen,
                gGenericResidentOp, opLen, gGenericResidentExprProgram,
                gGenericResidentExprStarts, gGenericResidentExprLens,
                gGenericHeap, gGenericStateRoots, gGenericCurrent, stateCount,
                gGenericVisited, gGenericHashCapacity, gGenericHeapTop,
                gGenericHeapWords, gGenericStatus, activeEdgeControl,
                sourceFingerprints, sourceIds, sourceStateLabels,
                sourceSelfActionMask, sourceSelfLoopPresence);
} else {
genericCheckedCollectSourceMetadataKernel<true><<<
                (stateCount + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(gGenericResidentBranch, branchLen,
                gGenericResidentOp, opLen, gGenericResidentExprProgram,
                gGenericResidentExprStarts, gGenericResidentExprLens,
                gGenericHeap, gGenericStateRoots, gGenericCurrent, stateCount,
                gGenericVisited, gGenericHashCapacity, gGenericHeapTop,
                gGenericHeapWords, gGenericStatus, activeEdgeControl,
                sourceFingerprints, sourceIds, sourceStateLabels,
                sourceSelfActionMask, sourceSelfLoopPresence);
}
        } else {
        if (gGenericHasCalls) {
if (!gpuTlaEnsureCallScratch(env, (size_t) ((stateCount + threads - 1) / threads) * threads)) return false;
genericCheckedCollectSourceMetadataKernel<false, true><<<
                (stateCount + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(gGenericResidentBranch, branchLen,
                gGenericResidentOp, opLen, gGenericResidentExprProgram,
                gGenericResidentExprStarts, gGenericResidentExprLens,
                gGenericHeap, gGenericStateRoots, gGenericCurrent, stateCount,
                gGenericVisited, gGenericHashCapacity, gGenericHeapTop,
                gGenericHeapWords, gGenericStatus, activeEdgeControl,
                sourceFingerprints, sourceIds, sourceStateLabels,
                sourceSelfActionMask, sourceSelfLoopPresence);
} else {
genericCheckedCollectSourceMetadataKernel<false><<<
                (stateCount + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(gGenericResidentBranch, branchLen,
                gGenericResidentOp, opLen, gGenericResidentExprProgram,
                gGenericResidentExprStarts, gGenericResidentExprLens,
                gGenericHeap, gGenericStateRoots, gGenericCurrent, stateCount,
                gGenericVisited, gGenericHashCapacity, gGenericHeapTop,
                gGenericHeapWords, gGenericStatus, activeEdgeControl,
                sourceFingerprints, sourceIds, sourceStateLabels,
                sourceSelfActionMask, sourceSelfLoopPresence);
}
        }
    }
    if (gGpuCaptureStuttering) {
        if (gSemanticViewMode != 0) {
        if (gGenericHasCalls) {
if (!gpuTlaEnsureCallScratch(env, (size_t) ((stateCount + threads - 1) / threads) * threads)) return false;
genericCheckedStageStutteringEdgesKernel<true, true><<<
                (stateCount + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(gGenericResidentExprProgram,
                gGenericResidentExprStarts, gGenericResidentExprLens,
                gGenericHeap, gGenericStateRoots, gGenericCurrent,
                stateCount, gGenericVisited, gGenericHashCapacity,
                gGenericHeapTop, gGenericHeapWords, gGenericStatus,
                activeEdgeControl, sourceStateLabels,
                sourceSelfActionMask, sourceSelfLoopPresence);
} else {
genericCheckedStageStutteringEdgesKernel<true><<<
                (stateCount + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(gGenericResidentExprProgram,
                gGenericResidentExprStarts, gGenericResidentExprLens,
                gGenericHeap, gGenericStateRoots, gGenericCurrent,
                stateCount, gGenericVisited, gGenericHashCapacity,
                gGenericHeapTop, gGenericHeapWords, gGenericStatus,
                activeEdgeControl, sourceStateLabels,
                sourceSelfActionMask, sourceSelfLoopPresence);
}
        } else {
        if (gGenericHasCalls) {
if (!gpuTlaEnsureCallScratch(env, (size_t) ((stateCount + threads - 1) / threads) * threads)) return false;
genericCheckedStageStutteringEdgesKernel<false, true><<<
                (stateCount + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(gGenericResidentExprProgram,
                gGenericResidentExprStarts, gGenericResidentExprLens,
                gGenericHeap, gGenericStateRoots, gGenericCurrent,
                stateCount, gGenericVisited, gGenericHashCapacity,
                gGenericHeapTop, gGenericHeapWords, gGenericStatus,
                activeEdgeControl, sourceStateLabels,
                sourceSelfActionMask, sourceSelfLoopPresence);
} else {
genericCheckedStageStutteringEdgesKernel<false><<<
                (stateCount + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(gGenericResidentExprProgram,
                gGenericResidentExprStarts, gGenericResidentExprLens,
                gGenericHeap, gGenericStateRoots, gGenericCurrent,
                stateCount, gGenericVisited, gGenericHashCapacity,
                gGenericHeapTop, gGenericHeapWords, gGenericStatus,
                activeEdgeControl, sourceStateLabels,
                sourceSelfActionMask, sourceSelfLoopPresence);
}
        }
    }
    // Optional attribution only. Events use the existing compute stream fence;
    // no extra synchronization and no device code or scheduling change.
    struct FusedTimer {
        cudaEvent_t begin = NULL, end = NULL;
        bool enabled;
        cudaError_t error = cudaSuccess;
        FusedTimer() : enabled(getenv("TLC_GPU_NORMALIZED64_EVENTS") != NULL
                && strcmp(getenv("TLC_GPU_NORMALIZED64_EVENTS"), "1") == 0) {
            if (enabled) {
                error = cudaEventCreate(&begin);
                if (error == cudaSuccess) error = cudaEventCreate(&end);
                if (error == cudaSuccess) error = cudaEventRecord(begin, gGpuComputeStream);
            }
        }
        ~FusedTimer() { if (begin) cudaEventDestroy(begin); if (end) cudaEventDestroy(end); }
    } fusedTimer;
    if (fusedTimer.error != cudaSuccess) {
        gpuCsrCycleInvalid(env, cudaGetErrorString(fusedTimer.error));
        return false;
    }
    int launchCount = 0;
    int minSources = stateCount;
    int maxSources = 0;
    const int tasksPerSource = gGenericNextTasks ? gGenericNextTaskCount : gGenericEnumParts;
    for (int begin = 0; begin < stateCount;) {
        int launchCapacity = gGenericHasCalls && gGenericBatchStates > 16384 ? 16384 : gGenericBatchStates;
        if (gInvariantLanes > 0) launchCapacity = std::min(launchCapacity, gInvariantLanes);
        launchCapacity = std::max(1, launchCapacity / tasksPerSource);
        const int count = stateCount - begin < launchCapacity ? stateCount - begin : launchCapacity;
        if (fusedTimer.enabled) {
            ++launchCount;
            minSources = std::min(minSources, count);
            maxSources = std::max(maxSources, count);
            fprintf(stderr, "CHECKED_NEXT_LAUNCH source=%d sources=%d tasksPerSource=%d\n",
                    sourceBase + begin, count, tasksPerSource);
        }
        begin += count;
        const int sourceBegin = begin - count;
        if (gSemanticViewMode != 0) {
        if (gGenericHasCalls) {
genericResidentStepKernel<true, true><<<(count * tasksPerSource + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(
                gGenericResidentBranch, branchLen, gGenericResidentOp, opLen,
                gGenericResidentExprProgram, gGenericResidentExprStarts, gGenericResidentExprLens,
                gGenericHeap, gGenericStateRoots, gGpuAcceptedRoots, gGenericCurrent + sourceBegin, count,
                gGpuAcceptedIndices, gGpuAcceptedCount, gGenericStateCount, gGenericVisited,
                gGenericOverflow, gGenericStatus, gGenericHeapTop, gGenericHeapWords,
                gGenericGenerated, gGenericHashCapacity, gGenericMaxStates, gGenericVarCount,
                sourceBegin, activeEdgeControl, gGenericEnumParts,
                gGenericNextTasks, gGenericNextTaskCount, gGenerationAdjacentSources);
} else {
genericResidentStepKernel<true><<<(count * tasksPerSource + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(
                gGenericResidentBranch, branchLen, gGenericResidentOp, opLen,
                gGenericResidentExprProgram, gGenericResidentExprStarts, gGenericResidentExprLens,
                gGenericHeap, gGenericStateRoots, gGpuAcceptedRoots, gGenericCurrent + sourceBegin, count,
                gGpuAcceptedIndices, gGpuAcceptedCount, gGenericStateCount, gGenericVisited,
                gGenericOverflow, gGenericStatus, gGenericHeapTop, gGenericHeapWords,
                gGenericGenerated, gGenericHashCapacity, gGenericMaxStates, gGenericVarCount,
                sourceBegin, activeEdgeControl, gGenericEnumParts,
                gGenericNextTasks, gGenericNextTaskCount, gGenerationAdjacentSources);
}
        } else {
        if (gGenericHasCalls) {
genericResidentStepKernel<false, true><<<(count * tasksPerSource + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(
                gGenericResidentBranch, branchLen, gGenericResidentOp, opLen,
                gGenericResidentExprProgram, gGenericResidentExprStarts, gGenericResidentExprLens,
                gGenericHeap, gGenericStateRoots, gGpuAcceptedRoots, gGenericCurrent + sourceBegin, count,
                gGpuAcceptedIndices, gGpuAcceptedCount, gGenericStateCount, gGenericVisited,
                gGenericOverflow, gGenericStatus, gGenericHeapTop, gGenericHeapWords,
                gGenericGenerated, gGenericHashCapacity, gGenericMaxStates, gGenericVarCount,
                sourceBegin, activeEdgeControl, gGenericEnumParts,
                gGenericNextTasks, gGenericNextTaskCount, gGenerationAdjacentSources);
} else {
genericResidentStepKernel<false><<<(count * tasksPerSource + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(
                gGenericResidentBranch, branchLen, gGenericResidentOp, opLen,
                gGenericResidentExprProgram, gGenericResidentExprStarts, gGenericResidentExprLens,
                gGenericHeap, gGenericStateRoots, gGpuAcceptedRoots, gGenericCurrent + sourceBegin, count,
                gGpuAcceptedIndices, gGpuAcceptedCount, gGenericStateCount, gGenericVisited,
                gGenericOverflow, gGenericStatus, gGenericHeapTop, gGenericHeapWords,
                gGenericGenerated, gGenericHashCapacity, gGenericMaxStates, gGenericVarCount,
                sourceBegin, activeEdgeControl, gGenericEnumParts,
                gGenericNextTasks, gGenericNextTaskCount, gGenerationAdjacentSources);
}
        }
    }
    if (fusedTimer.enabled) {
        fusedTimer.error = cudaEventRecord(fusedTimer.end, gGpuComputeStream);
        if (fusedTimer.error != cudaSuccess) {
            gpuCsrCycleInvalid(env, cudaGetErrorString(fusedTimer.error));
            return false;
        }
    }
    if (gGpuCheckDeadlock) {
        genericCheckedDetectDeadlockKernel<<<
                (stateCount + threads - 1) / threads, threads, 0,
                gGpuComputeStream>>>(stateCount, gGenericStatus,
                activeEdgeControl);
    }
    if (gGpuLivenessWeakFairMask != 0ULL && activeEdgeControl != NULL) {
        int fairnessBlocks = (gGpuEdgeCapacity + threads - 1) / threads;
        if (fairnessBlocks > 1024) fairnessBlocks = 1024;
        genericCheckedFinalizeLivenessLabelsKernel<<<
                fairnessBlocks, threads, 0,
                gGpuComputeStream>>>(activeEdgeControl);
        if (gGpuCompactEdges) {
            genericCheckedFinalizeImplicitSelfLabelsKernel<<<
                    (stateCount + threads - 1) / threads, threads, 0,
                    gGpuComputeStream>>>(stateCount, activeEdgeControl,
                    sourceSelfActionMask);
        }
    }
    if (gGpuCompactEdges && sourceFairnessEnabledMask != NULL
            && gGpuSourceActionEnabled != NULL
            && gGpuLivenessWeakFairMask != 0ULL) {
        // Keep the per-source fairness summary in the same CSR packet.  The
        // copy is ordered after label finalization on the compute stream and
        // therefore adds no host round trip.
        cudaMemcpyAsync(sourceFairnessEnabledMask, gGpuSourceActionEnabled,
                (size_t) stateCount * sizeof(unsigned long long),
                cudaMemcpyDeviceToDevice, gGpuComputeStream);
    }
    gpuSegmentCollectGenerationKernel<<<1, 1, 0, gGpuComputeStream>>>(gGenericStatus,
            gGenericOverflow, gGpuAcceptedCount, gGenericHeapTop,
            activeEdgeControl == NULL ? NULL : gGpuEdgeCount,
            activeEdgeControl == NULL ? NULL : gGpuPropertyViolationOrdinal,
            activeEdgeControl == NULL ? NULL : gGpuFailureSource,
            gGpuOutputControl[0]);
    err = cudaGetLastError();
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(gGpuPinnedControl[0], gGpuOutputControl[0], 8U * sizeof(int),
                cudaMemcpyDeviceToHost, gGpuComputeStream);
    }
    gTransferD2HControlBytes += 8U * sizeof(int);
    gTransferD2HCalls++;
    if (err == cudaSuccess) err = cudaStreamSynchronize(gGpuComputeStream);
    if (err == cudaSuccess && fusedTimer.enabled) {
        float milliseconds = 0.0f;
        err = cudaEventElapsedTime(&milliseconds, fusedTimer.begin, fusedTimer.end);
        if (err == cudaSuccess) printf("NORMALIZED_FUSED_EVENT mode=%d source_base=%d sources=%d ms=%.6f\n",
                gSemanticIdentityMode, sourceBase, stateCount, (double)milliseconds);
        if (err == cudaSuccess) fprintf(stderr, "CHECKED_NEXT_SEGMENT sources=%d launches=%d min=%d max=%d\n",
                stateCount, launchCount, minSources, maxSources);
    }
    int status = err == cudaSuccess ? gGpuPinnedControl[0][0] : 1000 + (int) err;
    const int overflow = err == cudaSuccess ? gGpuPinnedControl[0][1] : 1;
    const int acceptedCount = err == cudaSuccess ? gGpuPinnedControl[0][2] : -1;
    const int generatedTop = err == cudaSuccess ? gGpuPinnedControl[0][3] : sourceTop;
    int edgeCount = err == cudaSuccess ? gGpuPinnedControl[0][4] : -1;
    const int failureSource = err == cudaSuccess
            ? gGpuPinnedControl[0][6] : -1;
    if (generatedTop > gGenericPeakHeapWords) gGenericPeakHeapWords = generatedTop;
    if (status != GPU_TLA_SUCC_STATUS_OK || overflow != 0
            || acceptedCount < 0 || acceptedCount > gGenericMaxStates
            || edgeCount < 0 || edgeCount > gGpuEdgeCapacity) {
        if (err == cudaSuccess && gpuSegmentReportFiniteStateFailure(std::min(generatedTop, gGenericHeapWords))) {
            gpuCsrCycleInvalid(env, "mode 4 successor is outside the finite state dictionary");
            return false;
        }
        if (err == cudaSuccess && fingerprintTraversalFailed(env)) return false;
        if (status == GPU_TLA_SUCC_STATUS_OK) status = GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED;
        cudaMemcpy(gGenericStatus, &status, sizeof(int), cudaMemcpyHostToDevice);
        char message[384];
        if (status == GPU_TLA_SUCC_STATUS_ACTION_PROPERTY_VIOLATED
                || status == GPU_TLA_SUCC_STATUS_INVARIANT_VIOLATED) {
            CheckedPropertyWitness witness;
            if (cudaMemcpyFromSymbol(&witness, dCheckedPropertyWitness, sizeof(witness)) == cudaSuccess) {
                snprintf(message, sizeof(message), status == GPU_TLA_SUCC_STATUS_ACTION_PROPERTY_VIOLATED
                        ? "checked GPU action property %d is violated at source ordinal %d"
                        : "checked GPU invariant %d is violated by a successor of source ordinal %d",
                        witness.property, sourceBase + witness.source);
                try {
                    if (!gpuSegmentReportWitness(witness, stateCount, std::min(generatedTop, gGenericHeapWords)))
                        fprintf(stderr, "GPU_WITNESS incomplete (device read failed)\n");
                } catch (const std::bad_alloc&) {
                    fprintf(stderr, "GPU_WITNESS incomplete (host allocation failed)\n");
                }
            } else {
                snprintf(message, sizeof(message), "checked GPU property violation (status=%d, witness unavailable)", status);
            }
        } else if (status == GPU_TLA_SUCC_STATUS_DEADLOCK) {
            snprintf(message, sizeof(message),
                    "checked GPU deadlock detected at source ordinal %d",
                    sourceBase + failureSource);
        } else {
            snprintf(message, sizeof(message),
                    "generic GPU segmented successor staging failed (status=%d, accepted=%d, edgeCount=%d, stateCapacity=%d, edgeCapacity=%d)",
                    status, acceptedCount, edgeCount, gGenericMaxStates,
                    gGpuEdgeCapacity);
        }
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, message);
        return false;
    }
#ifdef TLC_INVARIANT_DIAGNOSTICS
    unsigned long long fpCandidates = 0, fpHits = 0, propertyCandidates = 0;
    unsigned long long propertyGroups = 0, propertyCooperative = 0, planned = 0;
    if (cudaMemcpyFromSymbol(&fpCandidates, fingerprintOrderCandidates, sizeof(fpCandidates)) == cudaSuccess
            && cudaMemcpyFromSymbol(&fpHits, fingerprintOrderHits, sizeof(fpHits)) == cudaSuccess
            && cudaMemcpyFromSymbol(&propertyCandidates, projectedCandidates, sizeof(propertyCandidates)) == cudaSuccess
            && cudaMemcpyFromSymbol(&propertyGroups, projectedWaves, sizeof(propertyGroups)) == cudaSuccess
            && cudaMemcpyFromSymbol(&propertyCooperative, cooperativeWaves, sizeof(propertyCooperative)) == cudaSuccess
            && cudaMemcpyFromSymbol(&planned, plannedNextCandidates, sizeof(planned)) == cudaSuccess) {
        fprintf(stderr, "GENERAL_GPU_COVERAGE fingerprintLookups=%llu fingerprintHits=%llu "
                "invariantCandidates=%llu invariantGroups=%llu cooperativeGroups=%llu nextCandidates=%llu\n",
                fpCandidates, fpHits, propertyCandidates, propertyGroups, propertyCooperative, planned);
    }
    unsigned long long invocations[diagnosticOrdinals], candidates = 0, leaders = 0;
    if (cudaMemcpyFromSymbol(invocations, invariantInvocations, sizeof(invocations)) == cudaSuccess) {
        for (int i = 0; i < diagnosticOrdinals; ++i) {
            if (invocations[i]) fprintf(stderr, "INV_CALL property=%d count=%llu\n", i, invocations[i]);
        }
        if (cudaMemcpyFromSymbol(&candidates, checkedCandidateLanes, sizeof(candidates)) == cudaSuccess &&
                cudaMemcpyFromSymbol(&leaders, checkedLeaders, sizeof(leaders)) == cudaSuccess)
            fprintf(stderr, "INV_GROUP candidates=%llu leaders=%llu\n", candidates, leaders);
    }
    unsigned long long reuseChecks = 0, reused = 0;
    if (cudaMemcpyFromSymbol(&reuseChecks, invariantReuseChecks, sizeof(reuseChecks)) == cudaSuccess
            && cudaMemcpyFromSymbol(&reused, invariantReused, sizeof(reused)) == cudaSuccess)
        fprintf(stderr, "INV_REUSE eligible=%llu reused=%llu\n", reuseChecks, reused);
    unsigned long long lanes = 0, elements = 0;
    if (cudaMemcpyFromSymbol(&lanes, powersetLanes, sizeof(lanes)) == cudaSuccess
            && cudaMemcpyFromSymbol(&elements, powersetElements, sizeof(elements)) == cudaSuccess)
        fprintf(stderr, "INV_POWERSET_WARP lanes=%llu elements=%llu\n", lanes, elements);
    InvariantMemoMetric memo[diagnosticOrdinals][invariantMemoSlots];
    if (cudaMemcpyFromSymbol(memo, invariantMemoMetrics, sizeof(memo)) == cudaSuccess) {
        for (int i = 0; i < diagnosticOrdinals; ++i) for (int id = 0; id < invariantMemoSlots; ++id) {
            const auto& m = memo[i][id];
            if (m.attempts) fprintf(stderr, "INV_MEMO property=%d slot=%d attempts=%llu localHits=%llu "
                    "sourceHits=%llu instructions=%llu elements=%llu constructors=%llu words=%llu\n",
                    i, id, m.attempts, m.localHits, m.sourceHits, m.instructions, m.elements,
                    m.constructors, m.words);
        }
    }
    InvariantMetric metrics[diagnosticOrdinals][diagnosticOpcodes];
    if (cudaMemcpyFromSymbol(metrics, invariantMetrics, sizeof(metrics)) == cudaSuccess) {
        for (int i = 0; i < diagnosticOrdinals; ++i) for (int op = 0; op < diagnosticOpcodes; ++op) {
            const auto& m = metrics[i][op];
            if (m.calls) fprintf(stderr, "INV_IR property=%d op=%d calls=%llu words=%llu high=%llu\n",
                    i, op, m.calls, m.words, m.high);
        }
    }
#endif
#ifdef TLC_VISITED_DIAGNOSTICS
    VisitedProbeCounters visitedCounters;
    if (cudaMemcpyFromSymbol(&visitedCounters, dVisitedProbeCounters, sizeof(visitedCounters)) == cudaSuccess) {
        fprintf(stderr, "VISITED_PROBE earlyHits=%llu probes=%llu cas=%llu resumed=%llu resumedPastSlot=%llu"
                " stagedEdges=%llu targetFingerprints=%llu uncachedSourceFingerprints=%llu searches=%llu maxProbe=%llu\n",
                visitedCounters.earlyHits, visitedCounters.probes, visitedCounters.cas,
                visitedCounters.resumed, visitedCounters.resumedPastSlot, visitedCounters.stagedEdges,
                visitedCounters.targetFingerprints, visitedCounters.sourceFingerprints,
                visitedCounters.searches, visitedCounters.maxProbe);
    }
#endif
    gGpuSegmentedDistinctCount += (unsigned long long) acceptedCount;

    if (gGpuCompactEdges && edgeCount > 0 && !gSemanticPendingEnabled) {
        const int selfThreads = 128;
        gpuCsrCollectSelfLoopsKernel<<<
                (edgeCount + selfThreads - 1) / selfThreads, selfThreads, 0,
                gGpuComputeStream>>>(
                reinterpret_cast<GpuCheckedEdgeRecord*>(activeEdgeRecords),
                edgeCount, stateCount, sourceSelfActionMask,
                sourceSelfLoopPresence);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            char message[256];
            snprintf(message, sizeof(message),
                    "checked GPU self-loop collection failed: %s",
                    cudaGetErrorString(err));
            jclass errorClass = env->FindClass("java/lang/RuntimeException");
            if (errorClass != NULL) env->ThrowNew(errorClass, message);
            return false;
        }
    }

    if (gGpuCaptureEdges) {
        if (gGpuCompactEdges) {
            gTransferRawEdges += (unsigned long long) edgeCount;
            try {
                if (edgeCount > 0) {
                    edgeCount = gpuSegmentDeduplicateEdges(activeEdgeRecords,
                            edgeCount);
                }
            } catch (...) {
                jclass errorClass = env->FindClass("java/lang/RuntimeException");
                if (errorClass != NULL) env->ThrowNew(errorClass,
                        "checked GPU edge deduplication failed");
                return false;
            }
            gTransferCsrEdges += (unsigned long long) edgeCount;
            if (!gpuSegmentBuildCsr(env, edgeSlot, activeEdgeRecords,
                    edgeCount, stateCount)) return false;
            if (!gpuSegmentPublishCsr(env, csrConsumer, csrAcceptMethod,
                    edgeSlot, sourceBase, stateCount, edgeCount)) return false;
        } else {
            // Full-state edge compaction shares accepted-output buffers.
            if (!gpuSegmentFlushPending(env, 0, pending, batches, currentBatch)
                    || !gpuSegmentFlushPending(env, 1, pending, batches,
                            currentBatch)) return false;
            if (!gpuSegmentAppendEdges(env, edgeCount, generatedTop,
                    fixedPrefixWords, sourceBase, stateCount, edgeBatches,
                    currentEdgeBatch)) return false;
        }
    }

    int compactionRetries = 0;
    int acceptedFirst = 0;
    while (acceptedFirst < acceptedCount) {
        const int slot = *sequence & 1;
        if (!gpuSegmentFlushPending(env, slot, pending, batches, currentBatch)) return false;
        int candidate = acceptedCount - acceptedFirst;
        if (candidate > gGpuOutputMaxStates) candidate = gGpuOutputMaxStates;
        int control[4] = { GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW, 0, 0, fixedPrefixWords };
        while (true) {
            cudaMemsetAsync(gGpuShareKeys, 0xff,
                    (size_t) gGpuShareCapacity * sizeof(int), gGpuComputeStream);
            gpuSegmentInitOutputKernel<<<1, 1, 0, gGpuComputeStream>>>(
                    gGpuOutputControl[slot], candidate, fixedPrefixWords,
                    gGpuOutputShareHits[slot], gGpuOutputShareMisses[slot]);
            const int rootCount = candidate * gGenericVarCount;
            gpuSegmentMarkAcceptedKernel<<<(rootCount + threads - 1) / threads,
                    threads, 0, gGpuComputeStream>>>(
                    gGenericHeap, generatedTop, fixedPrefixWords, gGpuAcceptedRoots,
                    acceptedFirst, candidate, gGenericVarCount, gGpuShareKeys,
                    gGpuShareCapacity, gGpuOutputControl[slot],
                    gGpuOutputShareHits[slot], gGpuOutputShareMisses[slot]);
            const int shareBlocks = (gGpuShareCapacity + threads - 1) / threads;
            gpuSegmentMeasureMarkedKernel<<<shareBlocks, threads, 0, gGpuComputeStream>>>(
                    gGenericHeap, generatedTop, gGpuShareKeys, gGpuShareCapacity,
                    gGpuShareSizes, gGpuOutputControl[slot]);
            try {
                thrust::exclusive_scan(thrust::cuda::par.on(gGpuComputeStream),
                        thrust::device_pointer_cast(gGpuShareSizes),
                        thrust::device_pointer_cast(gGpuShareSizes + gGpuShareCapacity),
                        thrust::device_pointer_cast(gGpuShareOffsets));
            } catch (...) {
                const int scanStatus = GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW;
                cudaMemcpyAsync(gGpuOutputControl[slot], &scanStatus, sizeof(int),
                        cudaMemcpyHostToDevice, gGpuComputeStream);
            }
            gpuSegmentAssignOffsetsKernel<<<shareBlocks, threads, 0, gGpuComputeStream>>>(
                    gGpuShareKeys, gGpuShareCapacity, gGpuShareSizes, gGpuShareOffsets,
                    fixedPrefixWords, gGpuOutputHeapWords, gGpuShareValues,
                    gGpuOutputControl[slot] + 2, gGpuOutputControl[slot]);
            gpuSegmentCopyMarkedKernel<<<shareBlocks, threads, 0, gGpuComputeStream>>>(
                    gGenericHeap, generatedTop, fixedPrefixWords, gGpuShareKeys,
                    gGpuShareValues, gGpuShareCapacity, gGpuOutputHeap[slot],
                    gGpuOutputHeapWords, gGpuOutputControl[slot]);
            gpuSegmentMapAcceptedRootsKernel<<<(rootCount + threads - 1) / threads,
                    threads, 0, gGpuComputeStream>>>(gGpuAcceptedRoots, acceptedFirst,
                    candidate, gGenericVarCount, gGpuShareKeys, gGpuShareValues,
                    gGpuShareCapacity, fixedPrefixWords, gGpuOutputRoots[slot],
                    gGpuOutputControl[slot]);
            err = cudaMemcpyAsync(gGpuPinnedControl[slot], gGpuOutputControl[slot],
                    4U * sizeof(int), cudaMemcpyDeviceToHost, gGpuComputeStream);
            const std::chrono::steady_clock::time_point controlWaitBegin =
                    std::chrono::steady_clock::now();
            if (err == cudaSuccess) err = cudaStreamSynchronize(gGpuComputeStream);
            gTransferD2HControlBytes += 4U * sizeof(int);
            gTransferD2HCalls++;
            gTransferD2HWaitNanos += genericElapsedNanos(controlWaitBegin);
            if (err != cudaSuccess) {
                jclass errorClass = env->FindClass("java/lang/RuntimeException");
                if (errorClass != NULL) env->ThrowNew(errorClass,
                        "generic GPU segmented parallel compaction failed");
                return false;
            }
            for (int i = 0; i < 4; i++) control[i] = gGpuPinnedControl[slot][i];
            if (control[0] == GPU_TLA_SUCC_STATUS_OK) break;
            if ((control[0] != GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW
                    && control[0] != GPU_TLA_SUCC_STATUS_SHARE_OVERFLOW) || candidate <= 1) {
                cudaMemcpy(gGenericStatus, &control[0], sizeof(int), cudaMemcpyHostToDevice);
                jclass errorClass = env->FindClass("java/lang/IllegalStateException");
                if (errorClass != NULL) env->ThrowNew(errorClass,
                        "one accepted state exceeds GPU-segmented output heap or sharing capacity");
                return false;
            }
            ++compactionRetries;
            candidate = (candidate + 1) / 2;
        }

        const int outputWords = control[2];
        const int rootCount = candidate * gGenericVarCount;
        gpuSegmentCommitShareStatsKernel<<<1, 1, 0, gGpuComputeStream>>>(
                gGpuOutputShareHits[slot], gGpuOutputShareMisses[slot],
                gGpuShareHits, gGpuShareMisses);
        gpuSegmentPackRootsKernel<<<(rootCount + threads - 1) / threads,
                threads, 0, gGpuComputeStream>>>(gGpuOutputHeap[slot], outputWords,
                gGpuOutputRoots[slot], rootCount);
        cudaEventRecord(gGpuComputeDone[slot], gGpuComputeStream);
        cudaStreamWaitEvent(gGpuCopyStream, gGpuComputeDone[slot], 0);
        const size_t payloadBytes = (size_t) outputWords * sizeof(long long)
                + (size_t) rootCount * sizeof(int);
        err = cudaMemcpyAsync(gGpuPinnedHeap[slot], gGpuOutputHeap[slot], payloadBytes,
                cudaMemcpyDeviceToHost, gGpuCopyStream);
        if (err != cudaSuccess) {
            jclass errorClass = env->FindClass("java/lang/RuntimeException");
            if (errorClass != NULL) env->ThrowNew(errorClass,
                    "generic GPU segmented combined D2H launch failed");
            return false;
        }
        gTransferD2HCalls++;
        cudaEventRecord(gGpuCopyDone[slot], gGpuCopyStream);
        gTransferD2HPayloadBytes += payloadBytes;
        gTransferSegmentHeaders++;
        gTransferAcceptedStates += candidate;
        gTransferDynamicHeapWords += outputWords;
        pending[slot].active = true;
        pending[slot].sequence = *sequence;
        pending[slot].states = candidate;
        pending[slot].heapWords = outputWords;
        acceptedFirst += candidate;
        (*sequence)++;
    }
    if (gSizeGenerationByCapacity && stateCount >= 128) {
        // Successful descriptors supply historical rates. Actual limits still fail-stop.
        const long long used = std::max(0, generatedTop - sourceTop);
        const int words = (int)((used + stateCount - 1) / stateCount);
        const int accepts = (int)(((long long)acceptedCount + stateCount - 1) / stateCount);
        gPeakWordsPerSource = std::max(gPeakWordsPerSource, std::max(1, words));
        gPeakAcceptedPerSource = std::max(gPeakAcceptedPerSource, accepts);
    }
    if (fusedTimer.enabled) fprintf(stderr, "CHECKED_COMPACTION retries=%d peakWords=%d\n",
            compactionRetries, generatedTop);
    return true;
}

extern "C"
JNIEXPORT jobjectArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_genericFrontierRunGpuSegment(JNIEnv* env, jclass,
        jlongArray dynamicHeapArray, jintArray absoluteRootsArray, jintArray segmentDescriptorsArray,
        jint fixedPrefixWordsArg, jlongArray branchArray, jlongArray opArray,
        jlongArray exprProgramArray, jlongArray exprStartsArray, jlongArray exprLensArray,
        jlongArray constantHeapArray, jobject csrConsumer) {
    if (!gGenericGpuSegmented || gGenericHeap == NULL || gGpuAcceptedRoots == NULL) {
        jclass errorClass = env->FindClass("java/lang/IllegalStateException");
        if (errorClass != NULL) env->ThrowNew(errorClass,
                "generic GPU segmented frontier is not initialized");
        return NULL;
    }
    const int dynamicWords = env->GetArrayLength(dynamicHeapArray);
    const int rootsLen = env->GetArrayLength(absoluteRootsArray);
    const int descriptorsLen = env->GetArrayLength(segmentDescriptorsArray);
    const int fixedPrefixWords = (int) fixedPrefixWordsArg;
    const int branchLen = env->GetArrayLength(branchArray);
    const int opLen = env->GetArrayLength(opArray);
    const int exprProgramLen = env->GetArrayLength(exprProgramArray);
    const int exprCount = env->GetArrayLength(exprStartsArray);
    const int constantLen = env->GetArrayLength(constantHeapArray);
    if (fixedPrefixWords != gGenericBaseHeapWords + constantLen || fixedPrefixWords < 0
            || dynamicWords < 0 || rootsLen <= 0 || descriptorsLen <= 0
            || descriptorsLen % 4 != 0 || branchLen <= 0 || exprProgramLen <= 0
            || exprCount != env->GetArrayLength(exprLensArray)) {
        jclass errorClass = env->FindClass("java/lang/IllegalArgumentException");
        if (errorClass != NULL) env->ThrowNew(errorClass,
                "invalid generic GPU segmented input batch shape");
        return NULL;
    }
    if (!genericResidentEnsureProgram(env, branchArray, opArray, exprProgramArray,
            exprStartsArray, exprLensArray, constantHeapArray, branchLen, opLen,
            exprProgramLen, exprCount, constantLen)) return NULL;

    jmethodID csrAcceptMethod = NULL;
    if (gGpuCompactEdges) {
        if (csrConsumer == NULL) {
            jclass errorClass = env->FindClass("java/lang/IllegalArgumentException");
            if (errorClass != NULL) env->ThrowNew(errorClass,
                    "checked GPU compact mode requires a CSR consumer");
            return NULL;
        }
        jclass consumerClass = env->GetObjectClass(csrConsumer);
        if (consumerClass == NULL) return NULL;
        csrAcceptMethod = env->GetMethodID(consumerClass, "acceptNativeCsr",
                "(Ljava/nio/ByteBuffer;)V");
        env->DeleteLocalRef(consumerClass);
        if (csrAcceptMethod == NULL) return NULL;
    }

    jlong* hostDynamic = dynamicWords > 0
            ? env->GetLongArrayElements(dynamicHeapArray, NULL) : NULL;
    jint* hostRoots = env->GetIntArrayElements(absoluteRootsArray, NULL);
    jint* hostDescriptors = env->GetIntArrayElements(segmentDescriptorsArray, NULL);
    if ((dynamicWords > 0 && hostDynamic == NULL) || hostRoots == NULL
            || hostDescriptors == NULL) {
        if (hostDynamic != NULL) env->ReleaseLongArrayElements(dynamicHeapArray, hostDynamic, JNI_ABORT);
        if (hostRoots != NULL) env->ReleaseIntArrayElements(absoluteRootsArray, hostRoots, JNI_ABORT);
        if (hostDescriptors != NULL) env->ReleaseIntArrayElements(
                segmentDescriptorsArray, hostDescriptors, JNI_ABORT);
        return NULL;
    }

    std::vector<GpuSegmentHostBatch> batches;
    GpuSegmentHostBatch currentBatch;
    std::vector<GpuSegmentEdgeBatch> edgeBatches;
    GpuSegmentEdgeBatch currentEdgeBatch;
    GpuSegmentPendingCopy pending[2] = { { false, -1, 0, 0 }, { false, -1, 0, 0 } };
    GpuSegmentPendingEdgeCopy pendingEdges[2] = {
            { false, 0, 0, 0 }, { false, 0, 0, 0 } };
    int sequence = 0;
    int sourceBase = 0;
    bool ok = true;
    const bool directInput = gSemanticPendingEnabled && !gGpuCaptureEdges
            && gSemanticViewMode == 0 && gSemanticPendingPermutationCount == 1
            && checkedOptionEnabled("TLC_GPU_CHECKED_DIRECT_INPUT");
    int maxInputHeapWords = 0;
    int maxInputRootWords = 0;
    for (int descriptor = 0; descriptor < descriptorsLen; descriptor += 4) {
        const int heapOffset = hostDescriptors[descriptor];
        const int heapLength = hostDescriptors[descriptor + 1];
        const int rootsOffset = hostDescriptors[descriptor + 2];
        const int rootsLength = hostDescriptors[descriptor + 3];
        const int stateCount = rootsLength > 0 ? rootsLength / gGenericVarCount : 0;
        if (heapOffset < 0 || heapLength < 0 || heapOffset > dynamicWords - heapLength
                || rootsOffset < 0 || rootsLength <= 0 || rootsOffset > rootsLen - rootsLength
                || rootsLength % gGenericVarCount != 0
                || stateCount > gGpuSourceCapacity
                || fixedPrefixWords > gGenericHeapWords - heapLength) {
            jclass errorClass = env->FindClass("java/lang/IllegalArgumentException");
            if (errorClass != NULL) env->ThrowNew(errorClass,
                    "invalid segment in generic GPU segmented input batch");
            ok = false;
            break;
        }
        if (heapLength > maxInputHeapWords) maxInputHeapWords = heapLength;
        if (rootsLength > maxInputRootWords) maxInputRootWords = rootsLength;
    }
    if (ok && !directInput) {
        ok = gpuSegmentEnsureInputBuffers(env, maxInputHeapWords,
                maxInputRootWords);
    }
    if (ok && !directInput) {
        const int heapOffset = hostDescriptors[0];
        const int heapLength = hostDescriptors[1];
        const int rootsOffset = hostDescriptors[2];
        const int rootsLength = hostDescriptors[3];
        ok = gpuSegmentScheduleInput(env, 0,
                hostDynamic == NULL ? NULL : hostDynamic + heapOffset,
                heapLength, hostRoots + rootsOffset, rootsLength);
    }
    for (int descriptor = 0; descriptor < descriptorsLen && ok;
            descriptor += 4) {
        const int heapLength = hostDescriptors[descriptor + 1];
        const int rootsLength = hostDescriptors[descriptor + 3];
        const int stateCount = rootsLength / gGenericVarCount;
        const int descriptorIndex = descriptor / 4;
        const int inputSlot = descriptorIndex & 1;
        const int nextDescriptor = descriptor + 4;
        if (directInput) {
            const auto started = std::chrono::steady_clock::now();
            cudaError_t upload = cudaSuccess;
            if (heapLength > 0) {
                upload = cudaMemcpyAsync(gGenericHeap + fixedPrefixWords,
                        hostDynamic + hostDescriptors[descriptor],
                        (size_t) heapLength * sizeof(long long), cudaMemcpyHostToDevice,
                        gGpuComputeStream);
                gTransferH2DBytes += (size_t) heapLength * sizeof(long long);
                gTransferH2DCalls++;
            }
            if (upload == cudaSuccess) {
                upload = cudaMemcpyAsync(gGenericStateRoots,
                        hostRoots + hostDescriptors[descriptor + 2],
                        (size_t) rootsLength * sizeof(int), cudaMemcpyHostToDevice,
                        gGpuComputeStream);
                gTransferH2DBytes += (size_t) rootsLength * sizeof(int);
                gTransferH2DCalls++;
            }
            // Keep JNI input alive until even a partially submitted upload has completed.
            const cudaError_t waited = cudaStreamSynchronize(gGpuComputeStream);
            const auto elapsed = genericElapsedNanos(started);
            gTransferH2DWaitNanos += elapsed;
            if (checkedOptionEnabled("TLC_GPU_NORMALIZED64_EVENTS"))
                fprintf(stderr, "CHECKED_DIRECT_INPUT wallNanos=%llu\n", (unsigned long long) elapsed);
            if (gpuCsrCycleError(env, upload == cudaSuccess ? waited : upload,
                    "checked GPU direct input upload")) {
                ok = false;
                break;
            }
        } else if (nextDescriptor < descriptorsLen) {
            const int nextHeapOffset = hostDescriptors[nextDescriptor];
            const int nextHeapLength = hostDescriptors[nextDescriptor + 1];
            const int nextRootsOffset = hostDescriptors[nextDescriptor + 2];
            const int nextRootsLength = hostDescriptors[nextDescriptor + 3];
            ok = gpuSegmentScheduleInput(env, inputSlot ^ 1,
                    hostDynamic == NULL ? NULL
                            : hostDynamic + nextHeapOffset,
                    nextHeapLength, hostRoots + nextRootsOffset,
                    nextRootsLength);
            if (!ok) break;
        }
        ok = gpuSegmentProcessInput(env, inputSlot, heapLength, rootsLength,
                fixedPrefixWords,
                branchLen, opLen, exprProgramLen, pending, batches, currentBatch,
                edgeBatches, currentEdgeBatch, pendingEdges, sourceBase,
                &sequence, csrConsumer, csrAcceptMethod, directInput);
        sourceBase += stateCount;
    }
    while (ok && (pending[0].active || pending[1].active)) {
        const int slot = !pending[0].active ? 1 : (!pending[1].active ? 0
                : (pending[0].sequence < pending[1].sequence ? 0 : 1));
        ok = gpuSegmentFlushPending(env, slot, pending, batches, currentBatch);
    }
    while (ok && (pendingEdges[0].active || pendingEdges[1].active)) {
        const int slot = pendingEdges[0].active ? 0 : 1;
        ok = gpuSegmentFlushPendingEdges(env, slot, pendingEdges,
                edgeBatches, currentEdgeBatch);
    }
    if (ok && !currentBatch.descriptors.empty()) {
        batches.push_back(GpuSegmentHostBatch());
        batches.back().heap.swap(currentBatch.heap);
        batches.back().roots.swap(currentBatch.roots);
        batches.back().descriptors.swap(currentBatch.descriptors);
    }
    if (ok && !currentEdgeBatch.descriptors.empty()) {
        edgeBatches.push_back(GpuSegmentEdgeBatch());
        edgeBatches.back().heap.swap(currentEdgeBatch.heap);
        edgeBatches.back().roots.swap(currentEdgeBatch.roots);
        edgeBatches.back().records.swap(currentEdgeBatch.records);
        edgeBatches.back().descriptors.swap(currentEdgeBatch.descriptors);
    }
    if (hostDynamic != NULL) env->ReleaseLongArrayElements(dynamicHeapArray, hostDynamic, JNI_ABORT);
    env->ReleaseIntArrayElements(absoluteRootsArray, hostRoots, JNI_ABORT);
    env->ReleaseIntArrayElements(segmentDescriptorsArray, hostDescriptors, JNI_ABORT);
    if (!ok) return NULL;
    gGenericHostCurrentSize = 0;
    return gpuSegmentBuildJavaResult(env, edgeBatches, batches);
}

extern "C"
JNIEXPORT void JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_genericFrontierReleaseCsrBuffer(
        JNIEnv* env, jclass, jint slotArg) {
    const int slot = (int) slotArg;
    if (slot < 0 || slot >= 2) {
        jclass errorClass = env->FindClass("java/lang/IllegalArgumentException");
        if (errorClass != NULL) env->ThrowNew(errorClass,
                "invalid checked GPU CSR ring slot");
        return;
    }
    {
        std::lock_guard<std::mutex> lock(gGpuCsrMutex);
        if (!gGpuCsrInUse[slot]) {
            jclass errorClass = env->FindClass("java/lang/IllegalStateException");
            if (errorClass != NULL) env->ThrowNew(errorClass,
                    "checked GPU CSR ring slot was already released");
            return;
        }
        gGpuCsrInUse[slot] = false;
    }
    gGpuCsrAvailable.notify_all();
}

static int genericHostObjectWords(long long header) {
    const int tag = gpuTlaTag(header);
    const int arity = gpuTlaArity(header);
    if (arity < 0) return -1;
    switch (tag) {
    case GPU_TLA_TAG_NULL:
    case GPU_TLA_TAG_BOOL:
    case GPU_TLA_TAG_INT: return 1;
    case GPU_TLA_TAG_STRING:
    case GPU_TLA_TAG_OPAQUE: return 2;
    case GPU_TLA_TAG_MODEL:
    case GPU_TLA_TAG_INTERVAL: return 3;
    case GPU_TLA_TAG_TUPLE:
    case GPU_TLA_TAG_SET_ENUM: return 1 + arity;
    case GPU_TLA_TAG_FCN_RCD:
        return gpuTlaAux(header) == GPU_TLA_FCN_DOMAIN_INTERVAL ? 3 + arity : 1 + 2 * arity;
    case GPU_TLA_TAG_RECORD: return 1 + 2 * arity;
    default: return -1;
    }
}

static bool genericHostRebaseHeap(std::vector<long long>& heap, int base) {
    size_t offset = 0;
    while (offset < heap.size()) {
        const long long header = heap[offset];
        const int tag = gpuTlaTag(header);
        const int arity = gpuTlaArity(header);
        const int words = genericHostObjectWords(header);
        if (words <= 0 || offset + (size_t) words > heap.size()) return false;
        if (tag == GPU_TLA_TAG_TUPLE || tag == GPU_TLA_TAG_SET_ENUM) {
            for (int i = 0; i < arity; i++) heap[offset + 1 + i] += base;
        } else if (tag == GPU_TLA_TAG_FCN_RCD) {
            const int first = gpuTlaAux(header) == GPU_TLA_FCN_DOMAIN_INTERVAL ? 3 : 1;
            const int count = gpuTlaAux(header) == GPU_TLA_FCN_DOMAIN_INTERVAL ? arity : 2 * arity;
            for (int i = 0; i < count; i++) heap[offset + first + i] += base;
        } else if (tag == GPU_TLA_TAG_RECORD) {
            for (int i = 0; i < arity; i++) heap[offset + 1 + arity + i] += base;
        }
        offset += (size_t) words;
    }
    return true;
}

static jlongArray genericSegmentPacket(JNIEnv* env, int status, int count, int heapWords, int varCount,
        const std::vector<long long>& heap, const std::vector<long long>& roots) {
    const size_t total = 5 + heap.size() + roots.size();
    if (total > 2147483647U) {
        jclass errorClass = env->FindClass("java/lang/OutOfMemoryError");
        if (errorClass != NULL) env->ThrowNew(errorClass, "generic GPU frontier segment packet exceeds Java array capacity");
        return NULL;
    }
    jlongArray result = env->NewLongArray((jsize) total);
    if (result == NULL) return NULL;
    std::vector<jlong> packet(total, 0);
    packet[0] = status;
    packet[1] = count;
    packet[2] = heapWords;
    packet[3] = varCount;
    packet[4] = count;
    for (size_t i = 0; i < heap.size(); i++) packet[5 + i] = (jlong) heap[i];
    for (size_t i = 0; i < roots.size(); i++) packet[5 + heap.size() + i] = (jlong) roots[i];
    env->SetLongArrayRegion(result, 0, (jsize) total, packet.data());
    return result;
}

extern "C"
JNIEXPORT jlongArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_genericFrontierRunSegment(JNIEnv* env, jclass,
        jlongArray branchArray, jlongArray opArray, jlongArray exprProgramArray,
        jlongArray exprStartsArray, jlongArray exprLensArray, jlongArray constantHeapArray) {
    std::vector<long long> emptyHeap;
    std::vector<long long> emptyRoots;
    if (!gGenericSegmented || gGenericHeap == NULL || gGenericHostCurrentSize <= 0) {
        return genericSegmentPacket(env, GPU_TLA_SUCC_STATUS_OK, 0, 0, gGenericVarCount, emptyHeap, emptyRoots);
    }
    const int branchLen = env->GetArrayLength(branchArray);
    const int opLen = env->GetArrayLength(opArray);
    const int exprProgramLen = env->GetArrayLength(exprProgramArray);
    const int exprStartsLen = env->GetArrayLength(exprStartsArray);
    const int constantLen = env->GetArrayLength(constantHeapArray);
    if (branchLen <= 0 || exprProgramLen <= 0 || exprStartsLen != env->GetArrayLength(exprLensArray)) {
        return genericSegmentPacket(env, GPU_TLA_SUCC_STATUS_BAD_PROGRAM, 0, 0, gGenericVarCount, emptyHeap, emptyRoots);
    }
    if (!genericResidentEnsureProgram(env, branchArray, opArray, exprProgramArray,
            exprStartsArray, exprLensArray, constantHeapArray, branchLen, opLen,
            exprProgramLen, exprStartsLen, constantLen)) {
        return genericSegmentPacket(env, GPU_TLA_SUCC_STATUS_BAD_PROGRAM, 0, 0, gGenericVarCount, emptyHeap, emptyRoots);
    }
    const int sourceTop = gGenericSegmentSourceTop;
    const int fixedPrefixWords = gGenericBaseHeapWords + constantLen;
    if (sourceTop <= fixedPrefixWords || sourceTop > gGenericHeapWords) {
        return genericSegmentPacket(env, GPU_TLA_SUCC_STATUS_BAD_PROGRAM, 0, 0, gGenericVarCount, emptyHeap, emptyRoots);
    }
    cudaMemcpy(gGenericHeapTop, &sourceTop, sizeof(int), cudaMemcpyHostToDevice);
    const int threads = 128;
    for (int begin = 0; begin < gGenericHostCurrentSize; begin += gGenericBatchStates) {
        const int count = (gGenericHostCurrentSize - begin) < gGenericBatchStates
                ? (gGenericHostCurrentSize - begin) : gGenericBatchStates;
        cudaMemset(gGenericNextSize, 0, sizeof(int));
        cudaMemset(gGenericOverflow, 0, sizeof(int));
        cudaMemset(gGenericStatus, 0, sizeof(int));
        cudaMemcpy(gGenericHeapTop, &sourceTop, sizeof(int), cudaMemcpyHostToDevice);
        const int blocks = (count + threads - 1) / threads;
        if (gGenericHasCalls) {
genericResidentStepKernel<false, true><<<blocks, threads>>>(gGenericResidentBranch, branchLen, gGenericResidentOp, opLen,
                gGenericResidentExprProgram, gGenericResidentExprStarts, gGenericResidentExprLens,
                gGenericHeap, gGenericStateRoots, gGenericNextStateRoots, gGenericCurrent + begin, count,
                gGenericNext, gGenericNextSize, gGenericStateCount, gGenericVisited, gGenericOverflow,
                gGenericStatus, gGenericHeapTop, gGenericHeapWords, gGenericGenerated,
                gGenericHashCapacity, gGenericMaxStates, gGenericVarCount, begin, NULL);
} else {
genericResidentStepKernel<false><<<blocks, threads>>>(gGenericResidentBranch, branchLen, gGenericResidentOp, opLen,
                gGenericResidentExprProgram, gGenericResidentExprStarts, gGenericResidentExprLens,
                gGenericHeap, gGenericStateRoots, gGenericNextStateRoots, gGenericCurrent + begin, count,
                gGenericNext, gGenericNextSize, gGenericStateCount, gGenericVisited, gGenericOverflow,
                gGenericStatus, gGenericHeapTop, gGenericHeapWords, gGenericGenerated,
                gGenericHashCapacity, gGenericMaxStates, gGenericVarCount, begin, NULL);
}
        cudaError_t launchErr = cudaGetLastError();
        cudaError_t syncErr = launchErr == cudaSuccess ? cudaDeviceSynchronize() : launchErr;
        int status = GPU_TLA_SUCC_STATUS_OK;
        int overflow = 0;
        int batchCount = 0;
        int batchHeapTop = sourceTop;
        if (launchErr != cudaSuccess || syncErr != cudaSuccess) {
            status = 1000 + (launchErr != cudaSuccess ? (int) launchErr : (int) syncErr);
        } else {
            cudaMemcpy(&status, gGenericStatus, sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(&overflow, gGenericOverflow, sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(&batchCount, gGenericNextSize, sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(&batchHeapTop, gGenericHeapTop, sizeof(int), cudaMemcpyDeviceToHost);
        }
        if (status != GPU_TLA_SUCC_STATUS_OK || overflow != 0) {
            if (status == GPU_TLA_SUCC_STATUS_OK) status = GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED;
            return genericSegmentPacket(env, status, 0, 0, gGenericVarCount, emptyHeap, emptyRoots);
        }
        if (batchCount <= 0) continue;

        cudaMemset(gGenericCompactHeapTop, 0, sizeof(int));
        cudaMemset(gGenericStatus, 0, sizeof(int));
        const int compactBlocks = (batchCount + threads - 1) / threads;
        genericResidentCompactBatchKernel<<<compactBlocks, threads>>>(gGenericHeap, batchHeapTop,
                gGenericCompactHeap, gGenericHeapWords, 0, gGenericNextStateRoots, 0, batchCount,
                gGenericVarCount, gGenericCompactHeapTop, gGenericStatus);
        launchErr = cudaGetLastError();
        syncErr = launchErr == cudaSuccess ? cudaDeviceSynchronize() : launchErr;
        cudaMemcpy(&status, gGenericStatus, sizeof(int), cudaMemcpyDeviceToHost);
        int compactTop = 0;
        cudaMemcpy(&compactTop, gGenericCompactHeapTop, sizeof(int), cudaMemcpyDeviceToHost);
        if (launchErr != cudaSuccess || syncErr != cudaSuccess) {
            status = 1000 + (launchErr != cudaSuccess ? (int) launchErr : (int) syncErr);
        }
        if (status != GPU_TLA_SUCC_STATUS_OK || compactTop < 0 || compactTop > gGenericHeapWords) {
            if (status == GPU_TLA_SUCC_STATUS_OK) status = GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW;
            return genericSegmentPacket(env, status, 0, 0, gGenericVarCount, emptyHeap, emptyRoots);
        }

        std::vector<long long> batchHeap((size_t) compactTop);
        std::vector<int> batchRoots((size_t) batchCount * gGenericVarCount);
        if (compactTop > 0) cudaMemcpy(batchHeap.data(), gGenericCompactHeap,
                (size_t) compactTop * sizeof(long long), cudaMemcpyDeviceToHost);
        cudaMemcpy(batchRoots.data(), gGenericNextStateRoots,
                batchRoots.size() * sizeof(int), cudaMemcpyDeviceToHost);
        const int heapBase = (int) emptyHeap.size();
        if (!genericHostRebaseHeap(batchHeap, heapBase)) {
            return genericSegmentPacket(env, GPU_TLA_SUCC_STATUS_HEAP_OVERFLOW, 0, 0,
                    gGenericVarCount, emptyHeap, emptyRoots);
        }
        emptyHeap.insert(emptyHeap.end(), batchHeap.begin(), batchHeap.end());
        for (size_t i = 0; i < batchRoots.size(); i++) emptyRoots.push_back(batchRoots[i] + heapBase);
    }
    gGenericHostCurrentSize = 0;
    return genericSegmentPacket(env, GPU_TLA_SUCC_STATUS_OK,
            (int) (emptyRoots.size() / gGenericVarCount), (int) emptyHeap.size(), gGenericVarCount,
            emptyHeap, emptyRoots);
}

extern "C"
JNIEXPORT void JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_genericFrontierCommitLayer(JNIEnv* env, jclass,
        jint nextFrontierSize) {
    if (!gGenericSegmented) return;
    if (nextFrontierSize < 0) {
        jclass errorClass = env->FindClass("java/lang/IllegalArgumentException");
        if (errorClass != NULL) env->ThrowNew(errorClass, "negative generic GPU frontier size");
        return;
    }
    int status = 0, overflow = 0;
    cudaError_t error = cudaMemcpy(&status, gGenericStatus, sizeof(int), cudaMemcpyDeviceToHost);
    if (error == cudaSuccess) error = cudaMemcpy(&overflow, gGenericOverflow,
            sizeof(int), cudaMemcpyDeviceToHost);
    if (error != cudaSuccess || status != 0 || overflow != 0) {
        jclass errorClass = env->FindClass("java/lang/IllegalStateException");
        if (errorClass != NULL) env->ThrowNew(errorClass,
                "checked GPU cannot commit an incomplete or failed layer");
        return;
    }
    const char* hooks = getenv("TLC_GPU_CHECKED_TEST_HOOKS");
    const char* failure = hooks && strcmp(hooks, "1") == 0
            ? getenv("TLC_GPU_CHECKED_TEST_COMMIT") : NULL;
    if (failure && strcmp(failure, "before") == 0) {
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),
                "injected native commit failure before publication");
        return;
    }
    gGenericHostFrontierSize = (int) nextFrontierSize;
#ifdef TLC_NEW_LEGACY_DIAGNOSTICS
    reportNewLegacyTableCounters();
#endif
    gGenericHostCurrentSize = (int) nextFrontierSize;
    gGenericDepth++;
    if (failure && strcmp(failure, "after") == 0) {
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),
                "injected native commit failure after publication");
    }
}

extern "C"
JNIEXPORT jint JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_genericFrontierStep(JNIEnv* env, jclass,
        jlongArray branchArray, jlongArray opArray, jlongArray exprProgramArray,
        jlongArray exprStartsArray, jlongArray exprLensArray, jlongArray constantHeapArray) {
    if (gGenericHeap == NULL || gGenericHostCurrentSize <= 0) return 0;
    const int branchLen = env->GetArrayLength(branchArray);
    const int opLen = env->GetArrayLength(opArray);
    const int exprProgramLen = env->GetArrayLength(exprProgramArray);
    const int exprStartsLen = env->GetArrayLength(exprStartsArray);
    const int exprLensLen = env->GetArrayLength(exprLensArray);
    const int constantLen = env->GetArrayLength(constantHeapArray);
    if (branchLen <= 0 || exprProgramLen <= 0 || exprStartsLen != exprLensLen
            || gGenericBaseHeapWords + constantLen > gGenericHeapWords) {
        int one = 1;
        if (gGenericOverflow) cudaMemcpy(gGenericOverflow, &one, sizeof(int), cudaMemcpyHostToDevice);
        if (gGenericStatus) {
            int status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
            cudaMemcpy(gGenericStatus, &status, sizeof(int), cudaMemcpyHostToDevice);
        }
        return 0;
    }

    if (!genericResidentEnsureProgram(env, branchArray, opArray, exprProgramArray,
            exprStartsArray, exprLensArray, constantHeapArray, branchLen, opLen,
            exprProgramLen, exprStartsLen, constantLen)) {
        return 0;
    }
    if (gGenericGcEnabled) {
        const int fixedPrefixWords = gGenericBaseHeapWords + constantLen;
        if (!genericResidentRunBatchedLayer(gGenericResidentBranch, branchLen, gGenericResidentOp, opLen,
                gGenericResidentExprProgram, gGenericResidentExprStarts, gGenericResidentExprLens,
                fixedPrefixWords)) {
            return 0;
        }
        return (jint) gGenericHostCurrentSize;
    }
    long long* dBranch = gGenericResidentBranch;
    long long* dOp = gGenericResidentOp;
    long long* dExprProgram = gGenericResidentExprProgram;
    long long* dExprStarts = gGenericResidentExprStarts;
    long long* dExprLens = gGenericResidentExprLens;
    int heapTopBefore = genericResidentReadHeapTop();

    cudaMemset(gGenericNextSize, 0, sizeof(int));
    cudaMemset(gGenericStatus, 0, sizeof(int));
    int threads = 128;
    int blocks = (gGenericHostCurrentSize + threads - 1) / threads;
    if (gGenericHasCalls) {
genericResidentStepKernel<false, true><<<blocks, threads>>>(dBranch, branchLen, dOp, opLen, dExprProgram,
            dExprStarts, dExprLens, gGenericHeap, gGenericStateRoots, gGenericNextStateRoots,
            gGenericCurrent, gGenericHostCurrentSize, gGenericNext, gGenericNextSize,
            gGenericStateCount, gGenericVisited, gGenericOverflow, gGenericStatus, gGenericHeapTop, gGenericHeapWords,
            gGenericGenerated, gGenericHashCapacity, gGenericMaxStates, gGenericVarCount, 0, NULL);
} else {
genericResidentStepKernel<false><<<blocks, threads>>>(dBranch, branchLen, dOp, opLen, dExprProgram,
            dExprStarts, dExprLens, gGenericHeap, gGenericStateRoots, gGenericNextStateRoots,
            gGenericCurrent, gGenericHostCurrentSize, gGenericNext, gGenericNextSize,
            gGenericStateCount, gGenericVisited, gGenericOverflow, gGenericStatus, gGenericHeapTop, gGenericHeapWords,
            gGenericGenerated, gGenericHashCapacity, gGenericMaxStates, gGenericVarCount, 0, NULL);
}
    cudaError_t stepLaunchErr = cudaGetLastError();
    cudaError_t stepSyncErr = cudaDeviceSynchronize();
    if (stepLaunchErr != cudaSuccess || stepSyncErr != cudaSuccess) {
        fprintf(stderr, "genericFrontierStep CUDA failure: launch=%d/%s sync=%d/%s current=%d blocks=%d threads=%d branchLen=%d opLen=%d exprProgramLen=%d heapWords=%d\n",
                (int) stepLaunchErr, cudaGetErrorString(stepLaunchErr), (int) stepSyncErr, cudaGetErrorString(stepSyncErr),
                gGenericHostCurrentSize, blocks, threads, branchLen, opLen, exprProgramLen, gGenericHeapWords);
        char message[256];
        snprintf(message, sizeof(message), "generic GPU frontier kernel failed: launch=%s, sync=%s",
                cudaGetErrorString(stepLaunchErr), cudaGetErrorString(stepSyncErr));
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, message);
    }

    int nextSize = 0;
    int status = 0;
    int overflow = 0;
    cudaMemcpy(&nextSize, gGenericNextSize, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&status, gGenericStatus, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&overflow, gGenericOverflow, sizeof(int), cudaMemcpyDeviceToHost);
    if (status == 0 && overflow == 0) {
        const int fixedPrefixWords = gGenericBaseHeapWords + constantLen;
        if (!genericResidentFinishLayer(nextSize, fixedPrefixWords, heapTopBefore)) {
            cudaMemcpy(&status, gGenericStatus, sizeof(int), cudaMemcpyDeviceToHost);
        }
    }
    if (status == 0 && overflow == 0) {
        int* tmp = gGenericCurrent;
        gGenericCurrent = gGenericNext;
        gGenericNext = tmp;
        gGenericHostCurrentSize = nextSize;
    }
    gGenericDepth++;

    return (jint) nextSize;
}


extern "C"
JNIEXPORT jint JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_genericFrontierDrain(JNIEnv* env, jclass,
        jlongArray branchArray, jlongArray opArray, jlongArray exprProgramArray,
        jlongArray exprStartsArray, jlongArray exprLensArray, jlongArray constantHeapArray,
        jint maxDepth) {
    if (gGenericHeap == NULL || gGenericHostCurrentSize <= 0) return 0;
    const int branchLen = env->GetArrayLength(branchArray);
    const int opLen = env->GetArrayLength(opArray);
    const int exprProgramLen = env->GetArrayLength(exprProgramArray);
    const int exprStartsLen = env->GetArrayLength(exprStartsArray);
    const int exprLensLen = env->GetArrayLength(exprLensArray);
    const int constantLen = env->GetArrayLength(constantHeapArray);
    if (branchLen <= 0 || exprProgramLen <= 0 || exprStartsLen != exprLensLen
            || gGenericBaseHeapWords + constantLen > gGenericHeapWords) {
        int one = 1;
        if (gGenericOverflow) cudaMemcpy(gGenericOverflow, &one, sizeof(int), cudaMemcpyHostToDevice);
        if (gGenericStatus) {
            int status = GPU_TLA_SUCC_STATUS_BAD_PROGRAM;
            cudaMemcpy(gGenericStatus, &status, sizeof(int), cudaMemcpyHostToDevice);
        }
        return 0;
    }

    if (!genericResidentEnsureProgram(env, branchArray, opArray, exprProgramArray,
            exprStartsArray, exprLensArray, constantHeapArray, branchLen, opLen,
            exprProgramLen, exprStartsLen, constantLen)) {
        return 0;
    }
    if (gGenericGcEnabled) {
        int depthBudget = maxDepth > 0 ? (int) maxDepth : 0x7fffffff;
        const int fixedPrefixWords = gGenericBaseHeapWords + constantLen;
        while (gGenericHostCurrentSize > 0 && depthBudget > 0) {
            if (!genericResidentRunBatchedLayer(gGenericResidentBranch, branchLen, gGenericResidentOp, opLen,
                    gGenericResidentExprProgram, gGenericResidentExprStarts, gGenericResidentExprLens,
                    fixedPrefixWords)) {
                break;
            }
            int status = 0;
            int overflow = 0;
            if (gGenericStatus) cudaMemcpy(&status, gGenericStatus, sizeof(int), cudaMemcpyDeviceToHost);
            if (gGenericOverflow) cudaMemcpy(&overflow, gGenericOverflow, sizeof(int), cudaMemcpyDeviceToHost);
            if (gGenericHostCurrentSize <= 0 || status != 0 || overflow != 0) break;
            depthBudget--;
        }
        return (jint) gGenericHostCurrentSize;
    }
    long long* dBranch = gGenericResidentBranch;
    long long* dOp = gGenericResidentOp;
    long long* dExprProgram = gGenericResidentExprProgram;
    long long* dExprStarts = gGenericResidentExprStarts;
    long long* dExprLens = gGenericResidentExprLens;
    int heapTopBefore = genericResidentReadHeapTop();

    const bool disableGenericGraph = true;
    bool conditionalGraphFinished = false;
    GenericResidentGraphControl hCtl;
    memset(&hCtl, 0, sizeof(hCtl));
    hCtl.heap = gGenericHeap;
    hCtl.stateRoots = gGenericStateRoots;
    hCtl.current = gGenericCurrent;
    hCtl.next = gGenericNext;
    hCtl.nextSize = gGenericNextSize;
    hCtl.stateCount = gGenericStateCount;
    hCtl.visited = gGenericVisited;
    hCtl.overflow = gGenericOverflow;
    hCtl.status = gGenericStatus;
    hCtl.heapTop = gGenericHeapTop;
    hCtl.generated = gGenericGenerated;
    hCtl.heapWords = gGenericHeapWords;
    hCtl.currentSize = gGenericHostCurrentSize;
    hCtl.hashCapacity = gGenericHashCapacity;
    hCtl.maxStates = gGenericMaxStates;
    hCtl.varCount = gGenericVarCount;
    hCtl.depth = gGenericDepth;
    hCtl.maxDepth = maxDepth > 0 ? (int) maxDepth : 0x7fffffff;

    GenericResidentGraphControl* dCtl = NULL;
    cudaGraph_t condGraph = NULL;
    cudaGraphExec_t condExec = NULL;
    cudaGraphNode_t condNode = NULL;
    cudaGraph_t bodyGraph = NULL;
    cudaGraphConditionalHandle condHandle = 0;
    cudaStream_t condStream = NULL;
    cudaError_t condErr = disableGenericGraph ? cudaErrorInvalidValue : cudaMalloc(&dCtl, sizeof(GenericResidentGraphControl));
    if (condErr == cudaSuccess) condErr = cudaMemcpy(dCtl, &hCtl, sizeof(hCtl), cudaMemcpyHostToDevice);
    if (condErr == cudaSuccess) condErr = cudaStreamCreateWithFlags(&condStream, cudaStreamNonBlocking);
    if (condErr == cudaSuccess) condErr = cudaGraphCreate(&condGraph, 0);
    if (condErr == cudaSuccess) {
        condErr = cudaGraphConditionalHandleCreate(&condHandle, condGraph, 1, cudaGraphCondAssignDefault);
    }
    cudaConditionalNodeParams condParams;
    memset(&condParams, 0, sizeof(condParams));
    condParams.handle = condHandle;
    condParams.type = cudaGraphCondTypeWhile;
    condParams.size = 1;
    if (condErr == cudaSuccess) {
        cudaGraphNodeParams* nodeParams = (cudaGraphNodeParams*) malloc(sizeof(cudaGraphNodeParams));
        if (nodeParams == NULL) {
            condErr = cudaErrorMemoryAllocation;
        } else {
            memset(nodeParams, 0, sizeof(cudaGraphNodeParams));
            nodeParams->type = cudaGraphNodeTypeConditional;
            nodeParams->conditional = condParams;
            condErr = cudaGraphAddNode(&condNode, condGraph, NULL, 0, nodeParams);
            if (condErr == cudaSuccess && nodeParams->conditional.phGraph_out != NULL) {
                bodyGraph = nodeParams->conditional.phGraph_out[0];
            }
            free(nodeParams);
        }
        if (condErr == cudaSuccess && bodyGraph == NULL) {
            condErr = cudaErrorInvalidValue;
        }
    }
    if (condErr == cudaSuccess) {
        cudaGraphNode_t memsetNextNode = NULL;
        cudaGraphNode_t memsetStatusNode = NULL;
        cudaGraphNode_t stepNode = NULL;
        cudaGraphNode_t controlNode = NULL;

        cudaMemsetParams nextMemset;
        memset(&nextMemset, 0, sizeof(nextMemset));
        nextMemset.dst = gGenericNextSize;
        nextMemset.value = 0;
        nextMemset.elementSize = 1;
        nextMemset.width = sizeof(int);
        nextMemset.height = 1;
        condErr = cudaGraphAddMemsetNode(&memsetNextNode, bodyGraph, NULL, 0, &nextMemset);
        if (condErr == cudaSuccess) {
            cudaMemsetParams statusMemset;
            memset(&statusMemset, 0, sizeof(statusMemset));
            statusMemset.dst = gGenericStatus;
            statusMemset.value = 0;
            statusMemset.elementSize = 1;
            statusMemset.width = sizeof(int);
            statusMemset.height = 1;
            condErr = cudaGraphAddMemsetNode(&memsetStatusNode, bodyGraph, NULL, 0, &statusMemset);
        }
        if (condErr == cudaSuccess) {
            void* stepArgs[] = { &dBranch, (void*) &branchLen, &dOp, (void*) &opLen, &dExprProgram,
                    &dExprStarts, &dExprLens, &dCtl };
            cudaKernelNodeParams stepParams;
            memset(&stepParams, 0, sizeof(stepParams));
            stepParams.func = gGenericHasCalls ? (void*) genericResidentGraphStepKernel<true> : (void*) genericResidentGraphStepKernel<false>;
            stepParams.gridDim = dim3((gGenericMaxStates + 127) / 128, 1, 1);
            stepParams.blockDim = dim3(128, 1, 1);
            stepParams.sharedMemBytes = 0;
            stepParams.kernelParams = stepArgs;
            cudaGraphNode_t deps[2] = { memsetNextNode, memsetStatusNode };
            condErr = cudaGraphAddKernelNode(&stepNode, bodyGraph, deps, 2, &stepParams);
        }
        if (condErr == cudaSuccess) {
            void* controlArgs[] = { &dCtl, &condHandle };
            cudaKernelNodeParams controlParams;
            memset(&controlParams, 0, sizeof(controlParams));
            controlParams.func = (void*) genericResidentGraphControlKernel;
            controlParams.gridDim = dim3(1, 1, 1);
            controlParams.blockDim = dim3(1, 1, 1);
            controlParams.sharedMemBytes = 0;
            controlParams.kernelParams = controlArgs;
            condErr = cudaGraphAddKernelNode(&controlNode, bodyGraph, &stepNode, 1, &controlParams);
        }
    }
    if (condErr == cudaSuccess) condErr = cudaGraphInstantiate(&condExec, condGraph, 0);
    if (condErr == cudaSuccess) condErr = cudaGraphLaunch(condExec, condStream);
    if (condErr == cudaSuccess) condErr = cudaStreamSynchronize(condStream);
    if (condErr == cudaSuccess) {
        cudaMemcpy(&hCtl, dCtl, sizeof(hCtl), cudaMemcpyDeviceToHost);
        gGenericCurrent = hCtl.current;
        gGenericNext = hCtl.next;
        gGenericHostCurrentSize = hCtl.currentSize;
        gGenericDepth = hCtl.depth;
        conditionalGraphFinished = true;
    }
    if (condExec) cudaGraphExecDestroy(condExec);
    if (condGraph) cudaGraphDestroy(condGraph);
    if (condStream) cudaStreamDestroy(condStream);
    if (dCtl) cudaFree(dCtl);

    if (!conditionalGraphFinished) {
    const int threads = 128;
    int currentSizeArg = gGenericHostCurrentSize;
    int* currentPtrArg = gGenericCurrent;
    int* nextPtrArg = gGenericNext;
    int sourceOrdinalBaseArg = 0;
    GpuCheckedEdgeControl* edgeControlArg = NULL;
    int graphPartitions = 1;
    void* kernelArgs[] = {
            &dBranch, (void*) &branchLen, &dOp, (void*) &opLen, &dExprProgram,
            &dExprStarts, &dExprLens, &gGenericHeap, &gGenericStateRoots, &gGenericStateRoots,
            &currentPtrArg, &currentSizeArg, &nextPtrArg, &gGenericNextSize,
            &gGenericStateCount, &gGenericVisited, &gGenericOverflow, &gGenericStatus, &gGenericHeapTop, &gGenericHeapWords,
            &gGenericGenerated, &gGenericHashCapacity, &gGenericMaxStates, &gGenericVarCount,
            &sourceOrdinalBaseArg, &edgeControlArg, &graphPartitions };

    cudaStream_t graphStream = NULL;
    cudaGraph_t graph = NULL;
    cudaGraphExec_t graphExec = NULL;
    cudaGraphNode_t memsetNextNode = NULL;
    cudaGraphNode_t memsetStatusNode = NULL;
    cudaGraphNode_t kernelNode = NULL;
    bool graphReady = false;

    cudaError_t graphErr = disableGenericGraph ? cudaErrorInvalidValue : cudaStreamCreateWithFlags(&graphStream, cudaStreamNonBlocking);
    if (graphErr == cudaSuccess) graphErr = cudaGraphCreate(&graph, 0);
    if (graphErr == cudaSuccess) {
        cudaMemsetParams nextMemset;
        memset(&nextMemset, 0, sizeof(nextMemset));
        nextMemset.dst = gGenericNextSize;
        nextMemset.value = 0;
        nextMemset.elementSize = 1;
        nextMemset.width = sizeof(int);
        nextMemset.height = 1;
        graphErr = cudaGraphAddMemsetNode(&memsetNextNode, graph, NULL, 0, &nextMemset);
    }
    if (graphErr == cudaSuccess) {
        cudaMemsetParams statusMemset;
        memset(&statusMemset, 0, sizeof(statusMemset));
        statusMemset.dst = gGenericStatus;
        statusMemset.value = 0;
        statusMemset.elementSize = 1;
        statusMemset.width = sizeof(int);
        statusMemset.height = 1;
        graphErr = cudaGraphAddMemsetNode(&memsetStatusNode, graph, NULL, 0, &statusMemset);
    }
    cudaKernelNodeParams kernelParams;
    memset(&kernelParams, 0, sizeof(kernelParams));
    kernelParams.func = gGenericHasCalls ? (void*) genericResidentStepKernel<false, true> : (void*) genericResidentStepKernel<false>;
    kernelParams.gridDim = dim3(1, 1, 1);
    kernelParams.blockDim = dim3(threads, 1, 1);
    kernelParams.sharedMemBytes = 0;
    kernelParams.kernelParams = kernelArgs;
    if (graphErr == cudaSuccess) {
        cudaGraphNode_t deps[2] = { memsetNextNode, memsetStatusNode };
        graphErr = cudaGraphAddKernelNode(&kernelNode, graph, deps, 2, &kernelParams);
    }
    if (graphErr == cudaSuccess) {
        graphErr = cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);
        graphReady = graphErr == cudaSuccess;
    }

    int depthBudget = maxDepth > 0 ? (int) maxDepth : 0x7fffffff;
    int nextSize = gGenericHostCurrentSize;
    while (gGenericHostCurrentSize > 0 && depthBudget > 0) {
        currentSizeArg = gGenericHostCurrentSize;
        currentPtrArg = gGenericCurrent;
        nextPtrArg = gGenericNext;
        const int blocks = (currentSizeArg + threads - 1) / threads;

        cudaError_t stepLaunchErr = cudaSuccess;
        cudaError_t stepSyncErr = cudaSuccess;
        if (graphReady) {
            kernelParams.gridDim = dim3(blocks, 1, 1);
            kernelParams.blockDim = dim3(threads, 1, 1);
            kernelParams.kernelParams = kernelArgs;
            stepLaunchErr = cudaGraphExecKernelNodeSetParams(graphExec, kernelNode, &kernelParams);
            if (stepLaunchErr == cudaSuccess) stepLaunchErr = cudaGraphLaunch(graphExec, graphStream);
            stepSyncErr = cudaStreamSynchronize(graphStream);
        } else {
            cudaMemset(gGenericNextSize, 0, sizeof(int));
            cudaMemset(gGenericStatus, 0, sizeof(int));
            if (gGenericHasCalls) {
genericResidentStepKernel<false, true><<<blocks, threads>>>(dBranch, branchLen, dOp, opLen, dExprProgram,
                    dExprStarts, dExprLens, gGenericHeap, gGenericStateRoots, gGenericNextStateRoots,
                    gGenericCurrent, gGenericHostCurrentSize, gGenericNext, gGenericNextSize,
                    gGenericStateCount, gGenericVisited, gGenericOverflow, gGenericStatus, gGenericHeapTop, gGenericHeapWords,
                    gGenericGenerated, gGenericHashCapacity, gGenericMaxStates, gGenericVarCount, 0, NULL);
} else {
genericResidentStepKernel<false><<<blocks, threads>>>(dBranch, branchLen, dOp, opLen, dExprProgram,
                    dExprStarts, dExprLens, gGenericHeap, gGenericStateRoots, gGenericNextStateRoots,
                    gGenericCurrent, gGenericHostCurrentSize, gGenericNext, gGenericNextSize,
                    gGenericStateCount, gGenericVisited, gGenericOverflow, gGenericStatus, gGenericHeapTop, gGenericHeapWords,
                    gGenericGenerated, gGenericHashCapacity, gGenericMaxStates, gGenericVarCount, 0, NULL);
}
            stepLaunchErr = cudaGetLastError();
            stepSyncErr = cudaDeviceSynchronize();
        }
        if (stepLaunchErr != cudaSuccess || stepSyncErr != cudaSuccess) {
            int status = 1000 + (stepLaunchErr != cudaSuccess ? (int) stepLaunchErr : (int) stepSyncErr);
            cudaMemcpy(gGenericStatus, &status, sizeof(int), cudaMemcpyHostToDevice);
        }

        int status = 0;
        int overflow = 0;
        cudaMemcpy(&nextSize, gGenericNextSize, sizeof(int), cudaMemcpyDeviceToHost);
        if (gGenericStatus) cudaMemcpy(&status, gGenericStatus, sizeof(int), cudaMemcpyDeviceToHost);
        if (gGenericOverflow) cudaMemcpy(&overflow, gGenericOverflow, sizeof(int), cudaMemcpyDeviceToHost);
        if (status == 0 && overflow == 0) {
            const int fixedPrefixWords = gGenericBaseHeapWords + constantLen;
            if (!genericResidentFinishLayer(nextSize, fixedPrefixWords, heapTopBefore)) {
                cudaMemcpy(&status, gGenericStatus, sizeof(int), cudaMemcpyDeviceToHost);
            }
            heapTopBefore = genericResidentReadHeapTop();
        }
        if (status == 0 && overflow == 0) {
            int* tmp = gGenericCurrent;
            gGenericCurrent = gGenericNext;
            gGenericNext = tmp;
            gGenericHostCurrentSize = nextSize;
        }
        gGenericDepth++;
        depthBudget--;
        if (nextSize <= 0 || status != 0 || overflow != 0) break;
    }

    if (graphExec) cudaGraphExecDestroy(graphExec);
    if (graph) cudaGraphDestroy(graph);
    if (graphStream) cudaStreamDestroy(graphStream);
    }

    return (jint) gGenericHostCurrentSize;
}

extern "C"
JNIEXPORT void JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_configureGeneration(
        JNIEnv*, jclass, jint layout, jboolean sizeByCapacity) {
    gGenerationLayout = layout;
    gSizeGenerationByCapacity = sizeByCapacity == JNI_TRUE;
}

extern "C"
JNIEXPORT void JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_enableResumableVisitedProbe(
        JNIEnv* env, jclass) {
    if (!gGenericGpuSegmented || !gSemanticPendingEnabled
            || (gSemanticIdentityMode != 1 && gSemanticIdentityMode != GPU_IDENTITY_NEW_LEGACY64)
            || gSemanticPendingPermutationCount != 1 || gSemanticViewMode != 0) {
        gpuCsrCycleInvalid(env, "resumable visited probe requires legacy64 or new-legacy64 GPU-segmented identity");
        return;
    }
    const bool enabled = true;
    gpuCsrCycleError(env, cudaMemcpyToSymbol(dResumableVisitedProbe, &enabled, sizeof(enabled)),
            "resumable visited probe setup");
}

extern "C"
JNIEXPORT jint JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_generationSourceLimit(
        JNIEnv*, jclass, jint prefixWords, jint inputWords) {
    // Keep half of both fixed pools available for changes in fan-out and value size.
    const long long headroom = std::max(0LL, (long long) gGenericHeapWords - prefixWords - inputWords);
    int limit = gGpuSourceCapacity;
    if (!gPeakWordsPerSource) limit = std::min(limit, 1024);
    limit = std::min(limit, (int)(headroom / 2 / std::max(1, gPeakWordsPerSource)));
    limit = std::min(limit, gGenericMaxStates / 2 / std::max(1, gPeakAcceptedPerSource));
    return std::max(1, limit);
}

extern "C"
JNIEXPORT jlongArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_genericFrontierStats(JNIEnv* env, jclass) {
    jlongArray result = env->NewLongArray(12);
    unsigned long long generated = 0ULL;
    int distinct = 0;
    int overflow = 0;
    int status = 0;
    int heapWords = 0;
    if (gGenericGenerated) cudaMemcpy(&generated, gGenericGenerated, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    if (gGenericGpuSegmented) {
        distinct = gGpuSegmentedDistinctCount > 2147483647ULL
                ? 2147483647 : (int) gGpuSegmentedDistinctCount;
    } else if (gGenericStateCount) {
        cudaMemcpy(&distinct, gGenericStateCount, sizeof(int), cudaMemcpyDeviceToHost);
    }
    if (gGenericOverflow) cudaMemcpy(&overflow, gGenericOverflow, sizeof(int), cudaMemcpyDeviceToHost);
    if (gGenericStatus) cudaMemcpy(&status, gGenericStatus, sizeof(int), cudaMemcpyDeviceToHost);
    if (gGenericHeapTop) cudaMemcpy(&heapWords, gGenericHeapTop, sizeof(int), cudaMemcpyDeviceToHost);
    jlong stats[14];
    stats[0] = (jlong) generated;
    stats[1] = gGenericGpuSegmented
            ? (jlong) gGpuSegmentedDistinctCount : (jlong) distinct;
    stats[2] = (jlong) (gGenericSegmented ? gGenericHostFrontierSize : gGenericHostCurrentSize);
    stats[3] = (jlong) gGenericDepth;
    stats[4] = (jlong) overflow;
    stats[5] = (jlong) status;
    stats[6] = (jlong) heapWords;
    stats[7] = (jlong) gGenericPeakHeapWords;
    stats[8] = (jlong) gGenericGcCount;
    stats[9] = (jlong) gGenericGcSkippedCount;
    stats[10] = (jlong) gGenericLayersSinceGc;
    stats[11] = gGenericGcEnabled ? 1L : 0L;
    env->SetLongArrayRegion(result, 0, 12, stats);
    return result;
}

extern "C"
JNIEXPORT jlongArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_genericFrontierTransferStats(JNIEnv* env, jclass) {
    static const jsize GPU_TRANSFER_STATS_WORDS = 14;
    unsigned long long shareHits = 0ULL;
    unsigned long long shareMisses = 0ULL;
    if (gGpuShareHits) cudaMemcpy(&shareHits, gGpuShareHits, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    if (gGpuShareMisses) cudaMemcpy(&shareMisses, gGpuShareMisses, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    jlong stats[GPU_TRANSFER_STATS_WORDS];
    stats[0] = (jlong) gTransferH2DBytes;
    stats[1] = (jlong) gTransferD2HPayloadBytes;
    stats[2] = (jlong) gTransferD2HControlBytes;
    stats[3] = (jlong) gTransferH2DCalls;
    stats[4] = (jlong) gTransferD2HCalls;
    stats[5] = (jlong) gTransferH2DWaitNanos;
    stats[6] = (jlong) gTransferD2HWaitNanos;
    stats[7] = (jlong) gTransferSegmentHeaders;
    stats[8] = (jlong) gTransferAcceptedStates;
    stats[9] = (jlong) gTransferDynamicHeapWords;
    stats[10] = (jlong) shareHits;
    stats[11] = (jlong) shareMisses;
    stats[12] = (jlong) gTransferRawEdges;
    stats[13] = (jlong) gTransferCsrEdges;
    jlongArray result = env->NewLongArray(GPU_TRANSFER_STATS_WORDS);
    if (result != NULL) {
        env->SetLongArrayRegion(result, 0, GPU_TRANSFER_STATS_WORDS, stats);
    }
    return result;
}

extern "C"
JNIEXPORT jlongArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_genericFrontierSnapshot(JNIEnv* env, jclass) {
    std::vector<long long> emptyHeap;
    std::vector<long long> emptyRoots;
    if (gGenericHeap == NULL || gGenericStateRoots == NULL || gGenericCurrent == NULL
            || gGenericNextStateRoots == NULL || gGenericHostCurrentSize <= 0) {
        return genericSegmentPacket(env, GPU_TLA_SUCC_STATUS_OK, 0, 0, gGenericVarCount,
                emptyHeap, emptyRoots);
    }

    int heapTop = 0;
    cudaError_t err = cudaMemcpy(&heapTop, gGenericHeapTop, sizeof(int), cudaMemcpyDeviceToHost);
    const int count = gGenericHostCurrentSize;
    if (err != cudaSuccess || heapTop < 0 || heapTop > gGenericHeapWords
            || count < 0 || count > gGenericMaxStates || gGenericVarCount <= 0) {
        return genericSegmentPacket(env, GPU_TLA_SUCC_STATUS_BAD_PROGRAM, 0, 0,
                gGenericVarCount, emptyHeap, emptyRoots);
    }

    std::vector<long long> heap((size_t) heapTop);
    if (heapTop > 0) {
        err = cudaMemcpy(heap.data(), gGenericHeap, (size_t) heapTop * sizeof(long long),
                cudaMemcpyDeviceToHost);
    }
    if (err != cudaSuccess) {
        return genericSegmentPacket(env, 1000 + (int) err, 0, 0, gGenericVarCount,
                emptyHeap, emptyRoots);
    }

    const long long totalRootsLong = (long long) count * gGenericVarCount;
    if (totalRootsLong > 2147483647LL) {
        return genericSegmentPacket(env, GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED, 0, 0,
                gGenericVarCount, emptyHeap, emptyRoots);
    }
    const int totalRoots = (int) totalRootsLong;
    std::vector<int> roots((size_t) totalRoots);
    const int threads = 128;
    const int blocks = (totalRoots + threads - 1) / threads;
    genericResidentSnapshotRootsKernel<<<blocks, threads>>>(gGenericStateRoots, gGenericCurrent,
            count, gGenericVarCount, gGenericNextStateRoots);
    const cudaError_t launchErr = cudaGetLastError();
    const cudaError_t syncErr = launchErr == cudaSuccess ? cudaDeviceSynchronize() : launchErr;
    if (launchErr != cudaSuccess || syncErr != cudaSuccess) {
        const int status = 1000 + (int) (launchErr != cudaSuccess ? launchErr : syncErr);
        return genericSegmentPacket(env, status, 0, 0, gGenericVarCount,
                emptyHeap, emptyRoots);
    }
    if (totalRoots > 0) {
        err = cudaMemcpy(roots.data(), gGenericNextStateRoots,
                (size_t) totalRoots * sizeof(int), cudaMemcpyDeviceToHost);
    }
    if (err != cudaSuccess) {
        return genericSegmentPacket(env, 1000 + (int) err, 0, 0, gGenericVarCount,
                emptyHeap, emptyRoots);
    }

    std::vector<long long> rootsAsLong((size_t) totalRoots);
    for (int i = 0; i < totalRoots; i++) rootsAsLong[(size_t) i] = roots[(size_t) i];
    return genericSegmentPacket(env, GPU_TLA_SUCC_STATUS_OK, count, heapTop,
            gGenericVarCount, heap, rootsAsLong);
}


extern "C"
JNIEXPORT jlongArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_evalIR(JNIEnv* env, jclass,
        jlongArray programArray, jlongArray heapArray, jlongArray currentRootsArray, jlongArray nextRootsArray) {
    jlongArray result = env->NewLongArray(4);
    jlong defaultResult[4] = { (jlong) GPU_TLA_IR_STATUS_TYPE_ERROR, 0L, -1L, 0L };

    const int programLen = env->GetArrayLength(programArray);
    if (!gpuTlaConfigureRuntime(env)) return NULL;
    const int heapLen = env->GetArrayLength(heapArray);
    const int currentLen = env->GetArrayLength(currentRootsArray);
    const int nextLen = env->GetArrayLength(nextRootsArray);
    if (programLen <= 0 || heapLen <= 0 || currentLen <= 0 || currentLen != nextLen) {
        env->SetLongArrayRegion(result, 0, 4, defaultResult);
        return result;
    }

    jlong* hProgramJ = env->GetLongArrayElements(programArray, NULL);
    jlong* hHeapJ = env->GetLongArrayElements(heapArray, NULL);
    jlong* hCurrentJ = env->GetLongArrayElements(currentRootsArray, NULL);
    jlong* hNextJ = env->GetLongArrayElements(nextRootsArray, NULL);

    long long* dProgram = NULL;
    long long* dHeap = NULL;
    long long* dCurrent = NULL;
    long long* dNext = NULL;
    long long* dOut = NULL;
    int* dHeapTop = NULL;
    long long hOut[4] = { (long long) GPU_TLA_IR_STATUS_TYPE_ERROR, 0LL, -1LL, 0LL };
    const int heapCapacity = heapLen + 4096;

    cudaMalloc(&dProgram, (size_t) programLen * sizeof(long long));
    cudaMalloc(&dHeap, (size_t) heapCapacity * sizeof(long long));
    cudaMalloc(&dCurrent, (size_t) currentLen * sizeof(long long));
    cudaMalloc(&dNext, (size_t) nextLen * sizeof(long long));
    cudaMalloc(&dOut, 4 * sizeof(long long));
    cudaMalloc(&dHeapTop, sizeof(int));
    cudaMemcpy(dProgram, hProgramJ, (size_t) programLen * sizeof(long long), cudaMemcpyHostToDevice);
    cudaMemset(dHeap, 0, (size_t) heapCapacity * sizeof(long long));
    cudaMemcpy(dHeap, hHeapJ, (size_t) heapLen * sizeof(long long), cudaMemcpyHostToDevice);
    cudaMemcpy(dHeapTop, &heapLen, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dCurrent, hCurrentJ, (size_t) currentLen * sizeof(long long), cudaMemcpyHostToDevice);
    cudaMemcpy(dNext, hNextJ, (size_t) nextLen * sizeof(long long), cudaMemcpyHostToDevice);

    if (gpuTlaProgramHasCalls(reinterpret_cast<const long long*>(hProgramJ), programLen)) {
if (!gpuTlaEnsureCallScratch(env, 1)) return NULL;
gpuTlaEvalIrKernel<true><<<1, 1>>>(dProgram, programLen, dHeap, dCurrent, dNext, currentLen, dOut, dHeapTop, heapCapacity);
} else {
gpuTlaEvalIrKernel<<<1, 1>>>(dProgram, programLen, dHeap, dCurrent, dNext, currentLen, dOut, dHeapTop, heapCapacity);
}
    cudaDeviceSynchronize();
    cudaMemcpy(hOut, dOut, 4 * sizeof(long long), cudaMemcpyDeviceToHost);

    cudaFree(dProgram);
    cudaFree(dHeap);
    cudaFree(dCurrent);
    cudaFree(dNext);
    cudaFree(dOut);
    cudaFree(dHeapTop);

    env->ReleaseLongArrayElements(programArray, hProgramJ, JNI_ABORT);
    env->ReleaseLongArrayElements(heapArray, hHeapJ, JNI_ABORT);
    env->ReleaseLongArrayElements(currentRootsArray, hCurrentJ, JNI_ABORT);
    env->ReleaseLongArrayElements(nextRootsArray, hNextJ, JNI_ABORT);

    jlong out[4] = { (jlong) hOut[0], (jlong) hOut[1], (jlong) hOut[2], (jlong) hOut[3] };
    env->SetLongArrayRegion(result, 0, 4, out);
    return result;
}

extern "C"
JNIEXPORT jlongArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_semanticValidationViewIdentity(
        JNIEnv* env, jclass, jlongArray heapArray, jintArray rootsArray) {
    if (!gSemanticViewMode || gGenericHeap == NULL || heapArray == NULL || rootsArray == NULL
            || env->GetArrayLength(rootsArray) != gGenericVarCount) {
        gpuCsrCycleInvalid(env, "VIEW identity oracle requires an active VIEW backend and complete roots");
        return NULL;
    }
    const int words = env->GetArrayLength(heapArray);
    const int prefix = gGenericBaseHeapWords + (int) gSemanticViewConstants.size();
    if (words <= 0 || prefix > gGenericHeapWords - words) {
        gpuCsrCycleInvalid(env, "VIEW identity oracle exceeds the heap capacity");
        return NULL;
    }
    std::vector<long long> input(words);
    std::vector<jint> roots(gGenericVarCount);
    env->GetLongArrayRegion(heapArray, 0, words, reinterpret_cast<jlong*>(input.data()));
    env->GetIntArrayRegion(rootsArray, 0, gGenericVarCount, roots.data());
    if (env->ExceptionCheck()) return NULL;
    std::vector<long long> expanded(gGenericVarCount);
    for (int i = 0; i < gGenericVarCount; i++) {
        if (roots[i] < 0 || roots[i] >= words) {
            gpuCsrCycleInvalid(env, "VIEW identity oracle root is out of bounds");
            return NULL;
        }
        expanded[i] = prefix + roots[i];
    }
    if (!genericHostRebaseHeap(input, prefix)) {
        gpuCsrCycleInvalid(env, "VIEW identity oracle received a malformed value heap");
        return NULL;
    }
    long long* deviceRoots = NULL;
    unsigned long long* output = NULL;
    int* status = NULL;
    int hostStatus = 0, top = prefix + words;
    jlong pair[2];
    cudaError_t error = cudaMemcpy(gGenericHeap + prefix, input.data(),
            (size_t) words * sizeof(jlong), cudaMemcpyHostToDevice);
    if (error == cudaSuccess) error = semanticCopyVector(&deviceRoots, expanded);
    if (error == cudaSuccess) error = cudaMalloc(&output, sizeof(pair));
    if (error == cudaSuccess) error = cudaMalloc(&status, sizeof(int));
    if (error == cudaSuccess) error = cudaMemset(status, 0, sizeof(int));
    if (error == cudaSuccess) error = cudaMemcpy(gGenericHeapTop, &top, sizeof(top), cudaMemcpyHostToDevice);
    if (error == cudaSuccess) {
        gpuSemanticValidationViewKernel<false><<<1, 1>>>(gGenericHeap, deviceRoots,
                gGenericVarCount, output, status);
        error = cudaGetLastError();
    }
    if (error == cudaSuccess) error = cudaMemcpy(&hostStatus, status, sizeof(int), cudaMemcpyDeviceToHost);
    if (error == cudaSuccess && hostStatus == 0) error = cudaMemcpy(pair, output, sizeof(pair), cudaMemcpyDeviceToHost);
    if (deviceRoots) cudaFree(deviceRoots);
    if (output) cudaFree(output);
    if (status) cudaFree(status);
    if (gpuCsrCycleError(env, error, "VIEW identity oracle")) return NULL;
    if (hostStatus != 0) {
        if (fingerprintTraversalFailed(env)) return NULL;
        gpuCsrCycleInvalid(env, "VIEW identity oracle evaluation failed");
        return NULL;
    }
    jlongArray result = env->NewLongArray(2);
    if (result != NULL) env->SetLongArrayRegion(result, 0, 2, pair);
    return result;
}

static jlongArray semanticValidationFingerprints(JNIEnv* env,
        jlongArray heapArray, jlongArray rootsArray, jint vars, bool active, bool narrow) {
    if (heapArray == NULL || rootsArray == NULL || vars <= 0 || vars > 128
            || !gSemanticPendingEnabled || gSemanticNextStableId == NULL) {
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),
                "GPU semantic fingerprint validation requires an active backend");
        return NULL;
    }
    const int heapLen = env->GetArrayLength(heapArray);
    const int rootsLen = env->GetArrayLength(rootsArray);
    if (heapLen <= 0 || rootsLen % vars != 0) {
        env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"),
                "invalid semantic validation heap/roots");
        return NULL;
    }
    const int count = rootsLen / vars;
    if (count > INT_MAX / 2) {
        gpuCsrCycleInvalid(env, "identity validation output exceeds Java array capacity");
        return NULL;
    }
    const int outputCount = count * (active ? 2 : 1);
    jlongArray result = env->NewLongArray(outputCount);
    if (result == NULL || count == 0) return result;
    std::vector<jlong> heap(heapLen), roots(rootsLen), fingerprints(outputCount);
    env->GetLongArrayRegion(heapArray, 0, heapLen, heap.data());
    env->GetLongArrayRegion(rootsArray, 0, rootsLen, roots.data());
    if (env->ExceptionCheck()) return NULL;
    for (int root = 0; root < rootsLen; root++) {
        if (roots[root] < 0 || roots[root] >= heapLen) {
            env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"),
                    "semantic validation root is out of bounds");
            return NULL;
        }
    }
    long long *deviceHeap = NULL, *deviceRoots = NULL;
    unsigned long long* deviceOutput = NULL;
    int* deviceStatus = NULL;
    int status = 0;
    cudaError_t error = cudaMalloc(&deviceHeap, (size_t) heapLen * sizeof(long long));
    if (error == cudaSuccess) error = cudaMalloc(&deviceRoots, (size_t) rootsLen * sizeof(long long));
    if (error == cudaSuccess) error = cudaMalloc(&deviceOutput, (size_t) outputCount * sizeof(unsigned long long));
    if (error == cudaSuccess) error = cudaMalloc(&deviceStatus, sizeof(int));
    if (error == cudaSuccess) error = cudaMemcpy(deviceHeap, heap.data(), (size_t) heapLen * sizeof(long long), cudaMemcpyHostToDevice);
    if (error == cudaSuccess) error = cudaMemcpy(deviceRoots, roots.data(), (size_t) rootsLen * sizeof(long long), cudaMemcpyHostToDevice);
    if (error == cudaSuccess) error = cudaMemset(deviceStatus, 0, sizeof(int));
    if (error == cudaSuccess) {
        for (int base = 0; base < count && error == cudaSuccess;) {
            const int lanes = gFingerprintSortSlots ? std::min(count - base, gFingerprintSortSlots) : count;
            const int blocks = (lanes - 1) / 128 + 1;
            const long long* input = deviceRoots + (size_t) base * vars;
            if (active) {
                gpuSemanticValidationIdentityKernel<false><<<blocks, 128>>>(deviceHeap,
                        input, lanes, vars, narrow, deviceOutput + (size_t) base * 2, deviceStatus);
            } else {
                gpuSemanticValidationFingerprintsKernel<<<blocks, 128>>>(deviceHeap,
                        input, lanes, vars, deviceOutput + base, deviceStatus);
            }
            error = cudaGetLastError();
            base += lanes;
        }
    }
    if (error == cudaSuccess) error = cudaMemcpy(&status, deviceStatus, sizeof(int), cudaMemcpyDeviceToHost);
    if (error == cudaSuccess && status == 0) error = cudaMemcpy(fingerprints.data(), deviceOutput,
            (size_t) outputCount * sizeof(jlong), cudaMemcpyDeviceToHost);
    if (deviceHeap != NULL) cudaFree(deviceHeap);
    if (deviceRoots != NULL) cudaFree(deviceRoots);
    if (deviceOutput != NULL) cudaFree(deviceOutput);
    if (deviceStatus != NULL) cudaFree(deviceStatus);
    if (error != cudaSuccess || status != 0) {
        if (error == cudaSuccess && fingerprintTraversalFailed(env)) return NULL;
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),
                error != cudaSuccess ? cudaGetErrorString(error)
                        : "GPU canonical validation fingerprint failed");
        return NULL;
    }
    env->SetLongArrayRegion(result, 0, outputCount, fingerprints.data());
    return result;
}

extern "C"
JNIEXPORT jlongArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_semanticValidationFingerprints(
        JNIEnv* env, jclass, jlongArray heap, jlongArray roots, jint vars) {
    return semanticValidationFingerprints(env, heap, roots, vars, false, false);
}

extern "C"
JNIEXPORT jlongArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_semanticValidationIdentity(
        JNIEnv* env, jclass, jlongArray heap, jlongArray roots, jint vars, jboolean narrow) {
    if (gSemanticViewMode != 0) {
        gpuCsrCycleInvalid(env, "active non-VIEW identity validation cannot evaluate VIEW");
        return NULL;
    }
    return semanticValidationFingerprints(env, heap, roots, vars, true, narrow);
}

extern "C"
JNIEXPORT jintArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_semanticValidationVisitedIds(
        JNIEnv* env, jclass, jlongArray fingerprintArray, jlongArray digestArray) {
    if (!gSemanticPendingEnabled || gSemanticNextStableId == NULL) {
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),
                "visited validation requires an initialized GPU semantic backend");
        return NULL;
    }
    const int count = fingerprintArray == NULL ? -1 : env->GetArrayLength(fingerprintArray);
    if (count < 0 || digestArray == NULL || env->GetArrayLength(digestArray) != count) {
        env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"),
                "invalid visited validation digest arrays");
        return NULL;
    }
    jintArray result = env->NewIntArray(count);
    if (result == NULL || count == 0) return result;
    std::vector<jlong> fingerprints(count), digests(count);
    std::vector<jint> ids(count);
    env->GetLongArrayRegion(fingerprintArray, 0, count, fingerprints.data());
    env->GetLongArrayRegion(digestArray, 0, count, digests.data());
    if (env->ExceptionCheck()) return NULL;
    if (semanticIdentitySingleKey(gSemanticIdentityMode) || gLegacy64KeyOnly) {
        for (int i = 0; i < count; i++) {
            if (digests[i] != 0) {
                gpuCsrCycleInvalid(env, "single-key visited requires zero digest input");
                return NULL;
            }
        }
    }
    unsigned long long *deviceFingerprints = NULL, *deviceDigests = NULL;
    int *deviceIds = NULL, *deviceOverflow = NULL;
    int overflow = 0;
    cudaError_t error = cudaMalloc(&deviceFingerprints, (size_t) count * sizeof(jlong));
    if (error == cudaSuccess) error = cudaMalloc(&deviceDigests, (size_t) count * sizeof(jlong));
    if (error == cudaSuccess) error = cudaMalloc(&deviceIds, (size_t) count * sizeof(jint));
    if (error == cudaSuccess) error = cudaMalloc(&deviceOverflow, sizeof(int));
    if (error == cudaSuccess) error = cudaMemcpy(deviceFingerprints, fingerprints.data(),
            (size_t) count * sizeof(jlong), cudaMemcpyHostToDevice);
    if (error == cudaSuccess) error = cudaMemcpy(deviceDigests, digests.data(),
            (size_t) count * sizeof(jlong), cudaMemcpyHostToDevice);
    if (error == cudaSuccess) error = cudaMemset(deviceOverflow, 0, sizeof(int));
    if (error == cudaSuccess) {
        gpuSemanticValidationVisitedKernel<<<(count + 127) / 128, 128>>>(
                deviceFingerprints, deviceDigests, count, deviceIds, deviceOverflow);
        error = cudaGetLastError();
    }
    if (error == cudaSuccess) error = cudaMemcpy(&overflow, deviceOverflow,
            sizeof(int), cudaMemcpyDeviceToHost);
    if (error == cudaSuccess && overflow == 0) error = cudaMemcpy(ids.data(), deviceIds,
            (size_t) count * sizeof(jint), cudaMemcpyDeviceToHost);
    if (deviceFingerprints) cudaFree(deviceFingerprints);
    if (deviceDigests) cudaFree(deviceDigests);
    if (deviceIds) cudaFree(deviceIds);
    if (deviceOverflow) cudaFree(deviceOverflow);
    if (error != cudaSuccess || overflow != 0) {
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),
                error != cudaSuccess ? cudaGetErrorString(error) : "visited validation capacity exceeded");
        return NULL;
    }
    env->SetIntArrayRegion(result, 0, count, ids.data());
    return result;
}

extern "C"
JNIEXPORT jlongArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_fingerprintState(JNIEnv* env, jclass,
        jlongArray heapArray, jlongArray rootsArray) {
    if (!gpuTlaConfigureRuntime(env)) return NULL;
    const int heapLen = env->GetArrayLength(heapArray);
    const int varCount = env->GetArrayLength(rootsArray);
    jlongArray result = env->NewLongArray(1);
    if (heapLen <= 0 || varCount <= 0) return result;

    jlong* hHeap = env->GetLongArrayElements(heapArray, NULL);
    jlong* hRoots = env->GetLongArrayElements(rootsArray, NULL);
    long long* dHeap = NULL;
    long long* dRoots = NULL;
    unsigned long long* dOut = NULL;
    unsigned long long fingerprint = 0ULL;
    cudaMalloc(&dHeap, (size_t) heapLen * sizeof(long long));
    cudaMalloc(&dRoots, (size_t) varCount * sizeof(long long));
    cudaMalloc(&dOut, sizeof(unsigned long long));
    cudaMemcpy(dHeap, hHeap, (size_t) heapLen * sizeof(long long), cudaMemcpyHostToDevice);
    cudaMemcpy(dRoots, hRoots, (size_t) varCount * sizeof(long long), cudaMemcpyHostToDevice);
    gpuTlaFingerprintStateKernel<<<1, 1>>>(dHeap, dRoots, varCount, dOut);
    cudaDeviceSynchronize();
    cudaMemcpy(&fingerprint, dOut, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaFree(dHeap);
    cudaFree(dRoots);
    cudaFree(dOut);
    env->ReleaseLongArrayElements(heapArray, hHeap, JNI_ABORT);
    env->ReleaseLongArrayElements(rootsArray, hRoots, JNI_ABORT);
    const jlong out[1] = { (jlong) fingerprint };
    env->SetLongArrayRegion(result, 0, 1, out);
    return result;
}

extern "C"
JNIEXPORT jlongArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_deduplicateFingerprints(JNIEnv* env, jclass,
        jlongArray fingerprintsArray) {
    if (!gpuTlaConfigureRuntime(env)) return NULL;
    const int count = env->GetArrayLength(fingerprintsArray);
    jlongArray result = env->NewLongArray(count);
    if (count <= 0) return result;
    const int capacity = nextPow2Int(count < 2 ? 2 : count * 2);
    jlong* hFingerprints = env->GetLongArrayElements(fingerprintsArray, NULL);
    long long* dFingerprints = NULL;
    unsigned long long* dTable = NULL;
    unsigned char* dKeep = NULL;
    unsigned char* hKeep = new unsigned char[(size_t) count];
    jlong* out = new jlong[(size_t) count];
    cudaMalloc(&dFingerprints, (size_t) count * sizeof(long long));
    cudaMalloc(&dTable, (size_t) capacity * sizeof(unsigned long long));
    cudaMalloc(&dKeep, (size_t) count * sizeof(unsigned char));
    cudaMemcpy(dFingerprints, hFingerprints, (size_t) count * sizeof(long long), cudaMemcpyHostToDevice);
    cudaMemset(dTable, 0, (size_t) capacity * sizeof(unsigned long long));
    cudaMemset(dKeep, 0, (size_t) count * sizeof(unsigned char));
    const int threads = 256;
    const int blocks = (count + threads - 1) / threads;
    gpuTlaDeduplicateFingerprintsKernel<<<blocks, threads>>>(dFingerprints, count, dTable, capacity, dKeep);
    cudaDeviceSynchronize();
    cudaMemcpy(hKeep, dKeep, (size_t) count * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    for (int i = 0; i < count; i++) out[i] = hKeep[i] == 0 ? 0L : 1L;
    env->SetLongArrayRegion(result, 0, count, out);
    delete[] out;
    delete[] hKeep;
    cudaFree(dFingerprints);
    cudaFree(dTable);
    cudaFree(dKeep);
    env->ReleaseLongArrayElements(fingerprintsArray, hFingerprints, JNI_ABORT);
    return result;
}
extern "C"
JNIEXPORT jlongArray JNICALL Java_tlc2_tool_gpu_GPUCheckedKernel_expandSuccessors(JNIEnv* env, jclass,
        jlongArray branchArray, jlongArray opArray, jlongArray exprProgramArray,
        jlongArray exprStartsArray, jlongArray exprLensArray, jlongArray heapArray,
        jlongArray currentRootsArray, jint maxSuccessors) {
    if (!gpuTlaConfigureRuntime(env)) return NULL;
    const int branchLen = env->GetArrayLength(branchArray);
    const int opLen = env->GetArrayLength(opArray);
    const int exprProgramLen = env->GetArrayLength(exprProgramArray);
    const int exprStartsLen = env->GetArrayLength(exprStartsArray);
    const int exprLensLen = env->GetArrayLength(exprLensArray);
    const int heapLen = env->GetArrayLength(heapArray);
    const int varCount = env->GetArrayLength(currentRootsArray);
    const int maxOut = maxSuccessors > 0 ? (int) maxSuccessors : 1;

    if (branchLen <= 0 || opLen < 0 || exprProgramLen <= 0 || exprStartsLen != exprLensLen
            || heapLen <= 0 || varCount <= 0) {
        jlongArray bad = env->NewLongArray(4);
        jlong raw[4] = { (jlong) GPU_TLA_SUCC_STATUS_BAD_PROGRAM, (jlong) varCount, 0L, 0L };
        env->SetLongArrayRegion(bad, 0, 4, raw);
        return bad;
    }

    const long long requestedHeapCapacityLong = (long long) heapLen + 4096LL
            + (long long) maxOut * (varCount + 1LL) * 4LL;
    if (requestedHeapCapacityLong > 2147483647LL) {
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, "generic GPU successor heap request exceeds 32-bit capacity");
        return NULL;
    }
    const int requestedHeapCapacity = (int) requestedHeapCapacityLong;
    const cudaError_t cacheErr = ensureGenericSuccessorCache(branchLen, opLen, exprProgramLen,
            exprStartsLen, varCount, maxOut, requestedHeapCapacity);
    if (cacheErr != cudaSuccess) {
        char message[256];
        snprintf(message, sizeof(message), "generic GPU successor cache allocation failed: %s",
                cudaGetErrorString(cacheErr));
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, message);
        return NULL;
    }

    jlong* hBranch = env->GetLongArrayElements(branchArray, NULL);
    jlong* hOp = env->GetLongArrayElements(opArray, NULL);
    jlong* hExprProgram = env->GetLongArrayElements(exprProgramArray, NULL);
    jlong* hExprStarts = env->GetLongArrayElements(exprStartsArray, NULL);
    jlong* hExprLens = env->GetLongArrayElements(exprLensArray, NULL);
    jlong* hHeap = env->GetLongArrayElements(heapArray, NULL);
    jlong* hRoots = env->GetLongArrayElements(currentRootsArray, NULL);

    cudaError_t ioErr = cudaMemcpy(gSuccBranch, hBranch,
            (size_t) branchLen * sizeof(long long), cudaMemcpyHostToDevice);
    if (ioErr == cudaSuccess && opLen > 0) ioErr = cudaMemcpy(gSuccOp, hOp,
            (size_t) opLen * sizeof(long long), cudaMemcpyHostToDevice);
    if (ioErr == cudaSuccess) ioErr = cudaMemcpy(gSuccExprProgram, hExprProgram,
            (size_t) exprProgramLen * sizeof(long long), cudaMemcpyHostToDevice);
    if (ioErr == cudaSuccess) ioErr = cudaMemcpy(gSuccExprStarts, hExprStarts,
            (size_t) exprStartsLen * sizeof(long long), cudaMemcpyHostToDevice);
    if (ioErr == cudaSuccess) ioErr = cudaMemcpy(gSuccExprLens, hExprLens,
            (size_t) exprLensLen * sizeof(long long), cudaMemcpyHostToDevice);
    if (ioErr == cudaSuccess) ioErr = cudaMemcpy(gSuccHeap, hHeap,
            (size_t) heapLen * sizeof(long long), cudaMemcpyHostToDevice);
    if (ioErr == cudaSuccess) ioErr = cudaMemcpy(gSuccRoots, hRoots,
            (size_t) varCount * sizeof(long long), cudaMemcpyHostToDevice);
    if (ioErr == cudaSuccess) ioErr = cudaMemcpy(gSuccHeapTop, &heapLen,
            sizeof(int), cudaMemcpyHostToDevice);
    if (ioErr == cudaSuccess) ioErr = cudaMemset(gSuccOut, 0, 4 * sizeof(long long));

    long long header[4] = { 0LL, (long long) varCount, 0LL, 0LL };
    int returnedHeapWords = 0;
    cudaError_t launchErr = cudaSuccess;
    cudaError_t syncErr = cudaSuccess;
    if (ioErr == cudaSuccess) {
        if (gpuTlaProgramHasCalls(reinterpret_cast<const long long*>(hExprProgram), exprProgramLen)) {
if (!gpuTlaEnsureCallScratch(env, 1)) return NULL;
gpuTlaExpandSuccessorsKernel<true><<<1, 1>>>(gSuccBranch, branchLen, gSuccOp, opLen,
                gSuccExprProgram, gSuccExprStarts, gSuccExprLens, gSuccHeap, gSuccRoots,
                varCount, maxOut, gSuccHeapTop, gSuccHeapCapacity, gSuccOut);
} else {
gpuTlaExpandSuccessorsKernel<<<1, 1>>>(gSuccBranch, branchLen, gSuccOp, opLen,
                gSuccExprProgram, gSuccExprStarts, gSuccExprLens, gSuccHeap, gSuccRoots,
                varCount, maxOut, gSuccHeapTop, gSuccHeapCapacity, gSuccOut);
}
        launchErr = cudaGetLastError();
        syncErr = launchErr == cudaSuccess ? cudaDeviceSynchronize() : launchErr;
    }
    if (ioErr == cudaSuccess && launchErr == cudaSuccess && syncErr == cudaSuccess) {
        ioErr = cudaMemcpy(header, gSuccOut, 4 * sizeof(long long), cudaMemcpyDeviceToHost);
    }
    if (ioErr == cudaSuccess) {
        ioErr = cudaMemcpy(&returnedHeapWords, gSuccHeapTop, sizeof(int), cudaMemcpyDeviceToHost);
    }

    if (ioErr != cudaSuccess || launchErr != cudaSuccess || syncErr != cudaSuccess) {
        char message[512];
        snprintf(message, sizeof(message),
                "generic GPU successor execution failed: transfer=%s, launch=%s, sync=%s",
                cudaGetErrorString(ioErr), cudaGetErrorString(launchErr), cudaGetErrorString(syncErr));
        env->ReleaseLongArrayElements(branchArray, hBranch, JNI_ABORT);
        env->ReleaseLongArrayElements(opArray, hOp, JNI_ABORT);
        env->ReleaseLongArrayElements(exprProgramArray, hExprProgram, JNI_ABORT);
        env->ReleaseLongArrayElements(exprStartsArray, hExprStarts, JNI_ABORT);
        env->ReleaseLongArrayElements(exprLensArray, hExprLens, JNI_ABORT);
        env->ReleaseLongArrayElements(heapArray, hHeap, JNI_ABORT);
        env->ReleaseLongArrayElements(currentRootsArray, hRoots, JNI_ABORT);
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, message);
        return NULL;
    }

    int count = header[2] < 0LL ? 0 : (int) header[2];
    if (count > maxOut) count = maxOut;
    if (returnedHeapWords < heapLen) returnedHeapWords = heapLen;
    if (returnedHeapWords > gSuccHeapCapacity) returnedHeapWords = gSuccHeapCapacity;
    const long long compactLenLong = 5LL + count + (long long) count * varCount + returnedHeapWords;
    if (compactLenLong > 2147483647LL) {
        env->ReleaseLongArrayElements(branchArray, hBranch, JNI_ABORT);
        env->ReleaseLongArrayElements(opArray, hOp, JNI_ABORT);
        env->ReleaseLongArrayElements(exprProgramArray, hExprProgram, JNI_ABORT);
        env->ReleaseLongArrayElements(exprStartsArray, hExprStarts, JNI_ABORT);
        env->ReleaseLongArrayElements(exprLensArray, hExprLens, JNI_ABORT);
        env->ReleaseLongArrayElements(heapArray, hHeap, JNI_ABORT);
        env->ReleaseLongArrayElements(currentRootsArray, hRoots, JNI_ABORT);
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, "generic GPU successor result exceeds Java array capacity");
        return NULL;
    }

    const int compactLen = (int) compactLenLong;
    jlongArray result = env->NewLongArray(compactLen);
    jlong* compact = new jlong[(size_t) compactLen];
    compact[0] = (jlong) header[0];
    compact[1] = (jlong) header[1];
    compact[2] = (jlong) count;
    compact[3] = (jlong) header[3];
    int cursor = 4;
    if (count > 0) {
        ioErr = cudaMemcpy(compact + cursor, gSuccOut + 4,
                (size_t) count * sizeof(long long), cudaMemcpyDeviceToHost);
        cursor += count;
        if (ioErr == cudaSuccess) ioErr = cudaMemcpy(compact + cursor, gSuccOut + 4 + maxOut,
                (size_t) count * varCount * sizeof(long long), cudaMemcpyDeviceToHost);
        cursor += count * varCount;
    }
    compact[cursor++] = (jlong) returnedHeapWords;
    if (ioErr == cudaSuccess && returnedHeapWords > 0) {
        ioErr = cudaMemcpy(compact + cursor, gSuccHeap,
                (size_t) returnedHeapWords * sizeof(long long), cudaMemcpyDeviceToHost);
    }

    env->ReleaseLongArrayElements(branchArray, hBranch, JNI_ABORT);
    env->ReleaseLongArrayElements(opArray, hOp, JNI_ABORT);
    env->ReleaseLongArrayElements(exprProgramArray, hExprProgram, JNI_ABORT);
    env->ReleaseLongArrayElements(exprStartsArray, hExprStarts, JNI_ABORT);
    env->ReleaseLongArrayElements(exprLensArray, hExprLens, JNI_ABORT);
    env->ReleaseLongArrayElements(heapArray, hHeap, JNI_ABORT);
    env->ReleaseLongArrayElements(currentRootsArray, hRoots, JNI_ABORT);

    if (ioErr != cudaSuccess) {
        char message[256];
        snprintf(message, sizeof(message), "generic GPU successor result transfer failed: %s",
                cudaGetErrorString(ioErr));
        delete[] compact;
        jclass errorClass = env->FindClass("java/lang/RuntimeException");
        if (errorClass != NULL) env->ThrowNew(errorClass, message);
        return NULL;
    }
    env->SetLongArrayRegion(result, 0, compactLen, compact);
    delete[] compact;
    return result;
}
