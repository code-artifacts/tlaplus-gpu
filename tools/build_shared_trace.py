#!/usr/bin/env python3
"""Instrument an isolated shared-fingerprint copy, never a production library."""
import argparse
from pathlib import Path
from run_shared_fingerprint import once, environment
from run_four_model_current import run, save, digest

GLOBALS = r'''
__device__ long long* dSharedTraceRecords;
__device__ int* dSharedTraceCount;
__device__ int dSharedTraceCapacity;
__device__ int sharedTracePermutation(const long long* heap,
        const long long* roots, int vars) {
    int best = 0;
    for (int p = 1; p < dSemanticPermutationCount; p++) {
        int comparison = 0;
        for (int v = 0; v < vars; v++) {
            if (!semanticCompare(semanticHeapRef(heap, (int) roots[v], p),
                    semanticHeapRef(heap, (int) roots[v], best), 0, &comparison)) return -1;
            if (comparison) break;
        }
        if (comparison < 0) best = p;
    }
    return best;
}
'''
CAPTURE = r'''
    if (dSharedTraceRecords != NULL) {
        const int index = atomicAdd(dSharedTraceCount, 1);
        if (index >= dSharedTraceCapacity || traceBranch < 0) {
            atomicCAS(statusOut, 0, GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED);
            return -1;
        }
        unsigned long long sourceFp = 0, sourceDigest = 0;
        if (!checkedStateFingerprint(heap, currentRoots, varCount, &sourceFp, &sourceDigest)) {
            atomicCAS(statusOut, 0, GPU_TLA_SUCC_STATUS_BAD_PROGRAM);
            return -1;
        }
        long long* record = dSharedTraceRecords + (size_t)index * (8 + 2 * varCount);
        record[0] = sourceOrdinal;
        record[1] = traceBranch;
        record[2] = sharedTracePermutation(heap, nextRoots, varCount);
        record[3] = targetFp;
        record[4] = targetDigest;
        record[5] = targetId;
        record[6] = *inserted;
        record[7] = checkedFindFingerprint(visited, hashCapacity, (long)sourceFp, sourceDigest);
        for (int v = 0; v < varCount; v++) {
            record[8 + v] = currentRoots[v];
            record[8 + varCount + v] = nextRoots[v];
        }
    }
'''
BEGIN = r'''
    if (sharedTraceRecords == NULL) {
        const int capacity = 131072;
        cudaError_t traceError = cudaMalloc(&sharedTraceRecords,
                (size_t)capacity * (8 + 2 * gGenericVarCount) * sizeof(long long));
        if (traceError == cudaSuccess) traceError = cudaMalloc(&sharedTraceCount, sizeof(int));
        if (traceError == cudaSuccess) traceError = cudaMemcpyToSymbol(dSharedTraceRecords, &sharedTraceRecords, sizeof(void*));
        if (traceError == cudaSuccess) traceError = cudaMemcpyToSymbol(dSharedTraceCount, &sharedTraceCount, sizeof(void*));
        if (traceError == cudaSuccess) traceError = cudaMemcpyToSymbol(dSharedTraceCapacity, &capacity, sizeof(int));
        if (traceError != cudaSuccess) {
            env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), "trace allocation failed");
            return false;
        }
    }
    cudaMemsetAsync(sharedTraceCount, 0, sizeof(int), gGpuComputeStream);
'''
FLUSH = r'''
    {
        static int sequence = 0;
        int count = 0;
        cudaError_t traceError = cudaMemcpy(&count, sharedTraceCount, sizeof(int), cudaMemcpyDeviceToHost);
        if (count < 0 || count > 131072) traceError = cudaErrorInvalidValue;
        std::vector<long long> records((size_t)(count < 0 || count > 131072 ? 0 : count) * (8 + 2 * gGenericVarCount));
        std::vector<long long> heap((size_t)generatedTop);
        if (traceError == cudaSuccess) traceError = cudaMemcpy(records.data(), sharedTraceRecords, records.size() * 8, cudaMemcpyDeviceToHost);
        if (traceError == cudaSuccess) traceError = cudaMemcpy(heap.data(), gGenericHeap, heap.size() * 8, cudaMemcpyDeviceToHost);
        const char* directory = getenv("TLC_SHARED_TRACE_DIR");
        char path[4096];
        int length = snprintf(path, sizeof(path), "%s/segment-%06d.bin", directory ? directory : "", sequence);
        FILE* file = traceError == cudaSuccess && directory && length > 0 && length < (int)sizeof(path) ? fopen(path, "wbx") : NULL;
        long long header[8] = {0x5348504149523031LL, gGenericVarCount, generatedTop,
            8 + 2 * gGenericVarCount, count, sourceBase, stateCount, sequence};
        bool written = file && fwrite(header, 8, 8, file) == 8
            && fwrite(heap.data(), 8, heap.size(), file) == heap.size()
            && fwrite(records.data(), 8, records.size(), file) == records.size();
        if (file && fclose(file) != 0) written = false;
        if (!written) {
            env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), "trace write failed");
            return false;
        }
        printf("SHARED_TRACE sequence=%d sources=%d records=%d heap_words=%d\n", sequence++, stateCount, count, generatedTop);
    }
'''

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--source-name', default='candidate', choices=('candidate', 'shared'))
    args = p.parse_args()
    root = args.out.resolve()
    if not str(root).startswith('/data/tmp/'): raise ValueError('isolated root required')
    build = root/'trace'; build.mkdir(exist_ok=True)
    if (build/'libtlc_gpu_checked_semantic.so').exists(): raise ValueError('artifact exists')
    source = (root/args.source_name/'GPUCheckedTla.cu').read_text()
    source = once(source, '__device__ int genericCheckedStageExplicitEdge(', GLOBALS + '\n__device__ int genericCheckedStageExplicitEdge(')
    source = once(source, '        bool* inserted) {\n    if (edgeControl != NULL', '        bool* inserted, int traceBranch = -1) {\n    if (edgeControl != NULL')
    source = once(source, '    return targetId;\n}\n\n__global__ void genericCheckedStageStuttering', CAPTURE + '    return targetId;\n}\n\n__global__ void genericCheckedStageStuttering')
    # The legacy branches retain the production compiler's flattened action order.
    # One call is relation-based; only the two legacy calls have a local b.
    for spaces in (24, 20):
        old = '\n' + ' ' * spaces + 'statusOut, edgeControl, &inserted) < 0)'
        source = once(source, old, old.replace('&inserted)', '&inserted, b)'))
    anchor = '    const int sourceTop = fixedPrefixWords + dynamicWords;\n    const int threads = 128;'
    source = once(source, anchor, BEGIN + '\n' + anchor)
    anchor = '    gGpuSegmentedDistinctCount += (unsigned long long) acceptedCount;\n\n    if (gGpuCompactEdges'
    source = once(source, anchor, FLUSH + '\n' + anchor)
    source = once(source, 'static void freeSemanticRuntime() {',
        'static long long* sharedTraceRecords = NULL;\nstatic int* sharedTraceCount = NULL;\n'
        'static void freeSemanticRuntime() {\n    if (sharedTraceRecords) cudaFree(sharedTraceRecords);\n'
        '    if (sharedTraceCount) cudaFree(sharedTraceCount);\n'
        '    sharedTraceRecords = NULL; sharedTraceCount = NULL;')
    (build/'GPUCheckedTla.cu').write_text(source)
    command = ['/usr/local/cuda-12.4/bin/nvcc','-O3','-lineinfo','-std=c++17','-shared','-Xcompiler','-fPIC',
               '-I/usr/local/jdk/jdk-12/include','-I/usr/local/jdk/jdk-12/include/linux',
               build/'GPUCheckedTla.cu','-o',build/'libtlc_gpu_checked_semantic.so']
    row = run(root,'compile-trace',command,environment(root),600)
    save(root/'trace-build.json',dict(result=row,source_sha256=digest(build/'GPUCheckedTla.cu'),
         library_sha256=digest(build/'libtlc_gpu_checked_semantic.so') if not row['exit_code'] else None,
         scope='candidate diagnostic copy; bounded trace; never performance artifact'))
    raise SystemExit(row['exit_code'])

if __name__ == '__main__': main()
