package tlc2.tool.gpu;

/** Selects independent JNI libraries before checked BFS initialization. */
final class GpuCheckedNativeBackend {
    private static volatile boolean semantic;
    private static boolean initialized;

    private GpuCheckedNativeBackend() {
    }

    static boolean usesSemanticLibrary() {
        return semantic;
    }

    static String libraryName() {
        return semantic ? "tlc_gpu_checked_semantic" : "tlc_gpu_checked_host";
    }

    static void select(final boolean enabled) {
        if (enabled != semantic && (GpuCheckedSemanticRuntime.isActive()
                || GpuCheckedSemanticRuntime.state() == GpuCheckedSemanticRuntime.State.FAILED)) {
            throw new IllegalStateException("cannot switch the native library during active GPU semantics");
        }
        if (enabled != semantic && initialized) {
            releaseInitialization();
        }
        semantic = enabled;
    }

    private static void releaseInitialization() {
        // Both frozen JNI implementations free old resources before rejecting
        // zero dimensions. CSR consumers must be drained before selection.
        if (semantic) {
            GPUCheckedKernel.genericFrontierInit(0, 0, 0, 0, 0, false,
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, -1, 0,
                    0L, null, null, false, false, false, false);
        } else {
            GPUCheckedHostKernel.genericFrontierInit(0, 0, 0, 0, 0, false,
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, -1, 0,
                    0L, null, null, false, false, false, false);
        }
        initialized = false;
    }

    static void semanticBackendPrepare(boolean enabled,
            int modelCount, int permutationCount, int[] permutationMap,
            long[] modelStringIds, int[] modelTypes,
            long[] stringIds, int[] stringTokens, int[] stringOffsets,
            char[] stringChars,
            long fpPolynomial, int visitedPageShift,
            int invariantExprFirst, int[] invariantOrdinals,
            int snapshotInvariantOrdinal, int opsVariable,
            int noValModelIndex, int snapshotCacheEntries,
            long operationFieldId, long keyFieldId, long valueFieldId,
            long readStringId, long writeStringId) {
        select(enabled);
        if (enabled) {
            GPUCheckedKernel.semanticBackendPrepare(true, modelCount, permutationCount,
                    permutationMap, modelStringIds, modelTypes, stringIds,
                    stringTokens, stringOffsets, stringChars, fpPolynomial,
                    visitedPageShift, invariantExprFirst, invariantOrdinals,
                    snapshotInvariantOrdinal, opsVariable, noValModelIndex,
                    snapshotCacheEntries, operationFieldId, keyFieldId,
                    valueFieldId, readStringId, writeStringId);
        }
    }

    static long[] semanticValidationFingerprints(final long[] heap,
            final long[] roots, final int variableCount) {
        if (!semantic) {
            throw new IllegalStateException(
                    "semantic validation requires the semantic checked library");
        }
        return GPUCheckedKernel.semanticValidationFingerprints(heap, roots,
                variableCount);
    }

    static void genericFrontierInit(int maxStates, int varCount, int heapWords,
            int hashCapacity, int stackBytes, boolean gcEnabled, int gcThresholdPercent,
            int gcMaxSkippedLayers, int batchStates, int frontierMode,
            int gpuOutputHeapWords, int gpuOutputMaxStates,
            int gpuInputMaxStates, int gpuShareCapacity,
            int gpuJavaBatchBytes, int edgeCapacity, int actionPropertyExprFirst,
            int actionPropertyExprCount, int livenessActionExprFirst,
            int livenessActionExprCount, long livenessWeakFairMask,
            int[] livenessStateLabelKinds,
            int[] livenessStateLabelOperands,
            boolean captureEdges,
            boolean compactEdges,
            boolean captureStuttering, boolean checkDeadlock) {
        if (semantic) {
            GPUCheckedKernel.genericFrontierInit(maxStates, varCount, heapWords,
                    hashCapacity, stackBytes, gcEnabled, gcThresholdPercent,
                    gcMaxSkippedLayers, batchStates, frontierMode,
                    gpuOutputHeapWords, gpuOutputMaxStates, gpuInputMaxStates,
                    gpuShareCapacity, gpuJavaBatchBytes, edgeCapacity,
                    actionPropertyExprFirst, actionPropertyExprCount,
                    livenessActionExprFirst, livenessActionExprCount,
                    livenessWeakFairMask, livenessStateLabelKinds,
                    livenessStateLabelOperands, captureEdges, compactEdges,
                    captureStuttering, checkDeadlock);
        } else {
            GPUCheckedHostKernel.genericFrontierInit(maxStates, varCount, heapWords,
                    hashCapacity, stackBytes, gcEnabled, gcThresholdPercent,
                    gcMaxSkippedLayers, batchStates, frontierMode,
                    gpuOutputHeapWords, gpuOutputMaxStates, gpuInputMaxStates,
                    gpuShareCapacity, gpuJavaBatchBytes, edgeCapacity,
                    actionPropertyExprFirst, actionPropertyExprCount,
                    livenessActionExprFirst, livenessActionExprCount,
                    livenessWeakFairMask, livenessStateLabelKinds,
                    livenessStateLabelOperands, captureEdges, compactEdges,
                    captureStuttering, checkDeadlock);
        }
        initialized = true;
        if (Boolean.getBoolean(GpuCheckedExecutionPlan.REPORT_PROPERTY)) {
            System.out.println("GPU checked native library: backend="
                    + (semantic ? "semantic" : "host") + ", library=lib" + libraryName() + ".so");
        }
    }

    static void genericFrontierLoadInitial(long[] heap, long[] roots) {
        if (semantic) {
            GPUCheckedKernel.genericFrontierLoadInitial(heap, roots);
        } else {
            GPUCheckedHostKernel.genericFrontierLoadInitial(heap, roots);
        }
    }

    static int[] genericFrontierAppendInitialGpuSegment(long[] dynamicHeap,
            int[] absoluteRoots, int fixedPrefixWords) {
        if (semantic) {
            return GPUCheckedKernel.genericFrontierAppendInitialGpuSegment(
                    dynamicHeap, absoluteRoots, fixedPrefixWords);
        } else {
            return GPUCheckedHostKernel.genericFrontierAppendInitialGpuSegment(
                    dynamicHeap, absoluteRoots, fixedPrefixWords);
        }
    }

    static void genericFrontierFinishInitial(int initialFrontierSize) {
        if (semantic) {
            GPUCheckedKernel.genericFrontierFinishInitial(initialFrontierSize);
        } else {
            GPUCheckedHostKernel.genericFrontierFinishInitial(initialFrontierSize);
        }
    }

    static void genericFrontierLoadSegment(long[] heap, long[] roots,
            int fixedPrefixWords) {
        if (semantic) {
            GPUCheckedKernel.genericFrontierLoadSegment(heap, roots, fixedPrefixWords);
        } else {
            GPUCheckedHostKernel.genericFrontierLoadSegment(heap, roots, fixedPrefixWords);
        }
    }

    static int genericFrontierStep(long[] branchTable, long[] opTable,
            long[] exprProgram, long[] exprStarts, long[] exprLens, long[] constantHeap) {
        if (semantic) {
            return GPUCheckedKernel.genericFrontierStep(branchTable, opTable,
                    exprProgram, exprStarts, exprLens, constantHeap);
        } else {
            return GPUCheckedHostKernel.genericFrontierStep(branchTable, opTable,
                    exprProgram, exprStarts, exprLens, constantHeap);
        }
    }

    static long[] genericFrontierRunSegment(long[] branchTable, long[] opTable,
            long[] exprProgram, long[] exprStarts, long[] exprLens, long[] constantHeap) {
        if (semantic) {
            return GPUCheckedKernel.genericFrontierRunSegment(branchTable, opTable,
                    exprProgram, exprStarts, exprLens, constantHeap);
        } else {
            return GPUCheckedHostKernel.genericFrontierRunSegment(branchTable, opTable,
                    exprProgram, exprStarts, exprLens, constantHeap);
        }
    }

    static Object[] genericFrontierRunGpuSegment(long[] dynamicHeap,
            int[] absoluteRoots, int[] segmentDescriptors, int fixedPrefixWords,
            long[] branchTable, long[] opTable, long[] exprProgram, long[] exprStarts,
            long[] exprLens, long[] constantHeap, Object csrConsumer) {
        if (semantic) {
            return GPUCheckedKernel.genericFrontierRunGpuSegment(dynamicHeap,
                    absoluteRoots, segmentDescriptors, fixedPrefixWords, branchTable,
                    opTable, exprProgram, exprStarts, exprLens, constantHeap, csrConsumer);
        } else {
            return GPUCheckedHostKernel.genericFrontierRunGpuSegment(dynamicHeap,
                    absoluteRoots, segmentDescriptors, fixedPrefixWords, branchTable,
                    opTable, exprProgram, exprStarts, exprLens, constantHeap, csrConsumer);
        }
    }

    static void releaseCsrBuffer(final boolean semanticLibrary, final int slot) {
        if (semanticLibrary) {
            GPUCheckedKernel.genericFrontierReleaseCsrBuffer(slot);
        } else {
            GPUCheckedHostKernel.genericFrontierReleaseCsrBuffer(slot);
        }
    }

    static void genericFrontierCommitLayer(int nextFrontierSize) {
        if (semantic) {
            GPUCheckedKernel.genericFrontierCommitLayer(nextFrontierSize);
        } else {
            GPUCheckedHostKernel.genericFrontierCommitLayer(nextFrontierSize);
        }
    }

    static int genericFrontierDrain(long[] branchTable, long[] opTable,
            long[] exprProgram, long[] exprStarts, long[] exprLens, long[] constantHeap,
            int maxDepth) {
        if (semantic) {
            return GPUCheckedKernel.genericFrontierDrain(branchTable, opTable,
                    exprProgram, exprStarts, exprLens, constantHeap, maxDepth);
        } else {
            return GPUCheckedHostKernel.genericFrontierDrain(branchTable, opTable,
                    exprProgram, exprStarts, exprLens, constantHeap, maxDepth);
        }
    }

    static long[] genericFrontierSnapshot() {
        if (semantic) {
            return GPUCheckedKernel.genericFrontierSnapshot();
        } else {
            return GPUCheckedHostKernel.genericFrontierSnapshot();
        }
    }

    static long[] genericFrontierStats() {
        if (semantic) {
            return GPUCheckedKernel.genericFrontierStats();
        } else {
            return GPUCheckedHostKernel.genericFrontierStats();
        }
    }

    static long[] genericFrontierTransferStats() {
        if (semantic) {
            return GPUCheckedKernel.genericFrontierTransferStats();
        } else {
            return GPUCheckedHostKernel.genericFrontierTransferStats();
        }
    }

    static long csrCycleFilterCreate(final boolean semanticLibrary,
            final int vertices, final int edges, final long maxBytes) {
        return semanticLibrary
                ? GPUCheckedKernel.csrCycleFilterCreate(vertices, edges, maxBytes)
                : GPUCheckedHostKernel.csrCycleFilterCreate(vertices, edges, maxBytes);
    }

    static void csrCycleFilterUpload(final boolean semanticLibrary, final long handle,
            final boolean rows, final int first, final int count,
            final java.nio.ByteBuffer packet) {
        if (semanticLibrary) {
            GPUCheckedKernel.csrCycleFilterUpload(handle, rows, first, count, packet);
        } else {
            GPUCheckedHostKernel.csrCycleFilterUpload(handle, rows, first, count, packet);
        }
    }

    static void csrCycleFilterFinish(final boolean semanticLibrary, final long handle) {
        if (semanticLibrary) {
            GPUCheckedKernel.csrCycleFilterFinish(handle);
        } else {
            GPUCheckedHostKernel.csrCycleFilterFinish(handle);
        }
    }

    static int[] csrCycleFilterCandidates(final boolean semanticLibrary, final long handle,
            final long eaAction, final long aeAction, final long aeState) {
        return semanticLibrary
                ? GPUCheckedKernel.csrCycleFilterCandidates(handle, eaAction, aeAction, aeState)
                : GPUCheckedHostKernel.csrCycleFilterCandidates(handle, eaAction, aeAction, aeState);
    }

    static int[] csrCycleFilterAcceptingCycle(final boolean semanticLibrary, final long handle,
            final int tableauInitialCount, final int[] tableauNextOffsets,
            final int[] tableauNextTargets, final long[] tableauConsistency,
            final long[] tableauPromises, final long allPromises,
            final long eaAction, final long aeAction, final long aeState,
            final int maxWitnessStates) {
        if (!semanticLibrary) {
            return null;
        }
        return GPUCheckedKernel.csrCycleFilterAcceptingCycle(handle,
                tableauInitialCount, tableauNextOffsets, tableauNextTargets,
                tableauConsistency, tableauPromises, allPromises, eaAction,
                aeAction, aeState, maxWitnessStates);
    }

    static void csrCycleFilterDestroy(final boolean semanticLibrary, final long handle) {
        if (semanticLibrary) {
            GPUCheckedKernel.csrCycleFilterDestroy(handle);
        } else {
            GPUCheckedHostKernel.csrCycleFilterDestroy(handle);
        }
    }

}
