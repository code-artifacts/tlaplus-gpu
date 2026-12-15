package tlc2.tool.gpu;

/** JNI surface for GPU semantics; symbols and kernels retain their existing implementation. */
final class GPUCheckedKernel {
    static native int semanticVisitedLayoutVersion();
    /** Version 1: layout 1 = key/digest/ID, layout 2 = key/ID. */
    static native void finiteStateDomainConfigure(long[] heap, int[] roots, int[] starts);
    static native void semanticIdentityPrepare(int version, int mode, int layout);
    static native void semanticTraversalPrepare(int wordsPerLane, boolean trace);
    /** Mode, lane slots, words per lane, allocated bytes, cursor hits, presort hits. */
    static native long[] semanticTraversalStats();
    /** Versioned allocation query; does not reinterpret the historical four fields. */
    static native long[] semanticVisitedLayout(int version);
    static native void semanticIdentityConfigure(int mode);
    static native long[] semanticValidationIdentityConfig();
    /** Active identity pair using production dispatch, with either root width. */
    static native long[] semanticValidationIdentity(long[] heap, long[] roots,
            int variableCount, boolean roots32);
    static {
        System.loadLibrary("tlc_gpu_checked_semantic");
        if (semanticVisitedLayoutVersion() != 1) {
            throw new UnsatisfiedLinkError("incompatible checked GPU visited layout ABI (version 1 required)");
        }
    }

    private GPUCheckedKernel() {
    }

    static native long[] evalIR(long[] program, long[] heap, long[] currentRoots, long[] nextRoots);
    static native long[] fingerprintState(long[] heap, long[] roots);
    static native void semanticViewConfigure(int version, int mode, int variableCount,
            int[] projection, long[] program, long[] constants);
    static native long[] semanticValidationFingerprints(long[] heap, long[] roots,
            int variableCount);
    /** Device test hook; inserts artificial digest pairs into the active table. */
    static native int[] semanticValidationVisitedIds(long[] fingerprints, long[] digests);
    /** Device oracle hook; uses the active VIEW plan and returns fp,digest. */
    static native long[] semanticValidationViewIdentity(long[] heap, int[] roots);
    static native long[] deduplicateFingerprints(long[] fingerprints);
    static native long[] expandSuccessors(long[] branchTable, long[] opTable, long[] exprProgram,
            long[] exprStarts, long[] exprLens, long[] heap, long[] currentRoots,
            int maxSuccessors);
    static native void semanticBackendPrepare(boolean enabled,
            int modelCount, int permutationCount, int[] permutationMap,
            long[] modelStringIds, int[] modelTypes,
            long[] stringIds, int[] stringTokens, int[] stringOffsets,
            char[] stringChars,
            long fpPolynomial, int visitedPageShift,
            int invariantExprFirst, int[] invariantOrdinals,
            int snapshotInvariantOrdinal, int opsVariable,
            int noValModelIndex, int snapshotCacheEntries,
            long operationFieldId, long keyFieldId, long valueFieldId,
            long readStringId, long writeStringId);
    static native void genericFrontierInit(int maxStates, int varCount, int heapWords,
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
            boolean captureStuttering, boolean checkDeadlock);
    static native void genericFrontierLoadInitial(long[] heap, long[] roots);
    static native int[] genericFrontierAppendInitialGpuSegment(long[] dynamicHeap,
            int[] absoluteRoots, int fixedPrefixWords);
    static native void genericFrontierFinishInitial(int initialFrontierSize);
    static native void genericFrontierLoadSegment(long[] heap, long[] roots,
            int fixedPrefixWords);
    static native int genericFrontierStep(long[] branchTable, long[] opTable,
            long[] exprProgram, long[] exprStarts, long[] exprLens, long[] constantHeap);
    static native long[] genericFrontierRunSegment(long[] branchTable, long[] opTable,
            long[] exprProgram, long[] exprStarts, long[] exprLens, long[] constantHeap);
    static native Object[] genericFrontierRunGpuSegment(long[] dynamicHeap,
            int[] absoluteRoots, int[] segmentDescriptors, int fixedPrefixWords,
            long[] branchTable, long[] opTable, long[] exprProgram, long[] exprStarts,
            long[] exprLens, long[] constantHeap, Object csrConsumer);
    static native void genericFrontierReleaseCsrBuffer(int slot);
    static native void genericFrontierCommitLayer(int nextFrontierSize);
    static native int genericFrontierDrain(long[] branchTable, long[] opTable,
            long[] exprProgram, long[] exprStarts, long[] exprLens, long[] constantHeap,
            int maxDepth);
    static native long[] genericFrontierSnapshot();
    static native void configureGeneration(int layout, boolean sizeByCapacity);
    static native void enableResumableVisitedProbe();
    static native int generationSourceLimit(int prefixWords, int inputWords);
    static native long[] genericFrontierStats();
    static native long[] genericFrontierTransferStats();
    static native long csrCycleFilterCreate(int vertices, int edges, long maxBytes);
    static native void csrCycleFilterUpload(long handle, boolean rows,
            int first, int count, java.nio.ByteBuffer packet);
    static native void csrCycleFilterFinish(long handle);
    static native int[] csrCycleFilterCandidates(long handle,
            long eaAction, long aeAction, long aeState);
    static native int[] csrCycleFilterAcceptingCycle(long handle,
            int tableauInitialCount, int[] tableauNextOffsets,
            int[] tableauNextTargets, long[] tableauConsistency,
            long[] tableauPromises, long allPromises,
            long eaAction, long aeAction, long aeState,
            int maxWitnessStates);
    static native void csrCycleFilterDestroy(long handle);
}
