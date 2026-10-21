/*******************************************************************************
 * Copyright (c) 2015 Microsoft Research. All rights reserved. 
 * Copyright (c) 2024, Oracle and/or its affiliates.
 *
 * The MIT License (MIT)
 * 
 * Permission is hereby granted, free of charge, to any person obtaining a copy 
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
 * of the Software, and to permit persons to whom the Software is furnished to do
 * so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software. 
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
 * FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN
 * AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
 * WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * Contributors:
 *   Markus Alexander Kuppe - initial API and implementation
 ******************************************************************************/
package tlc2.tool.liveness;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.function.Supplier;

import tlc2.tool.ITool;
import tlc2.tool.StateVec;
import tlc2.tool.TLCState;
import tlc2.util.SetOfStates;
import tlc2.util.statistics.IBucketStatistics;

public interface ILiveCheck {

	/**
	 * This method records that state is an initial state in the behavior graph.
	 * It is called when a new initial state is generated.
	 */
	void addInitState(ITool tool, TLCState state, long stateFP);

	/**
	 * This method adds new nodes into the behavior graph induced by s0. It is
	 * called after the successors of s0 are computed.
	 */
	void addNextState(ITool tool, TLCState s0, long fp0, SetOfStates nextStates) throws IOException;

	/**
	 * Adds a batch of already generated source/successor sets. GPU backends use
	 * this entry point to avoid re-evaluating Next on the host. Implementations
	 * may override it to amortize graph locks and temporary allocations.
	 */
	default void addNextStates(final ITool tool, final TLCState[] sources,
			final SetOfStates[] nextStates) throws IOException {
		if (sources == null || nextStates == null
				|| sources.length != nextStates.length) {
			throw new IllegalArgumentException("mismatched liveness edge batch");
		}
		for (int i = 0; i < sources.length; i++) {
			addNextState(tool, sources[i], sources[i].fingerPrint(), nextStates[i]);
		}
	}

	/**
	 * Returns whether this instance can consume GPU-produced action labels and
	 * fingerprint-only edges without materializing target states on the host.
	 */
	default boolean supportsCompactGpuEdges() {
		return false;
	}

	/**
	 * Returns whether this instance can consume one shared, state-labelled CSR
	 * graph. Unlike the older compact interface, tableau branches are allowed.
	 */
	default boolean supportsGpuCsrEdges() {
		return false;
	}

	default boolean supportsUnifiedGpuEdges() {
		return false;
	}

	/** CPU labels on GPU-assigned canonical IDs; never inserts into a second visited set. */
	default void addNextUnifiedGpuEdges(final ITool tool, final TLCState[] sources,
			final int[] sourceIds, final long[] sourceFingerprints,
			final int[] sourceOrdinals, final TLCState[] targets,
			final int[] targetIds, final boolean[] stuttering, final int depth) throws IOException {
		throw new UnsupportedOperationException("canonical-ID CPU edge labels are not supported");
	}

	/**
	 * Returns whether this implementation can consume action-label bits that
	 * were evaluated by a GPU while still receiving complete target states.
	 */
	default boolean supportsGpuActionLabels() {
		return false;
	}

	/** Negated boxed-action labels proved false by checked-auto's edge checks. */
	default void setGpuProvenFalseActionLabels(final long labels) { }

	/**
	 * Adds complete source/successor sets with action predicates already
	 * evaluated. One label mask is supplied for every successor in the
	 * corresponding {@link SetOfStates} iteration order.
	 */
	default void addNextStatesWithGpuActionLabels(final ITool tool,
			final TLCState[] sources, final SetOfStates[] nextStates,
			final long[][] actionLabelBits,
			final int[] checkerActionOffsets) throws IOException {
		throw new UnsupportedOperationException(
				"GPU liveness action labels are not supported");
	}

	/**
	 * Adds source-grouped GPU edges. {@code edgeOffsets} has one extra terminal
	 * entry; label bits are indexed by {@code checkerActionOffsets}.
	 */
	default void addNextGpuEdges(final ITool tool, final TLCState[] sources,
			final long[] sourceFingerprints, final int[] edgeOffsets,
			final long[] targetFingerprints, final long[] actionLabelBits,
			final int[] checkerActionOffsets) throws IOException {
		throw new UnsupportedOperationException(
				"compact GPU liveness edges are not supported");
	}

	/** Stores one GPU-produced, source-grouped CSR packet for shared liveness. */
	default void addNextGpuCsr(final ByteBuffer packet, final int depth,
			final int[] checkerActionOffsets,
			final int[] checkerStateOffsets,
			final long[][] tableauNodeMasks) throws IOException {
		throw new UnsupportedOperationException(
				"GPU CSR liveness edges are not supported");
	}
	
	/**
	 * true iff a call to {@link ILiveCheck#check(ITool, boolean)} would indeed result in liveness checking.
	 */
	boolean doLiveCheck();
	
	/**
	 * Check liveness properties for the current (potentially partial) state graph. Returns
	 * true iff it finds no errors.
	 * @param forceCheck
	 *            Always checks liveness if true, otherwise heuristics about the
	 *            partial graph are taken into account if it is worthwhile to
	 *            check liveness.
	 * 
	 * @return <code>EC.NO_ERROR</code> iff it finds no errors or if liveness has not been checked
	 *         on the partial graph because it was deemed worthless. Otherwise an EC.
	 */
	int check(ITool tool, boolean forceCheck) throws Exception;

	/**
	 * No states can be added with add*State once finalCheck has been called.
	 * 
	 * @see ILiveCheck#check()
   * @return an error code, or <code>EC.NO_ERROR</code> on success
	 * @throws Exception
	 */
	int finalCheck(ITool tool) throws Exception;

	/* simulation mode */
	
	/**
	 * This method is the mutual exclusive counterpart to addInitState and
	 * addNextState. Where the two each take a single state and its successors,
	 * checkTrace expects a sequence of TLCStates. The first state in this sequence
	 * is seen as the init state whereas the remaining states in the sequence belong
	 * to the behavior started by the init state.
	 * <p>
	 * checkTrace behaves similar to adding the sequence's first state with addInitState
	 * and the others with addNextState. However, checkTrace is meant to be used
	 * in simulation mode (see Simulator) only. Don't call check or finalCheck, it
	 * is done as part of checkTrace.
	 * <p>
	 * checkTrace can be called multiple times until ILiveCheck has been closed (see close()).
	 * @param trace
	 * 
	 * @throws IOException
	 * @throws InterruptedException
	 */
	void checkTrace(ITool tool, final Supplier<StateVec> trace) throws IOException, InterruptedException;
	
	/* auxiliary methods */
	
	String getMetaDir();

	IBucketStatistics getOutDegreeStatistics();

	ILiveChecker getChecker(int idx);

	int getNumChecker();

	/* Close all the files for disk graphs. */
	void close() throws IOException;

	/* Checkpoint. */
	void beginChkpt() throws IOException;

	void commitChkpt() throws IOException;

	/**
	 * Flush any in-memory buffered data to the disk.  This is a no-op for implementations that are entirely in-memory.
	 *
	 * <p>This method has essentially no visible effect, since any disk files are private to this object and flushing
	 * writes should not affect reads from those files.  However, there are some tests that call this method to make
	 * assertions about the data being written to disk.
	 *
	 * @throws IOException if an I/O error occurs
	 */
	void flushWritesToDiskFiles() throws IOException;

	void recover() throws IOException;

	IBucketStatistics calculateInDegreeDiskGraphs(IBucketStatistics aGraphStats) throws IOException;

	IBucketStatistics calculateOutDegreeDiskGraphs(IBucketStatistics aGraphStats) throws IOException;

	void reset() throws IOException;
}
