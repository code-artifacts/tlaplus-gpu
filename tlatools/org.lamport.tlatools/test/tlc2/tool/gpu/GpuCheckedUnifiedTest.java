package tlc2.tool.gpu;

import static org.junit.Assert.*;

import java.nio.file.Path;
import java.util.EnumSet;

import org.junit.After;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import tlc2.output.EC;
import tlc2.tool.Action;
import tlc2.tool.StateVec;
import tlc2.tool.TLCState;
import tlc2.tool.gpu.GpuCheckedExecutionPlan.Profile;
import tlc2.tool.gpu.GpuCheckedExecutionPlan.Requirement;
import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.tool.liveness.LiveCheck;
import tlc2.util.FP64;
import tlc2.util.statistics.DummyBucketStatistics;
import tlc2.value.impl.IntValue;
import util.SimpleFilenameToStream;
import util.ToolIO;

public class GpuCheckedUnifiedTest {
    @Rule public final TemporaryFolder temporary = new TemporaryFolder();
    private String profile, backend, userDir;

    @Before public void configure() {
        profile = System.getProperty(GpuCheckedExecutionPlan.PROFILE_PROPERTY);
        backend = System.getProperty(GpuCheckedExecutionPlan.SEMANTIC_BACKEND_PROPERTY);
        userDir = ToolIO.getUserDir();
        System.setProperty(GpuCheckedExecutionPlan.PROFILE_PROPERTY, "checked-auto");
        System.clearProperty(GpuCheckedExecutionPlan.SEMANTIC_BACKEND_PROPERTY);
        FP64.Init(80);
    }

    @After public void restore() {
        restore(GpuCheckedExecutionPlan.PROFILE_PROPERTY, profile);
        restore(GpuCheckedExecutionPlan.SEMANTIC_BACKEND_PROPERTY, backend);
        ToolIO.setUserDir(userDir);
        GpuCheckedSemanticRuntime.reset();
    }

    private static void restore(final String name, final String value) {
        if (value == null) System.clearProperty(name); else System.setProperty(name, value);
    }

    @Test public void checkedAutoDefaultsToUnifiedWithoutASecondModeFlag() {
        assertTrue(GpuCheckedExecutionPlan.isUnifiedRequested());
        assertTrue(GpuCheckedExecutionPlan.isGpuSemanticBackendRequested());
    }

    @Test public void partitionsEveryInvariantExactlyOnce() {
        assertArrayEquals(new int[] { 0, 2, 4 },
                GpuCheckedSemanticDescriptor.hostInvariantOrdinals(5, new int[] { 3, 1 }));
        assertArrayEquals(new int[0],
                GpuCheckedSemanticDescriptor.hostInvariantOrdinals(2, new int[] { 1, 0 }));
        for (int[] invalid : new int[][] { { 0, 0 }, { -1 }, { 2 } }) {
            try {
                GpuCheckedSemanticDescriptor.hostInvariantOrdinals(2, invalid);
                fail("invalid placement must not skip a check");
            } catch (IllegalArgumentException expected) { }
        }
    }

    @Test public void hostInvariantAndActionDoNotDisableCanonicalGpuIdentity() throws Exception {
        final FastTool tool = fixture();
        final TLCState initial = tool.getInitStates().first();
        final GpuCheckedTlaSuccessorIR ir = GpuCheckedTlaSuccessorCompiler.compileActions(
                tool, initial, tool.getActions(), tool.getInvariants(), tool.getImpliedActions(), null, true);
        final GpuCheckedExecutionPlan plan = GpuCheckedExecutionPlan.forRequirements(Profile.CHECKED_AUTO,
                EnumSet.of(Requirement.SYMMETRY, Requirement.INVARIANTS, Requirement.ACTION_PROPERTIES));
        final GpuCheckedSemanticDescriptor descriptor = GpuCheckedSemanticDescriptor.select(
                tool, plan, ir, CheckedValueEncoder.encodeSemanticState(initial), null);
        assertTrue(descriptor.fallbackReason(), descriptor.enabled());
        assertTrue(descriptor.unified());
        assertEquals(2, descriptor.permutationCount());
        assertArrayEquals(new int[] { 0 }, descriptor.invariantOrdinals());
        assertArrayEquals(new int[] { 1 }, descriptor.hostInvariantOrdinals());
        assertEquals(1, ir.hostActionPropertyOrdinals().length);
        final GpuCheckedSemanticSidecar sidecar = new GpuCheckedSemanticSidecar(
                tool, plan, null, null, ir, descriptor);
        assertFalse(sidecar.needsStateFiltering());
        assertTrue(sidecar.needsDecodedEdgeChecks());
        assertTrue(sidecar.acceptState(initial, true));
    }

    @Test public void hostCheckerNeverReevaluatesGpuOwnedInvariant() throws Exception {
        final FastTool tool = fixture();
        final TLCState state = tool.getInitStates().first().copy();
        state.bind(util.UniqueString.uniqueStringOf("x"), IntValue.gen(3));
        // An empty CPU partition must not evaluate the false GPU invariant.
        GpuCheckedInvariantChecker.hostOnly(tool, new int[0]).check(state);
        try {
            GpuCheckedInvariantChecker.hostOnly(tool, new int[] { 1 }).check(state);
            fail("CPU-owned invariant was skipped");
        } catch (GpuTlaCheckedFrontier.InvariantViolationException expected) {
            assertEquals(1, expected.invariantOrdinal());
        }
    }

    @Test public void removedBackendsAreRejectedBeforeExecution() {
        for (String value : new String[] { "host", "gpu" }) {
            System.setProperty(GpuCheckedExecutionPlan.SEMANTIC_BACKEND_PROPERTY, value);
            try {
                GpuCheckedExecutionPlan.isUnifiedRequested();
                fail("expected rejection for " + value);
            } catch (IllegalArgumentException expected) {
                assertTrue(expected.getMessage().contains(value));
            }
        }
    }

    @Test public void uncompiledLiveStateLabelsKeepCanonicalIdentityAndMoveAllLabelsToCpu() throws Exception {
        final Path repo = AbstractGpuCheckedSimpleModelTest.findRepositoryRoot();
        ToolIO.setUserDir(repo.resolve("gpu_generic_tests").toString());
        final FastTool tool = new FastTool("", "GGpuUnifiedSmall", "GGpuUnifiedHostLive",
                new SimpleFilenameToStream(new String[] { repo.resolve("gpu_generic_tests").toString() }),
                Tool.Mode.MC);
        final LiveCheck live = new LiveCheck(tool, temporary.getRoot().getAbsolutePath(),
                new DummyBucketStatistics());
        try {
            final TLCState initial = tool.getInitStates().first();
            final GpuCheckedTlaSuccessorIR ir = GpuCheckedTlaSuccessorCompiler.compileActions(
                    tool, initial, tool.getActions(), tool.getInvariants(), tool.getImpliedActions(), live, true);
            final GpuCheckedExecutionPlan plan = GpuCheckedExecutionPlan.select(tool, 2, false, true);
            final GpuCheckedSemanticDescriptor descriptor = GpuCheckedSemanticDescriptor.select(
                    tool, plan, ir, CheckedValueEncoder.encodeSemanticState(initial), live);
            assertTrue(descriptor.fallbackReason(), descriptor.enabled());
            assertFalse(descriptor.gpuLivenessLabels());
            final GpuCheckedSemanticSidecar sidecar = new GpuCheckedSemanticSidecar(
                    tool, plan, null, live, ir, descriptor);
            assertFalse(sidecar.needsStateFiltering());
            assertFalse(sidecar.usesCompactLiveness());
            assertTrue(sidecar.needsStutteringEdges());
        } finally {
            live.close();
        }
    }

    @Test public void cpuEdgeLabelsReachFinalCheckOnTheSameCanonicalIds() throws Exception {
        final FastTool tool = fixture("GGpuUnifiedHostLive");
        final TLCState initial = tool.getInitStates().first();
        final LiveCheck live = new LiveCheck(tool, temporary.getRoot().getAbsolutePath(),
                new DummyBucketStatistics());
        final String previousScc = System.getProperty("tlc.gpu.checked.live.scc");
        try {
            final GpuCheckedExecutionPlan plan = GpuCheckedExecutionPlan.select(tool, 2, false, true);
            final GpuCheckedTlaSuccessorIR ir = GpuCheckedTlaSuccessorCompiler.compileActions(
                    tool, initial, tool.getActions(), tool.getInvariants(), tool.getImpliedActions(), live, true);
            final GpuCheckedSemanticDescriptor descriptor = GpuCheckedSemanticDescriptor.select(
                    tool, plan, ir, CheckedValueEncoder.encodeSemanticState(initial), live);
            assertTrue(descriptor.fallbackReason(), descriptor.enabled());
            assertFalse(descriptor.gpuLivenessLabels());
            live.setGpuProvenFalseActionLabels(0L);
            final GpuCheckedSemanticSidecar sidecar = new GpuCheckedSemanticSidecar(
                    tool, plan, null, live, ir, descriptor);
            TLCState source = initial;
            // Supply the edge ABI from a CPU oracle; identity assignment here is test data only.
            for (int depth = 0; depth < 3; depth++) {
                final int id = depth + 101;
                final GpuCheckedSemanticSidecar.EdgeBatch batch = sidecar.beginEdgeBatch(
                        new TLCState[] { source }, depth);
                TLCState next = null;
                for (Action action : tool.getActions()) {
                    final StateVec successors = tool.getNextStates(action, source);
                    for (int index = 0; index < successors.size(); index++) {
                        next = successors.elementAt(index);
                        sidecar.checkCanonicalEdge(batch, 0, id, id + 1,
                                next.fingerPrint(tool), next, false, 0L);
                    }
                }
                sidecar.checkCanonicalEdge(batch, 0, id, id,
                        source.fingerPrint(tool), source, true, 0L);
                sidecar.finishEdgeBatch(batch);
                source = next;
            }
            GpuCheckedSemanticRuntime.beginInitialization();
            GpuCheckedSemanticRuntime.activate();
            System.setProperty("tlc.gpu.checked.live.scc", "cpu");
            assertEquals(EC.TLC_TEMPORAL_PROPERTY_VIOLATED, live.finalCheck(tool));
            assertTrue(GpuCheckedSemanticRuntime.isUnified());
        } finally {
            live.close();
            restore("tlc.gpu.checked.live.scc", previousScc);
        }
    }

    @Test public void hostActionCheckDoesNotSkipAnAlreadyVisitedTargetId() throws Exception {
        final FastTool tool = fixture();
        final TLCState source = tool.getInitStates().first();
        final TLCState target = source.copy();
        target.bind(util.UniqueString.uniqueStringOf("x"), IntValue.gen(3));
        final GpuCheckedExecutionPlan plan = GpuCheckedExecutionPlan.select(tool, 2, false, false);
        final GpuCheckedTlaSuccessorIR ir = GpuCheckedTlaSuccessorCompiler.compileActions(
                tool, source, tool.getActions(), tool.getInvariants(), tool.getImpliedActions(), null, true);
        final GpuCheckedSemanticDescriptor descriptor = GpuCheckedSemanticDescriptor.select(
                tool, plan, ir, CheckedValueEncoder.encodeSemanticState(source), null);
        final GpuCheckedSemanticSidecar sidecar = new GpuCheckedSemanticSidecar(
                tool, plan, null, null, ir, descriptor);
        try {
            sidecar.checkCanonicalEdge(sidecar.beginEdgeBatch(new TLCState[] { source }),
                    0, 17, 17, 99L, target, false, 0L);
            fail("visited target bypassed CPU action-property evaluation");
        } catch (GpuTlaCheckedFrontier.ActionPropertyViolationException expected) {
            assertEquals(0, expected.propertyOrdinal());
        }
    }

    private static FastTool fixture() throws Exception {
        return fixture("GGpuUnifiedSmall");
    }

    private static FastTool fixture(final String config) throws Exception {
        final Path repo = AbstractGpuCheckedSimpleModelTest.findRepositoryRoot();
        ToolIO.setUserDir(repo.resolve("gpu_generic_tests").toString());
        return new FastTool("", "GGpuUnifiedSmall", config,
                new SimpleFilenameToStream(new String[] { repo.resolve("gpu_generic_tests").toString() }),
                Tool.Mode.MC);
    }
}
